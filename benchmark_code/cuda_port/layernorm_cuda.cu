// Standalone FP32 CUDA algorithm port of the Baidu XPU example.
// This is not the original XPU binary or an XPU performance measurement.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int kThreads = 256;
constexpr float kEpsilon = 1.0e-5f;

void checked(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

struct DeviceArray {
    float* ptr = nullptr;
    explicit DeviceArray(std::size_t count) {
        if (count) checked(cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(float)), "cudaMalloc");
    }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    void release() {
        if (ptr) {
            float* old = ptr;
            ptr = nullptr;
            checked(cudaFree(old), "cudaFree");
        }
    }
    ~DeviceArray() {
        // Explicit release on the normal path checks free errors; unwinding cannot throw.
        if (ptr) {
            cudaError_t status = cudaFree(ptr);
            if (status != cudaSuccess) std::cerr << "cudaFree during cleanup: " << cudaGetErrorString(status) << '\n';
        }
    }
};

struct Event {
    cudaEvent_t value = nullptr;
    Event() { checked(cudaEventCreate(&value), "cudaEventCreate"); }
    void release() {
        if (value) {
            cudaEvent_t old = value;
            value = nullptr;
            checked(cudaEventDestroy(old), "cudaEventDestroy");
        }
    }
    ~Event() {
        if (value) {
            cudaError_t status = cudaEventDestroy(value);
            if (status != cudaSuccess) std::cerr << "cudaEventDestroy during cleanup: " << cudaGetErrorString(status) << '\n';
        }
    }
};
}  // namespace

// Stable=true uses shifted parallel Welford, unlike the original E[x*x]-mean*mean.
// Subtracting a row origin keeps Welford's running mean small. Affine output uses
// the small mean delta directly, avoiding a rounded high-offset FP32 mean.
// Stable=false deliberately preserves the original FP32 moments formula, with
// explicit round-to-nearest arithmetic to prevent compiler FMA contraction.
template <bool Stable>
__global__ void layernorm_cuda_fused(const float* input, float* output,
                                   const float* weight, const float* bias,
                                   float* means, float* stats, std::size_t cols,
                                   float epsilon, bool is_rstd) {
    __shared__ float mean_or_sum[kThreads];
    __shared__ float m2_or_square[kThreads];
    __shared__ unsigned int counts[kThreads];
    const unsigned int tid = threadIdx.x;
    const std::size_t base = static_cast<std::size_t>(blockIdx.x) * cols;
    const float origin = Stable ? input[base] : 0.0f;
    float a = 0.0f, b = 0.0f;
    unsigned int count = 0;
    for (std::size_t col = tid; col < cols; col += kThreads) {
        const float x = input[base + col];
        if (Stable) {
            const float shifted = x - origin;
            ++count;
            const float delta = shifted - a;
            a += delta / static_cast<float>(count);
            b += delta * (shifted - a);
        } else {
            a = __fadd_rn(a, x);
            b = __fadd_rn(b, __fmul_rn(x, x));
        }
    }
    mean_or_sum[tid] = a;
    m2_or_square[tid] = b;
    counts[tid] = count;
    __syncthreads();
    for (unsigned int stride = kThreads / 2; stride; stride >>= 1) {
        if (tid < stride) {
            if (Stable) {
                const unsigned int left = counts[tid], right = counts[tid + stride];
                const unsigned int total = left + right;
                if (right) {
                    const float delta = mean_or_sum[tid + stride] - mean_or_sum[tid];
                    const float ratio = static_cast<float>(right) / static_cast<float>(total);
                    mean_or_sum[tid] += delta * ratio;
                    m2_or_square[tid] += m2_or_square[tid + stride]
                        + delta * delta * static_cast<float>(left) * ratio;
                }
                counts[tid] = total;
            } else {
                mean_or_sum[tid] = __fadd_rn(mean_or_sum[tid], mean_or_sum[tid + stride]);
                m2_or_square[tid] = __fadd_rn(m2_or_square[tid], m2_or_square[tid + stride]);
            }
        }
        __syncthreads();
    }
    const float mean_delta = Stable ? mean_or_sum[0] : mean_or_sum[0] / static_cast<float>(cols);
    const float mean = Stable ? origin + mean_delta : mean_delta;
    const float variance = Stable ? m2_or_square[0] / static_cast<float>(cols)
        : __fsub_rn(m2_or_square[0] / static_cast<float>(cols), __fmul_rn(mean, mean));
    const float rstd = 1.0f / sqrtf(variance + epsilon);
    if (tid == 0) {
        if (means) means[blockIdx.x] = mean;
        if (stats) stats[blockIdx.x] = is_rstd ? rstd : variance;
    }
    for (std::size_t col = tid; col < cols; col += kThreads) {
        const float centered = Stable ? (input[base + col] - origin) - mean_delta : input[base + col] - mean;
        const float gamma = weight ? weight[col] : 1.0f;
        const float beta = bias ? bias[col] : 0.0f;
        output[base + col] = centered * rstd * gamma + beta;
    }
}

namespace {
struct Case {
    std::string name;
    std::size_t rows, cols;
    std::vector<float> x, weight, bias;
    bool rstd = false, write_mean = true, write_stats = true;
};

Case make_case(const std::string& name, std::size_t rows, std::size_t cols, int pattern,
               bool weight, bool bias, bool rstd = false, bool mean = true, bool stats = true) {
    if (!rows || !cols || cols > std::numeric_limits<unsigned int>::max()
        || rows > std::numeric_limits<unsigned int>::max()
        || rows > std::numeric_limits<std::size_t>::max() / cols / sizeof(float))
        throw std::invalid_argument("invalid tensor shape");
    Case c{name, rows, cols, std::vector<float>(rows * cols), {}, {}, rstd, mean, stats};
    std::mt19937 random(20261017);
    std::uniform_real_distribution<float> distribution(-3.0f, 3.0f);
    for (std::size_t i = 0; i < c.x.size(); ++i) {
        if (pattern == 0) c.x[i] = static_cast<float>(i + 1);
        else if (pattern == 1) c.x[i] = distribution(random);
        else if (pattern == 2) c.x[i] = 7.25f;
        else c.x[i] = 100000.0f + static_cast<float>(static_cast<int>(i % 31) - 15) * 0.125f;
    }
    if (weight) {
        c.weight.resize(cols);
        for (std::size_t j = 0; j < cols; ++j) c.weight[j] = pattern == 0 ? 1.0f : 0.5f + static_cast<float>(j % 17) / 17.0f;
    }
    if (bias) {
        c.bias.resize(cols);
        for (std::size_t j = 0; j < cols; ++j) c.bias[j] = pattern == 0 ? 0.0f : static_cast<float>(static_cast<int>(j % 11) - 5) * 0.1f;
    }
    return c;
}

struct Errors {
    bool passed = true;
    double output = 0, mean = 0, variance = 0, stats = 0;
    void merge(const Errors& other) {
        passed = passed && other.passed;
        output = std::max(output, other.output);
        mean = std::max(mean, other.mean);
        variance = std::max(variance, other.variance);
        stats = std::max(stats, other.stats);
    }
};

bool close_value(double actual, double expected, double atol, double rtol, double& max_error) {
    if (!std::isfinite(actual) || !std::isfinite(expected)) {
        // Keep the emitted JSON valid while reporting numerical failure.
        max_error = std::numeric_limits<double>::max();
        return false;
    }
    double error = std::abs(actual - expected);
    max_error = std::max(max_error, error);
    return error <= atol + rtol * std::abs(expected);
}

Errors validate(const Case& c, const std::vector<float>& y, const std::vector<float>& means,
                const std::vector<float>& stats) {
    Errors errors;
    for (std::size_t row = 0; row < c.rows; ++row) {
        double mean = 0.0;
        for (std::size_t col = 0; col < c.cols; ++col) mean += c.x[row * c.cols + col];
        mean /= static_cast<double>(c.cols);
        double variance = 0.0;
        for (std::size_t col = 0; col < c.cols; ++col) {
            double delta = static_cast<double>(c.x[row * c.cols + col]) - mean;
            variance += delta * delta;
        }
        variance /= static_cast<double>(c.cols);
        const double rstd = 1.0 / std::sqrt(variance + static_cast<double>(kEpsilon));
        if (c.write_mean && !close_value(means[row], mean, 0.005, 2e-5, errors.mean)) errors.passed = false;
        if (c.write_stats) {
            const double expected = c.rstd ? rstd : variance;
            if (!close_value(stats[row], expected, 0.005, 2e-5, errors.stats)) errors.passed = false;
            if (!c.rstd) errors.variance = std::max(errors.variance, errors.stats);
        }
        for (std::size_t col = 0; col < c.cols; ++col) {
            double gamma = c.weight.empty() ? 1.0 : c.weight[col];
            double beta = c.bias.empty() ? 0.0 : c.bias[col];
            double expected = (static_cast<double>(c.x[row * c.cols + col]) - mean) * rstd * gamma + beta;
            if (!close_value(y[row * c.cols + col], expected, 3e-4, 3e-4, errors.output)) errors.passed = false;
        }
    }
    return errors;
}

Errors run(const Case& c, bool stable, int launches, bool timing, double* mean_us = nullptr) {
    DeviceArray x(c.x.size()), y(c.x.size()), weight(c.weight.size()), bias(c.bias.size());
    DeviceArray means(c.write_mean ? c.rows : 0), stats(c.write_stats ? c.rows : 0);
    checked(cudaMemcpy(x.ptr, c.x.data(), c.x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy input");
    if (!c.weight.empty()) checked(cudaMemcpy(weight.ptr, c.weight.data(), c.weight.size() * sizeof(float), cudaMemcpyHostToDevice), "copy weight");
    if (!c.bias.empty()) checked(cudaMemcpy(bias.ptr, c.bias.data(), c.bias.size() * sizeof(float), cudaMemcpyHostToDevice), "copy bias");
    auto launch = [&]() {
        if (stable)
            layernorm_cuda_fused<true><<<static_cast<unsigned int>(c.rows), kThreads>>>(x.ptr, y.ptr, weight.ptr, bias.ptr, means.ptr, stats.ptr, c.cols, kEpsilon, c.rstd);
        else
            layernorm_cuda_fused<false><<<static_cast<unsigned int>(c.rows), kThreads>>>(x.ptr, y.ptr, weight.ptr, bias.ptr, means.ptr, stats.ptr, c.cols, kEpsilon, c.rstd);
        checked(cudaGetLastError(), "layernorm_cuda_fused launch");
    };
    if (timing) {
        for (int i = 0; i < 20; ++i) launch();
        checked(cudaDeviceSynchronize(), "warmup synchronize");
        Event start, stop;
        checked(cudaEventRecord(start.value), "cudaEventRecord start");
        for (int i = 0; i < launches; ++i) launch();
        checked(cudaEventRecord(stop.value), "cudaEventRecord stop");
        checked(cudaEventSynchronize(stop.value), "cudaEventSynchronize");
        float milliseconds = 0;
        checked(cudaEventElapsedTime(&milliseconds, start.value, stop.value), "cudaEventElapsedTime");
        *mean_us = static_cast<double>(milliseconds) * 1000.0 / launches;
        start.release();
        stop.release();
    } else {
        for (int i = 0; i < launches; ++i) launch();
        checked(cudaDeviceSynchronize(), "kernel synchronize");
    }
    std::vector<float> host_y(c.x.size()), host_means(c.write_mean ? c.rows : 0), host_stats(c.write_stats ? c.rows : 0);
    checked(cudaMemcpy(host_y.data(), y.ptr, host_y.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy output");
    if (c.write_mean) checked(cudaMemcpy(host_means.data(), means.ptr, host_means.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy mean");
    if (c.write_stats) checked(cudaMemcpy(host_stats.data(), stats.ptr, host_stats.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy statistics");
    Errors result = validate(c, host_y, host_means, host_stats);
    x.release(); y.release(); weight.release(); bias.release(); means.release(); stats.release();
    return result;
}

void print_errors(const Errors& errors) {
    std::cout << ",\"passed\":" << (errors.passed ? "true" : "false")
        << ",\"max_abs_output_error\":" << errors.output
        << ",\"max_abs_mean_error\":" << errors.mean
        << ",\"max_abs_variance_error\":" << errors.variance
        << ",\"max_abs_stat_error\":" << errors.stats;
}

void usage() {
    std::cerr << "Usage: layernorm_cuda.exe [--self-test|--moments-check|--profile|--time]\n";
}
}  // namespace

int main(int argc, char** argv) {
    std::cout << std::setprecision(17);
    std::string mode = argc == 1 ? "--self-test" : argv[1];
    if (argc > 2 || (mode != "--self-test" && mode != "--moments-check" && mode != "--profile" && mode != "--time")) {
        usage();
        return 2;
    }
    try {
        if (mode == "--self-test") {
            std::vector<Case> cases;
            cases.push_back(make_case("legacy", 64, 1024, 0, true, true));
            cases.push_back(make_case("random_affine", 64, 1024, 1, true, true));
            cases.push_back(make_case("tiny", 1, 1, 1, false, false));
            cases.push_back(make_case("tails", 7, 1003, 1, true, true));
            cases.push_back(make_case("constant", 3, 33, 2, false, false));
            cases.push_back(make_case("high_offset", 4, 1024, 3, true, true));
            cases.push_back(make_case("rstd_bias_only", 5, 259, 1, false, true, true));
            cases.push_back(make_case("weight_only_null_stats", 2, 513, 1, true, false, false, false, false));
            cases.push_back(make_case("null_mean", 2, 17, 1, false, false, false, false, true));
            cases.push_back(make_case("null_stats", 3, 65, 1, false, false, false, true, false));
            Errors combined;
            for (const Case& c : cases) {
                Errors errors = run(c, true, 1, false);
                if (!errors.passed) std::cerr << "failed case: " << c.name << '\n';
                combined.merge(errors);
            }
            std::cout << "{\"mode\":\"self-test\",\"cases\":" << cases.size();
            print_errors(combined);
            std::cout << "}\n";
            return combined.passed ? 0 : 1;
        }
        Case legacy = make_case("legacy", 64, 1024, 0, true, true);
        if (mode == "--moments-check") {
            Errors errors = run(legacy, false, 1, false);
            std::cout << "{\"mode\":\"moments-check\"";
            print_errors(errors);
            std::cout << "}\n";
            return errors.passed ? 0 : 1;
        }
        if (mode == "--profile") {
            // Exactly one warmup plus three measured launches; no other GPU kernel.
            Errors errors = run(legacy, true, 4, false);
            std::cout << "{\"mode\":\"profile\",\"rows\":64,\"cols\":1024,\"launches\":4";
            print_errors(errors);
            std::cout << "}\n";
            return errors.passed ? 0 : 1;
        }
        double mean_us = 0;
        Errors errors = run(legacy, true, 500, true, &mean_us);
        std::cout << "{\"mode\":\"time\",\"rows\":64,\"cols\":1024,\"warmup\":20,\"iterations\":500,\"mean_us\":" << mean_us;
        print_errors(errors);
        std::cout << "}\n";
        return errors.passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
