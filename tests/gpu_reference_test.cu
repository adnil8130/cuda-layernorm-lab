// Call the learning implementation itself; keep the demo main out of the test.
#define main layernorm_demo_main
#include "../layernorm.cu"
#undef main

#include <vector>
#include <random>

using LayerNormLauncher = void (*)(float*, float*, float*, float*, float*, float*,
                                   const int, const int);

static bool close_to_reference(float actual, double expected) {
    return std::isfinite(actual) &&
           std::fabs(actual - expected) <= 1e-4 + 1e-4 * std::fabs(expected);
}

static bool run_case(const char* version, LayerNormLauncher launch,
                     int rows, int width, bool constant, bool sequential = false) {
    const size_t count = size_t(rows) * width;
    std::vector<float> x(count), gamma(width), beta(width), cpu(count), gpu(count);
    std::vector<float> cpu_mean(rows), cpu_var(rows), gpu_mean(rows), gpu_var(rows);
    std::vector<double> ref_mean(rows), ref_var(rows), ref_output(count);
    std::mt19937 rng(20261006);
    std::uniform_int_distribution<int> random_int(-10, 10);
    for (size_t k = 0; k < count; ++k)
        x[k] = constant ? 7.0f : (sequential ? float(k + 1) : float(random_int(rng)));
    for (int j = 0; j < width; ++j) {
        gamma[j] = 0.25f * float(j % 7 - 3);
        beta[j] = 0.125f * float(j % 5 - 2);
    }
    for (int i = 0; i < rows; ++i) {
        double sum = 0, squared_diff_sum = 0;
        for (int j = 0; j < width; ++j) sum += x[size_t(i) * width + j];
        ref_mean[i] = sum / width;
        for (int j = 0; j < width; ++j) {
            double diff = double(x[size_t(i) * width + j]) - ref_mean[i];
            squared_diff_sum += diff * diff;
        }
        ref_var[i] = squared_diff_sum / width;
        for (int j = 0; j < width; ++j)
            ref_output[size_t(i) * width + j] =
                gamma[j] * (double(x[size_t(i) * width + j]) - ref_mean[i]) /
                std::sqrt(ref_var[i] + EPSILON) + beta[j];
    }
    layernorm(x.data(), cpu.data(), cpu_mean.data(), cpu_var.data(),
              gamma.data(), beta.data(), rows, width);
    for (size_t k = 0; k < count; ++k) {
        if (!close_to_reference(cpu[k], ref_output[k])) {
            printf("FAIL %s CPU [%d,%d] index=%zu actual=%g reference=%.9g\n",
                   version, rows, width, k, cpu[k], ref_output[k]);
            return false;
        }
    }
    float *dx, *dy, *dm, *dv, *dg, *db;
    cudaCheck(cudaMalloc(&dx, count * sizeof(float)));
    cudaCheck(cudaMalloc(&dy, count * sizeof(float)));
    cudaCheck(cudaMalloc(&dm, rows * sizeof(float)));
    cudaCheck(cudaMalloc(&dv, rows * sizeof(float)));
    cudaCheck(cudaMalloc(&dg, width * sizeof(float)));
    cudaCheck(cudaMalloc(&db, width * sizeof(float)));
    cudaCheck(cudaMemcpy(dx, x.data(), count * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(dg, gamma.data(), width * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(db, beta.data(), width * sizeof(float), cudaMemcpyHostToDevice));
    // Deliberately dirty statistics: callers must not need zero-filled output buffers.
    std::vector<float> dirty(rows, 123.0f);
    cudaCheck(cudaMemcpy(dm, dirty.data(), rows * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(dv, dirty.data(), rows * sizeof(float), cudaMemcpyHostToDevice));
    bool passed = true;
    double max_abs = 0;
    for (int repeat = 0; repeat < 3 && passed; ++repeat) {
        launch(dx, dy, dm, dv, dg, db, rows, width);
        cudaCheck(cudaGetLastError());
        cudaCheck(cudaDeviceSynchronize());
        cudaCheck(cudaMemcpy(gpu.data(), dy, count * sizeof(float), cudaMemcpyDeviceToHost));
        cudaCheck(cudaMemcpy(gpu_mean.data(), dm, rows * sizeof(float), cudaMemcpyDeviceToHost));
        cudaCheck(cudaMemcpy(gpu_var.data(), dv, rows * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < rows && passed; ++i) {
            if (!close_to_reference(gpu_mean[i], ref_mean[i]) ||
                !close_to_reference(gpu_var[i], ref_var[i])) {
                printf("FAIL %s GPU stats [%d,%d] repeat=%d row=%d mean=%g expected=%.9g var=%g expected=%.9g\n",
                       version, rows, width, repeat, i, gpu_mean[i], ref_mean[i], gpu_var[i], ref_var[i]);
                passed = false;
            }
        }
        for (size_t k = 0; k < count && passed; ++k) {
            max_abs = std::max(max_abs, std::fabs(double(gpu[k]) - ref_output[k]));
            if (!close_to_reference(gpu[k], ref_output[k]) ||
                !close_to_reference(gpu[k], cpu[k])) {
                printf("FAIL %s GPU output [%d,%d] repeat=%d index=%zu actual=%g reference=%.9g CPU=%g\n",
                       version, rows, width, repeat, k, gpu[k], ref_output[k], cpu[k]);
                passed = false;
            }
        }
    }
    cudaCheck(cudaFree(dx)); cudaCheck(cudaFree(dy));
    cudaCheck(cudaFree(dm)); cudaCheck(cudaFree(dv));
    cudaCheck(cudaFree(dg)); cudaCheck(cudaFree(db));
    if (passed) printf("PASS %s [%d,%d] %s: 3 calls, max_abs_vs_double=%.9g\n",
                       version, rows, width, constant ? "constant" : (sequential ? "sequential" : "seeded random"), max_abs);
    return passed;
}

static bool run_suite(const char* version, LayerNormLauncher launch) {
    int cases = 0;
    auto check = [&](int rows, int width, bool constant, bool sequential = false) {
        if (!run_case(version, launch, rows, width, constant, sequential)) return false;
        ++cases;
        return true;
    };
    if (!check(2, 1024, false)) return false;
    const int widths[] = {1, 31, 32, 33, 128, 1024, 1025, 2048};
    for (int width : widths) {
        if (!check(3, width, false) || !check(3, width, true)) return false;
    }
    if (!check(64, 1024, false) || !check(64, 2048, false) ||
        !check(64, 1024, false, true) || !check(64, 2048, false, true)) return false;
    printf("PASS %s: all %d GPU cases; finite statistics/output; CPU and double reference; repeated calls\n",
           version, cases);
    return true;
}

int main() {
    // Both versions use identical seeded inputs, shapes and independent double
    // references. Keep every repeated-call/statistics check for each launcher.
    if (!run_case("large-default",call_layernorm_best,4096,1024,false) || !run_suite("default",call_layernorm_best)) return 1;
    if (!run_case("large-short",call_layernorm_short,4096,1024,false) || !run_suite("short",call_layernorm_short)) return 1;
    if (!run_case("large-unroll",call_layernorm_unroll,4096,1024,false) || !run_suite("unroll",call_layernorm_unroll)) return 1;
    if (!run_case("large-packed",call_layernorm_packed,4096,1024,false) || !run_suite("packed",call_layernorm_packed)) return 1;
    if (!run_case("large-vec",call_layernorm_vector,4096,1024,false) || !run_suite("vector",call_layernorm_vector)) return 1;
    if (!run_case("large",call_layernorm_tuned,4096,1024,false)) return 1;
    if (!run_suite("candidate", call_layernorm_tuned)) return 1;
    if (!run_suite("v1", call_layernorm_v1)) return 1;
    if (!run_suite("v2", call_layernorm_v2)) return 1;
    printf("PASS: all launcher suites and large-shape checks\n");
    return 0;
}
