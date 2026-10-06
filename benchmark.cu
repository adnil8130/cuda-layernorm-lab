// Reuse the actual CPU function and kernels; this file supplies the benchmark main.
#define main layernorm_demo_main
#include "layernorm.cu"
#undef main

#include <vector>
#include <random>

static double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

static bool benchmark_shape(int rows, int width, FILE* csv) {
    const size_t count = size_t(rows) * width;
    const size_t matrix_bytes = count * sizeof(float);
    const size_t affine_bytes = width * sizeof(float);
    const int rounds = 5, repeats = 200, transfer_repeats = 20, warmups = 20;
    std::vector<float> x(count), gamma(width), beta(width), cpu(count), gpu(count);
    std::vector<float> mean(rows), variance(rows);
    std::mt19937 rng(20261006);
    std::uniform_int_distribution<int> random_int(-10, 10);
    for (float& value : x) value = float(random_int(rng));
    for (int j = 0; j < width; ++j) {
        gamma[j] = 0.25f * float(j % 7 - 3);
        beta[j] = 0.125f * float(j % 5 - 2);
    }
    auto cpu_call = [&] {
        layernorm(x.data(), cpu.data(), mean.data(), variance.data(),
                  gamma.data(), beta.data(), rows, width);
    };
    float *dx, *dy, *dm, *dv, *dg, *db;
    cudaCheck(cudaMalloc(&dx, matrix_bytes)); cudaCheck(cudaMalloc(&dy, matrix_bytes));
    cudaCheck(cudaMalloc(&dm, rows * sizeof(float))); cudaCheck(cudaMalloc(&dv, rows * sizeof(float)));
    cudaCheck(cudaMalloc(&dg, affine_bytes)); cudaCheck(cudaMalloc(&db, affine_bytes));
    auto upload = [&] {
        cudaCheck(cudaMemcpy(dx, x.data(), matrix_bytes, cudaMemcpyHostToDevice));
        cudaCheck(cudaMemcpy(dg, gamma.data(), affine_bytes, cudaMemcpyHostToDevice));
        cudaCheck(cudaMemcpy(db, beta.data(), affine_bytes, cudaMemcpyHostToDevice));
    };
    auto gpu_call = [&] { call_layernorm_v1(dx, dy, dm, dv, dg, db, rows, width); };
    upload();
    for (int i = 0; i < warmups; ++i) { cpu_call(); gpu_call(); }
    cudaCheck(cudaDeviceSynchronize());
    cudaCheck(cudaMemcpy(gpu.data(), dy, matrix_bytes, cudaMemcpyDeviceToHost));
    bool passed = verify_matrix(gpu.data(), cpu.data(), count);
    cudaEvent_t start_event, stop_event;
    cudaCheck(cudaEventCreate(&start_event)); cudaCheck(cudaEventCreate(&stop_event));
    std::vector<double> cpu_ms, gpu_ms, transfer_ms;
    for (int round = 0; round < rounds && passed; ++round) {
        const auto cpu_start = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i) cpu_call();
        const auto cpu_stop = std::chrono::steady_clock::now();
        const double cpu_average = std::chrono::duration<double, std::milli>(cpu_stop - cpu_start).count() / repeats;

        // One event pair around the whole batch; allocation/copies/warmup are excluded.
        cudaCheck(cudaEventRecord(start_event));
        for (int i = 0; i < repeats; ++i) gpu_call();
        cudaCheck(cudaEventRecord(stop_event));
        cudaCheck(cudaEventSynchronize(stop_event));
        float elapsed_ms = 0;
        cudaCheck(cudaEventElapsedTime(&elapsed_ms, start_event, stop_event));
        const double gpu_average = elapsed_ms / repeats;
        cudaCheck(cudaMemcpy(gpu.data(), dy, matrix_bytes, cudaMemcpyDeviceToHost));
        passed = verify_matrix(gpu.data(), cpu.data(), count);

        // Pageable host buffers; reupload x/gamma/beta and read back y every call.
        // Device buffers are reused, so allocation is excluded here too.
        const auto transfer_start = std::chrono::steady_clock::now();
        for (int i = 0; i < transfer_repeats; ++i) {
            upload(); gpu_call();
            cudaCheck(cudaMemcpy(gpu.data(), dy, matrix_bytes, cudaMemcpyDeviceToHost));
        }
        const auto transfer_stop = std::chrono::steady_clock::now();
        const double transfer_average = std::chrono::duration<double, std::milli>(transfer_stop - transfer_start).count() / transfer_repeats;
        passed = passed && verify_matrix(gpu.data(), cpu.data(), count);
        cpu_ms.push_back(cpu_average); gpu_ms.push_back(gpu_average); transfer_ms.push_back(transfer_average);
        printf("[%d,%d] round=%d CPU=%.6f ms GPU_resident=%.6f ms GPU_with_copies=%.6f ms %s\n",
               rows, width, round + 1, cpu_average, gpu_average, transfer_average, passed ? "PASS" : "FAIL");
        fprintf(csv, "%d,%d,%d,%.9f,%.9f,%.9f,%s\n", rows, width, round + 1,
                cpu_average, gpu_average, transfer_average, passed ? "PASS" : "FAIL");
    }
    if (passed) {
        const double cpu_median = median(cpu_ms), gpu_median = median(gpu_ms), transfer_median = median(transfer_ms);
        printf("MEDIAN [%d,%d] CPU=%.6f ms GPU_resident=%.6f ms speedup=%.2fx GPU_with_copies=%.6f ms speedup=%.2fx\n",
               rows, width, cpu_median, gpu_median, cpu_median / gpu_median, transfer_median, cpu_median / transfer_median);
    }
    cudaCheck(cudaEventDestroy(start_event)); cudaCheck(cudaEventDestroy(stop_event));
    cudaCheck(cudaFree(dx)); cudaCheck(cudaFree(dy)); cudaCheck(cudaFree(dm));
    cudaCheck(cudaFree(dv)); cudaCheck(cudaFree(dg)); cudaCheck(cudaFree(db));
    return passed;
}

int main() {
    cudaDeviceProp prop;
    cudaCheck(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s, compute capability %d.%d\n", prop.name, prop.major, prop.minor);
    printf("Block size: %zu threads; %zu warps per block\n", BLOCK_SIZE, BLOCK_SIZE / 32);
    printf("FP32 input/output; CPU single-thread double accumulation; GPU FP32 accumulation\n");
    printf("Seed=20261006; warmup=20; rounds=5; resident repeats=200; transfer repeats=20\n");
    FILE* csv = fopen("benchmark.csv", "w");
    if (!csv) { fprintf(stderr, "Cannot write benchmark.csv\n"); return 1; }
    fprintf(csv, "rows,width,round,cpu_ms,gpu_resident_ms,gpu_with_copies_ms,status\n");
    // Follow the shape edited in layernorm.cu, then retain the 2048-column comparison.
    bool passed = benchmark_shape(BATCH_SIZE, HIDDEN_SIZE, csv);
    if (passed && HIDDEN_SIZE != 2048)
        passed = benchmark_shape(BATCH_SIZE, 2048, csv);
    fclose(csv);
    printf("Benchmark: %s; raw samples: benchmark.csv\n", passed ? "PASS" : "FAIL");
    return passed ? 0 : 1;
}
