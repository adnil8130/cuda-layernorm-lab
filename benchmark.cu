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

using LayernormCall = void (*)(float*, float*, float*, float*, float*, float*, int, int);

struct BenchmarkImplementation {
    const char* name;
    LayernormCall launch;
    std::vector<double> resident_ms;
    std::vector<double> transfer_ms;
};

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
    BenchmarkImplementation implementations[] = {
        {"v1_three_kernel", call_layernorm_v1, {}, {}},
        {"optimized", call_layernorm_best, {}, {}}
    };
    auto gpu_call = [&](const BenchmarkImplementation& implementation) {
        implementation.launch(dx, dy, dm, dv, dg, db, rows, width);
    };
    upload();
    for (int i = 0; i < warmups; ++i) cpu_call();
    bool passed = true;
    for (const auto& implementation : implementations) {
        for (int i = 0; i < warmups; ++i) gpu_call(implementation);
        cudaCheck(cudaDeviceSynchronize());
        cudaCheck(cudaMemcpy(gpu.data(), dy, matrix_bytes, cudaMemcpyDeviceToHost));
        const bool warmup_passed = verify_matrix(gpu.data(), cpu.data(), count);
        printf("[%d,%d] implementation=%s warmup %s\n", rows, width,
               implementation.name, warmup_passed ? "PASS" : "FAIL");
        passed = passed && warmup_passed;
    }
    cudaEvent_t start_event, stop_event;
    cudaCheck(cudaEventCreate(&start_event)); cudaCheck(cudaEventCreate(&stop_event));
    std::vector<double> cpu_ms;
    // Both measurements reuse these allocations and compare with this round's CPU output.
    auto measure_gpu = [&](BenchmarkImplementation& implementation, int round, double cpu_average) {
        // One event pair around the whole resident batch excludes copies/allocation/warmup.
        cudaCheck(cudaEventRecord(start_event));
        for (int i = 0; i < repeats; ++i) gpu_call(implementation);
        cudaCheck(cudaEventRecord(stop_event));
        cudaCheck(cudaEventSynchronize(stop_event));
        float elapsed_ms = 0;
        cudaCheck(cudaEventElapsedTime(&elapsed_ms, start_event, stop_event));
        const double gpu_average = elapsed_ms / repeats;
        cudaCheck(cudaMemcpy(gpu.data(), dy, matrix_bytes, cudaMemcpyDeviceToHost));
        const bool resident_passed = verify_matrix(gpu.data(), cpu.data(), count);

        // Pageable buffers: every call uploads x/gamma/beta and downloads y.
        // Device allocations and CPU reference calculation stay outside the timer.
        const auto transfer_start = std::chrono::steady_clock::now();
        for (int i = 0; i < transfer_repeats; ++i) {
            upload(); gpu_call(implementation);
            cudaCheck(cudaMemcpy(gpu.data(), dy, matrix_bytes, cudaMemcpyDeviceToHost));
        }
        const auto transfer_stop = std::chrono::steady_clock::now();
        const double transfer_average = std::chrono::duration<double, std::milli>(transfer_stop - transfer_start).count() / transfer_repeats;
        const bool transfer_passed = verify_matrix(gpu.data(), cpu.data(), count);
        const bool measurement_passed = resident_passed && transfer_passed;
        implementation.resident_ms.push_back(gpu_average);
        implementation.transfer_ms.push_back(transfer_average);
        printf("[%d,%d] round=%d implementation=%s CPU=%.6f ms GPU_resident=%.6f ms GPU_with_copies=%.6f ms resident=%s copies=%s\n",
               rows, width, round + 1, implementation.name, cpu_average, gpu_average,
               transfer_average, resident_passed ? "PASS" : "FAIL", transfer_passed ? "PASS" : "FAIL");
        fprintf(csv, "%d,%d,%d,%s,%.9f,%.9f,%.9f,%s\n", rows, width, round + 1,
                implementation.name, cpu_average, gpu_average, transfer_average,
                measurement_passed ? "PASS" : "FAIL");
        return measurement_passed;
    };
    for (int round = 0; round < rounds && passed; ++round) {
        const auto cpu_start = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i) cpu_call();
        const auto cpu_stop = std::chrono::steady_clock::now();
        const double cpu_average = std::chrono::duration<double, std::milli>(cpu_stop - cpu_start).count() / repeats;

        cpu_ms.push_back(cpu_average);
        // Sequential execution, reversing v1/v2 order every round to limit order bias.
        for (int position = 0; position < 2; ++position) {
            const int index = (round + position) % 2;
            const bool implementation_passed = measure_gpu(implementations[index], round, cpu_average);
            passed = passed && implementation_passed;
        }
    }
    if (passed) {
        const double cpu_median = median(cpu_ms);
        for (const auto& implementation : implementations) {
            const double gpu_median = median(implementation.resident_ms);
            const double transfer_median = median(implementation.transfer_ms);
            printf("MEDIAN [%d,%d] implementation=%s CPU=%.6f ms GPU_resident=%.6f ms GPU_with_copies=%.6f ms CPU/GPU_resident=%.2fx CPU/GPU_with_copies=%.2fx (auxiliary)\n",
                   rows, width, implementation.name, cpu_median, gpu_median, transfer_median,
                   cpu_median / gpu_median, cpu_median / transfer_median);
        }
        printf("v1/optimized [%d,%d] resident=%.3fx with_copies=%.3fx (ratios of five-round medians)\n",
               rows, width,
               median(implementations[0].resident_ms) / median(implementations[1].resident_ms),
               median(implementations[0].transfer_ms) / median(implementations[1].transfer_ms));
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
    fprintf(csv, "rows,width,round,implementation,cpu_ms,gpu_resident_ms,gpu_with_copies_ms,status\n");
    // Follow the shape edited in layernorm.cu, then retain the 2048-column comparison.
    bool passed = benchmark_shape(BATCH_SIZE, HIDDEN_SIZE, csv);
    if (passed && HIDDEN_SIZE != 2048)
        passed = benchmark_shape(BATCH_SIZE, 2048, csv);
    fclose(csv);
    printf("Benchmark: %s; raw samples: benchmark.csv\n", passed ? "PASS" : "FAIL");
    return passed ? 0 : 1;
}
