#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <float.h>
#include <cmath>
#include <chrono>
#include <cstring>
#include "utils.cuh"

const int BATCH_SIZE = 64;
const int HIDDEN_SIZE = 2048;
constexpr size_t BLOCK_SIZE = 128;
const int REPEAT_TIMES = 10;   
const float EPSILON = 1e-5f;

void layernorm(float* input, float* output, float* mean, float* variance, float* gamma, float* beta, const int batch_size, const int hidden_size) {  
    // 计算每行平均值
    for (int i = 0; i < batch_size; i++) {
        mean[i] = 0.0f;  // 每次调用都重新计算，不能累加上一次的统计量。
        for (int j = 0; j < hidden_size; j++) {
            mean[i] += input[i * hidden_size + j];
        }
        mean[i] /= hidden_size;
    }
    // 计算每行方差
    for (int i = 0; i < batch_size; i++) {
        variance[i] = 0.0f;
        for (int j = 0; j < hidden_size; j++) {
            variance[i] += (input[i * hidden_size + j] - mean[i]) * (input[i * hidden_size + j] - mean[i]);
        }
        variance[i] /= hidden_size;
    }

    // 计算每行输出
    for (int i = 0; i < batch_size; i++) {
        for (int j = 0; j < hidden_size; j++) {
            output[i * hidden_size + j] = gamma[j] * (input[i * hidden_size + j] - mean[i]) / sqrt(variance[i] + EPSILON) + beta[j];
        }
    }
}

int main(int argc, char** argv) {
    const bool random_input = argc == 2 && std::strcmp(argv[1], "--random") == 0;
    if (argc > 1 && !random_input) {
        fprintf(stderr, "Usage: layernorm_cpu.exe [--random]\n");
        return 1;
    }
    // 分配 CPU 缓冲区；默认使用固定输入，--random 切换为随机输入。
    float* input_cpu = (float*)malloc(sizeof(float) * BATCH_SIZE * HIDDEN_SIZE);
    float* mean_cpu = (float*)malloc(sizeof(float) * BATCH_SIZE);
    float* variance_cpu = (float*)malloc(sizeof(float) * BATCH_SIZE);
    float* output_cpu = (float*)malloc(sizeof(float) * BATCH_SIZE * HIDDEN_SIZE);
    float* gamma_cpu = (float*)malloc(sizeof(float) * HIDDEN_SIZE);
    float* beta_cpu = (float*)malloc(sizeof(float) * HIDDEN_SIZE);
    if (!input_cpu || !mean_cpu || !variance_cpu || !output_cpu || !gamma_cpu || !beta_cpu) {
        fprintf(stderr, "CPU allocation failed\n");
        free(input_cpu); free(mean_cpu); free(variance_cpu);
        free(output_cpu); free(gamma_cpu); free(beta_cpu);
        return 1;
    }
    if (random_input) {
        randomize_matrix(input_cpu, BATCH_SIZE * HIDDEN_SIZE);
        randomize_matrix(gamma_cpu, HIDDEN_SIZE);
        randomize_matrix(beta_cpu, HIDDEN_SIZE);
    } else {
        // 默认例子方便手算：每行都是 [1,2,3,4] 的平移。
        for (int i = 0; i < BATCH_SIZE * HIDDEN_SIZE; ++i) input_cpu[i] = float(i + 1);
        for (int j = 0; j < HIDDEN_SIZE; ++j) { gamma_cpu[j] = 1.0f; beta_cpu[j] = 0.0f; }
    }
    // printf("Input [%d,%d], eps=%g\n", BATCH_SIZE, HIDDEN_SIZE, EPSILON);
    // print_matrix(input_cpu, BATCH_SIZE, HIDDEN_SIZE);
    // printf("Gamma [1,%d]\n", HIDDEN_SIZE);
    // print_matrix(gamma_cpu, 1, HIDDEN_SIZE);
    // printf("Beta [1,%d]\n", HIDDEN_SIZE);
    // print_matrix(beta_cpu, 1, HIDDEN_SIZE);
    // CPU 计时使用 CPU 时钟；这里不创建 CUDA event 或启动 kernel。
    layernorm(input_cpu, output_cpu, mean_cpu, variance_cpu, gamma_cpu, beta_cpu, BATCH_SIZE, HIDDEN_SIZE);
    const auto start = std::chrono::steady_clock::now();
    for (int repeat = 0; repeat < REPEAT_TIMES; ++repeat)
        layernorm(input_cpu, output_cpu, mean_cpu, variance_cpu, gamma_cpu, beta_cpu, BATCH_SIZE, HIDDEN_SIZE);
    const auto stop = std::chrono::steady_clock::now();
    const double total_time_h = std::chrono::duration<double, std::milli>(stop - start).count();
    printf("[layernorm_cpu]: average_time = %.6f ms (tiny CPU example)\n", total_time_h / REPEAT_TIMES);
    // printf("Mean [1,%d]\n", BATCH_SIZE);
    // print_matrix(mean_cpu, 1, BATCH_SIZE);
    // printf("Variance [1,%d]\n", BATCH_SIZE);
    // print_matrix(variance_cpu, 1, BATCH_SIZE);
    // printf("Output [%d,%d]\n", BATCH_SIZE, HIDDEN_SIZE);
    // print_matrix(output_cpu, BATCH_SIZE, HIDDEN_SIZE);


    // float* input_device = nullptr;
    // float* mean_device = nullptr;
    // float* std_device = nullptr;
    // float* output_device = nullptr;

    bool finite = true;
    for (int i = 0; i < BATCH_SIZE * HIDDEN_SIZE; ++i) finite &= std::isfinite(output_cpu[i]);
    free(input_cpu); free(mean_cpu); free(variance_cpu);
    free(output_cpu); free(gamma_cpu); free(beta_cpu);
    return finite ? 0 : 1;
}
