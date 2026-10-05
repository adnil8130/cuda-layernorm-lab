#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <float.h>
#include "utils.cuh"

const int BATCH_SIZE = 4;
const int HIDDEN_SIZE = 4;
constexpr size_t BLOCK_SIZE = 128;
const int REPEAT_TIMES = 10;   
const float EPSILON = 1e-5;

void layernorm(float* input, float* output, float* mean, float* variance, float* gamma, float* beta, const int batch_size, const int hidden_size) {  
    // 计算每行平均值
    for (int i = 0; i < batch_size; i++) {
        for (int j = 0; j < hidden_size; j++) {
            mean[i] += input[i * hidden_size + j];
        }
        mean[i] /= hidden_size;
    }
    // 计算每行方差
    for (int i = 0; i < batch_size; i++) {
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

int main() {
    // 初始化CPU变量,并随机化
    float* input_cpu = (float*)malloc(sizeof(float) * BATCH_SIZE * HIDDEN_SIZE);
    float* mean_cpu = (float*)malloc(sizeof(float) * BATCH_SIZE);
    float* variance_cpu = (float*)malloc(sizeof(float) * BATCH_SIZE);
    float* output_cpu = (float*)malloc(sizeof(float) * BATCH_SIZE * HIDDEN_SIZE);
    float* gamma_cpu = (float*)malloc(sizeof(float) * HIDDEN_SIZE);
    float* beta_cpu = (float*)malloc(sizeof(float) * HIDDEN_SIZE);
    randomize_matrix(input_cpu, BATCH_SIZE * HIDDEN_SIZE);
    print_matrix(input_cpu, BATCH_SIZE, HIDDEN_SIZE);
    randomize_matrix(gamma_cpu, HIDDEN_SIZE);
    print_matrix(gamma_cpu, HIDDEN_SIZE);
    randomize_matrix(beta_cpu, HIDDEN_SIZE);
    print_matrix(beta_cpu, HIDDEN_SIZE);
    float total_time_h = TIME_RECORD(REPEAT_TIMES, ([&]{layernorm(input_cpu, output_cpu, mean_cpu, variance_cpu, gamma_cpu, beta_cpu, BATCH_SIZE, HIDDEN_SIZE);}));
    printf("[layernorm_cpu]: total_time_h = %f ms\n", total_time_h / REPEAT_TIMES);
    print_matrix(output_cpu, BATCH_SIZE, HIDDEN_SIZE);


    // float* input_device = nullptr;
    // float* mean_device = nullptr;
    // float* std_device = nullptr;
    // float* output_device = nullptr;

}
