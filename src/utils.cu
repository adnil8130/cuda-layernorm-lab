#include "utils.cuh"
#include <cmath>

void _cudaCheck(cudaError_t error, const char *file, int line) {
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s:%d: %s\n", file, line, cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }
    return;
}

void randomize_matrix(float *mat, int N) {
    std::random_device rd;  
    std::mt19937 gen(rd()); // 使用随机设备初始化生成器  

    // 创建一个在[-10, 10]之间均匀分布的分布对象  
    std::uniform_int_distribution<> dis(-10, 10); 
    for (int i = 0; i < N; i++) {
        // 生成随机数
        mat[i] = dis(gen);  
    }
}

void print_matrix(float* a, int M, int N) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            printf("%11.6f ", a[i * N + j]);
        }
        printf("\n");
    }
    printf("\n");
}

bool verify_matrix(float *mat1, float *mat2, size_t N) {
    if (!mat1 || !mat2) {
        return false;
    }
    for (size_t i = 0; i < N; i++) {
        const double diff = std::fabs((double) mat1[i] - (double) mat2[i]);
        if (!std::isfinite(mat1[i]) || !std::isfinite(mat2[i]) || diff > 1e-4) {
            printf("Error: mat1[%zu]=%5.6f, mat2[%zu]=%5.6f\n", i, mat1[i], i, mat2[i]);
            return false;
        }
    }
    return true;
}
