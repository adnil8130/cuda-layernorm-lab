// Compile the actual learning implementation with a separate test entry point.
#define main layernorm_demo_main
#include "../layernorm.cu"
#undef main

#include <cmath>

static bool close_value(float actual, double expected) {
    return std::isfinite(actual) &&
           std::fabs(actual - expected) <= 1e-5 + 1e-5 * std::fabs(expected);
}

int main() {
    float input[] = {1, 2, 3, 4, 7, 7, 7, 7};
    float gamma[] = {1, 2, -1, 0.5f};
    float beta[] = {0, 1, 2, -3};
    float output[8] = {};
    // Nonzero initial values reproduce reuse of uninitialized/stale buffers.
    float mean[] = {100, -100};
    float variance[] = {100, 100};
    for (int call = 0; call < 3; ++call) {
        layernorm(input, output, mean, variance, gamma, beta, 2, 4);
        if (!close_value(mean[0], 2.5) || !close_value(variance[0], 1.25) ||
            !close_value(mean[1], 7) || !close_value(variance[1], 0)) {
            printf("FAIL: reused statistics, call=%d mean=%f variance=%f\n",
                   call, mean[0], variance[0]);
            return 1;
        }
        for (int j = 0; j < 4; ++j) {
            const double expected = gamma[j] * (input[j] - 2.5) /
                                    std::sqrt(1.25 + EPSILON) + beta[j];
            if (!close_value(output[j], expected) ||
                !close_value(output[4 + j], beta[j])) {
                printf("FAIL: affine/constant row, call=%d col=%d\n", call, j);
                return 1;
            }
        }
    }
    float singleton = -5, singleton_output = 0, singleton_mean = 9, singleton_var = 9;
    layernorm(&singleton, &singleton_output, &singleton_mean, &singleton_var,
              gamma, beta, 1, 1);
    if (!close_value(singleton_output, beta[0]) ||
        !close_value(singleton_mean, -5) || !close_value(singleton_var, 0)) {
        printf("FAIL: N=1\n");
        return 1;
    }
    float expected[] = {1};
    float invalid[] = {NAN};
    if (verify_matrix(invalid, expected, 1)) {
        printf("FAIL: NaN verification must fail\n");
        return 1;
    }
    printf("PASS: known mean/variance, affine, constant row, repeated calls, N=1, NaN rejection\n");
    return 0;
}
