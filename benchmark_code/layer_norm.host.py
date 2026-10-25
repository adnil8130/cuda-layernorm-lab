#include "plugin.h"
#include "xpu/refactor/impl_public/wrapper_check.h"

namespace xpu3 {
template <typename T, typename TW>
__attribute__((global)) void layer_norm_fwd_newhire(float, int64_t, int64_t, const T*, T*, const TW*, const TW*, float*,
                                                    float*, bool);                                             
}

namespace api = baidu::xpu::api;

namespace xdnn_plugin {

// CPU implementation
template <typename T, typename TW>
static int cpu_wrapper(api::Context* ctx, const T* x, T* y, int64_t m, int64_t n, float eps, const TW* scale,
                       const TW* bias, float* mean, float* var, bool is_rstd) {
    for (int64_t _m = 0; _m < m; _m++) {
        double tmp_sum = 0.0f;
        double tmp_square_sum = 0.0f;
        for (int64_t _n = 0; _n < n; _n++) {
            double v = static_cast<double>(x[_m * n + _n]);
            // printf("ljl--cpu--x[%ld]=%f\n", _m * n + _n, (float)x[_m * n + _n]);
            tmp_sum += v;
            tmp_square_sum += v * v;
        }
        double tmp_mean = tmp_sum / n;
        double tmp_var = tmp_square_sum / n - tmp_mean * tmp_mean;
        double tmp_rstd = 1.0f / ::sqrt(eps + tmp_var);
        for (int64_t _n = 0; _n < n; _n++) {
            double v = static_cast<double>(x[_m * n + _n]);
            double tmp_scale = ((scale == nullptr) ? 1.0f : static_cast<double>(scale[_n]));
            double tmp_bias = ((bias == nullptr) ? 0.0f : static_cast<double>(bias[_n]));
            double result = (v - tmp_mean) * tmp_rstd * tmp_scale + tmp_bias;
            y[_m * n + _n] = static_cast<T>(result);
        }
        if (mean != nullptr) {
            mean[_m] = tmp_mean;
        }
        // printf("ljl--mean[%ld]=%f,tmp_sum=%f,n=%ld\n", _m, mean[_m], tmp_sum,n);
        if (var != nullptr) {
            if (is_rstd) {
                var[_m] = tmp_rstd;
            } else {
                var[_m] = tmp_var;
            }
        }
    }
    return api::SUCCESS;
}

// XPU3 implementation
template <typename T, typename TW>
static int xpu3_wrapper(api::Context* ctx, const T* x, T* y, int64_t m, int64_t n, float eps, const TW* scale,
                        const TW* bias, float* mean, float* var, bool is_rstd) {
    int ret_xre = xpu3::layer_norm_fwd_newhire<T, TW>
            <<<ctx->ncluster(), 64, ctx->xpu_stream>>>(eps, m, n, x, y, scale, bias, mean, var, is_rstd);
    KERNEL_ASSERT_SUCCESS(ctx, ret_xre);
    return api::SUCCESS;
}

template <typename T, typename TW>
int layer_norm_newhire(api::Context* ctx, const T* x, T* y, int64_t m, int64_t n, float eps, const TW* scale,
                       const TW* bias, float* mean, float* var, bool is_rstd) {
    WRAPPER_CHECK_CTX(ctx);
    WRAPPER_DUMP_FUNCTION_T2(ctx, "layer_norm_newhire", T, TW);
    WRAPPER_DUMP_PARAM5(ctx, x, y, scale, bias, ctx->_l3_mgr.get_size());
    WRAPPER_DUMP(ctx);
    WRAPPER_CHECK_2PTRS(ctx, T, m*n, x, y);
    WRAPPER_CHECK_2PTRS(ctx, TW, n, scale, bias);
    if (ctx->dev().type() == api::kCPU) {
        return cpu_wrapper<T, TW>(ctx, x, y, m, n, eps, scale, bias, mean, var, is_rstd);
    }
    if (ctx->dev().type() == api::kXPU3) {
        return xpu3_wrapper<T, TW>(ctx, x, y, m, n, eps, scale, bias, mean, var, is_rstd);
    }
    WRAPPER_UNIMPLEMENTED(ctx);
}

template int layer_norm_newhire(api::Context*, const float*, float*, int64_t, int64_t, float, const float*,
                                const float*, float*, float*, bool);
template int layer_norm_newhire(api::Context*, const bfloat16*, bfloat16*, int64_t, int64_t, float, const bfloat16*,
                                const bfloat16*, float*, float*, bool);
} // namespace xdnn_plugin