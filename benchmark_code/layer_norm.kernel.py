#include "xpu/kernel/xtdk_io.h"
#include "xpu/kernel/xtdk.h"
#include "xpu/kernel/xtdk_math.h"
#include "xpu/kernel/cluster.h"
#include "xpu/kernel/cluster_simd.h"
#include "xpu/kernel/cluster_primitive.h"
#include "xpu/kernel/cluster_primitive_template.h"
#include "xpu/kernel/cluster_partition.h"

#define MAX_LM (8 * 1024)  // 8k Bytes
#define MAX_SM (256 * 1024) // 256k Bytes

KERNEL_NAMESPACE_BEGIN

template <typename T, typename TW>
static __device__ void norm(
    _shared_ptr_ const TW* share_weight,  // 使用 TW 而非 T
    _shared_ptr_ const TW* share_bias,
    T* local_input,
    int read_len, int j, float temp_mean, float stddev) {

    float32x16_t lm_weight1;
    float32x16_t lm_weight2;
    float32x16_t lm_bias1;
    float32x16_t lm_bias2;
    float32x16_t lm_input1;
    float32x16_t lm_input2;

    float32x16_t lm_weight3;
    float32x16_t lm_weight4;
    float32x16_t lm_bias3;
    float32x16_t lm_bias4;
    float32x16_t lm_input3;
    float32x16_t lm_input4;

    for (int k = 0; k < read_len; k += 64) {
        vload2_sm(share_weight + j + k, lm_weight1, lm_weight2);
        vload2_sm(share_bias + j + k, lm_bias1, lm_bias2);
        vload2_lm(local_input + k, lm_input1, lm_input2);

        vload2_sm(share_weight + j + k + 32, lm_weight3, lm_weight4);
        vload2_sm(share_bias + j + k + 32, lm_bias3, lm_bias4);
        vload2_lm(local_input + k + 32, lm_input3, lm_input4);

        lm_input1 = svadd_float32x16(temp_mean, lm_input1);
        lm_input1 = svmul_float32x16(stddev, lm_input1);
        lm_input1 = vvmac_float32x16(lm_weight1, lm_input1, lm_bias1);

        lm_input2 = svadd_float32x16(temp_mean, lm_input2);
        lm_input2 = svmul_float32x16(stddev, lm_input2);
        lm_input2 = vvmac_float32x16(lm_weight2, lm_input2, lm_bias2);

        lm_input3 = svadd_float32x16(temp_mean, lm_input3);
        lm_input3 = svmul_float32x16(stddev, lm_input3);
        lm_input3 = vvmac_float32x16(lm_weight3, lm_input3, lm_bias3);

        lm_input4 = svadd_float32x16(temp_mean, lm_input4);
        lm_input4 = svmul_float32x16(stddev, lm_input4);
        lm_input4 = vvmac_float32x16(lm_weight4, lm_input4, lm_bias4);

        vstore2_lm(local_input + k, lm_input1, lm_input2);
        vstore2_lm(local_input + k + 32, lm_input3, lm_input4);
    }
    mfence_lm();
}

template <>
__device__ void norm(
    _shared_ptr_ const bfloat16* share_weight,
    _shared_ptr_ const bfloat16* share_bias,
    bfloat16* local_input,
    int read_len, int j, float temp_mean, float stddev) {
    float32x16_t lm_weight1;
    float32x16_t lm_weight2;
    float32x16_t lm_bias1;
    float32x16_t lm_bias2;
    float32x16_t lm_input1;
    float32x16_t lm_input2;

    float32x16_t lm_weight3;
    float32x16_t lm_weight4;
    float32x16_t lm_bias3;
    float32x16_t lm_bias4;
    float32x16_t lm_input3;
    float32x16_t lm_input4;

    for (int k = 0; k < read_len; k += 64) {
        vload2_sm_unordered(share_weight + j + k, lm_weight1, lm_weight2);
        vload2_sm_unordered(share_bias + j + k, lm_bias1, lm_bias2);
        vload2_lm_unordered(local_input + k, lm_input1, lm_input2);

        vload2_sm_unordered(share_weight + j + k + 32, lm_weight3, lm_weight4);
        vload2_sm_unordered(share_bias + j + k + 32, lm_bias3, lm_bias4);
        vload2_lm_unordered(local_input + k + 32, lm_input3, lm_input4);

        lm_input1 = svadd_float32x16(temp_mean, lm_input1);
        lm_input1 = svmul_float32x16(stddev, lm_input1);
        lm_input1 = vvmac_float32x16(lm_weight1, lm_input1, lm_bias1);

        lm_input2 = svadd_float32x16(temp_mean, lm_input2);
        lm_input2 = svmul_float32x16(stddev, lm_input2);
        lm_input2 = vvmac_float32x16(lm_weight2, lm_input2, lm_bias2);

        lm_input3 = svadd_float32x16(temp_mean, lm_input3);
        lm_input3 = svmul_float32x16(stddev, lm_input3);
        lm_input3 = vvmac_float32x16(lm_weight3, lm_input3, lm_bias3);

        lm_input4 = svadd_float32x16(temp_mean, lm_input4);
        lm_input4 = svmul_float32x16(stddev, lm_input4);
        lm_input4 = vvmac_float32x16(lm_weight4, lm_input4, lm_bias4);

        vstore2_lm_unordered(local_input + k, lm_input1, lm_input2);
        vstore2_lm_unordered(local_input + k + 32, lm_input3, lm_input4);
    }
    mfence_lm();
}

static inline __device__ float sum16(float* ptr) {
    // ptr在local_memory，采用手动两两相加的方式，减少加法次数，提升性能
    float s0 = ptr[0] + ptr[8];
    float s1 = ptr[1] + ptr[9];
    float s2 = ptr[2] + ptr[10];
    float s3 = ptr[3] + ptr[11];
    float s4 = ptr[4] + ptr[12];
    float s5 = ptr[5] + ptr[13];
    float s6 = ptr[6] + ptr[14];
    float s7 = ptr[7] + ptr[15];
    s0 = s0 + s1;
    s2 = s2 + s3;
    s4 = s4 + s5;
    s6 = s6 + s7;
    s0 = s0 + s2;
    s4 = s4 + s6;
    return s0 + s4;
}

static inline __device__ float sum16(float32x16_t ptr) {
    // // ptr在local_memory，采用手动两两相加的方式，减少加法次数，提升性能
    float s0 = ptr[0] + ptr[8];
    float s1 = ptr[1] + ptr[9];
    float s2 = ptr[2] + ptr[10];
    float s3 = ptr[3] + ptr[11];
    float s4 = ptr[4] + ptr[12];
    float s5 = ptr[5] + ptr[13];
    float s6 = ptr[6] + ptr[14];
    float s7 = ptr[7] + ptr[15];
    s0 = s0 + s1;
    s2 = s2 + s3;
    s4 = s4 + s5;
    s6 = s6 + s7;
    s0 = s0 + s2;
    s4 = s4 + s6;
    return s0 + s4;
}

// 声明模板函数
template <typename T, typename TW>
__global__ void layer_norm_fwd_newhire(float eps, int64_t N, int64_t normalized_shape,
    const T* input, T* output,  const TW* weight, const TW* bias,
    float* mean, float* var, bool is_rstd);

// 模板特化实现
template <typename T, typename TW>
__global__ void layer_norm_fwd_newhire (float eps, int64_t N, int64_t normalized_shape,
    const T* input, T* output, const TW* weight, const TW* bias,
            float* mean, float* var, bool is_rstd) {

    int cid = core_id(); //thread_id
    int ncores = core_num(); //num_threads

    int thread_id = ncores * cluster_id() + cid;
    int nthreads = ncores * cluster_num();

    int buf_len = MAX_LM / sizeof(T);
    const int buf_size = buf_len / 2;

    __local__ __simd__ T local_input[buf_size];

    const int set_weight_bias_len = 16 * 1024; //16 k
    __shared__ __simd__ TW share_weight[set_weight_bias_len];
    __shared__ __simd__ TW share_bias[set_weight_bias_len];
    int actual_weight_bias_len = min(normalized_shape, set_weight_bias_len);
    //if normalized_shape > wet_weight_bias_len, will errror
    // if (normalized_shape > set_weight_bias_len) printf("ERROR, normalized_shape > wet_weight_bias_len\n");
    if (cid == 0 && weight != nullptr && bias != nullptr) {
        GM2SM(weight, share_weight, actual_weight_bias_len * sizeof(TW));
        GM2SM(bias, share_bias, actual_weight_bias_len * sizeof(TW)); 
    }
    sync_all();

    int read_len = min(buf_size, normalized_shape);
    if (read_len > 64) {
        read_len = read_len & ~63;//向下64对齐
    } else {
        read_len = 64;
    }
    int last_read_len = normalized_shape % read_len;

    int len_per_loop = roundup_div(N, nthreads);
    for (int i= thread_id * len_per_loop; i < (thread_id + 1) * len_per_loop; i += 1) {
        if (i >= N) continue;
        int input_offset = i * normalized_shape;

        float sum = 0.0f;
        float square_sum = 0.0f;
        float32x16_t v_sum = {0.0f};
        float32x16_t v_square_sum = {0.0f};
        for (int j = 0; j < normalized_shape - last_read_len; j += read_len) {
            GM2LM(input + input_offset + j, local_input, read_len * sizeof(T));
            for (int k = 0; k < read_len; k += 64) {
                float32x16_t lm_input1;
                float32x16_t lm_input2;
                float32x16_t lm_input3;
                float32x16_t lm_input4;

                vload2_lm(local_input + k, lm_input1, lm_input2);
                vload2_lm(local_input + k + 32, lm_input3, lm_input4);

                v_sum = vvadd_float32x16(v_sum, lm_input1);
                v_sum = vvadd_float32x16(v_sum, lm_input2);
                v_sum = vvadd_float32x16(v_sum, lm_input3);
                v_sum = vvadd_float32x16(v_sum, lm_input4);

                v_square_sum = vvmac_float32x16(lm_input1, lm_input1, v_square_sum);
                v_square_sum = vvmac_float32x16(lm_input2, lm_input2, v_square_sum);
                v_square_sum = vvmac_float32x16(lm_input3, lm_input3, v_square_sum);
                v_square_sum = vvmac_float32x16(lm_input4, lm_input4, v_square_sum);
            }
        }
        sum = sum + sum16(v_sum);
        square_sum = square_sum + sum16(v_square_sum);
        //余数处理
        if (last_read_len > 0 ) {
            int j = normalized_shape - last_read_len;
            GM2LM(input + input_offset + j, local_input, last_read_len * sizeof(T));
            for (int k = 0; k < last_read_len; k++) {
                float temp_v = static_cast<float>(local_input[k]);
                sum = sum + temp_v;
                square_sum = square_sum + temp_v * temp_v;
            }
        }
        // mfence();

        float temp_mean = sum / normalized_shape;
        float variance = square_sum / normalized_shape - temp_mean * temp_mean;
        float stddev = 1.0f / sqrt(variance + eps); // 防止除以0

        mean[i] = temp_mean;
        mfence();
        if (is_rstd) {
            var[i] = stddev;
        } else {
            var[i] = variance;
        }

        for (int j = 0; j < normalized_shape - last_read_len; j += read_len) {
            GM2LM(input + input_offset + j, local_input, read_len * sizeof(T));
            norm<T, TW>(
                share_weight,
                share_bias,
                local_input,
                read_len, j, -temp_mean, stddev
            );
            LM2GM(local_input, output + input_offset + j, read_len * sizeof(T));
        }
        // mfence(); 
        //余数处理
        if (last_read_len > 0 ) {
            int j = normalized_shape - last_read_len;
            GM2LM(input + input_offset + j, local_input, last_read_len * sizeof(T));
            for (int k = 0; k < last_read_len; k++) {
                float input = static_cast<float>(local_input[k]);
                TW temp_weight = share_weight[j+k];
                TW temp_bias = share_bias[j+k];
                float weight = static_cast<float>(temp_weight);
                float bias = static_cast<float>(temp_bias);
                local_input[k] =static_cast<T>(weight * (input - temp_mean) * stddev + bias);
            }
            LM2GM(local_input, output + input_offset + j, last_read_len * sizeof(T));
            mfence();
        }
    }
}

// 显式实例化模板
#define _XPU_DEF__LAYERNORM_(DTYPE, DTYPE_W) \
    template __global__ void layer_norm_fwd_newhire<DTYPE, DTYPE_W>( \
        float eps, int64_t N, int64_t normalized_shape,\
        const DTYPE* input, DTYPE* output, const DTYPE_W* weight, const DTYPE_W* bias,\
        float* mean, float* var, bool is_rstd)

_XPU_DEF__LAYERNORM_(float, float);
_XPU_DEF__LAYERNORM_(bfloat16, bfloat16);

KERNEL_NAMESPACE_END