#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <float.h>
#include <cmath>
#include <chrono>
#include <cstring>
#include "utils.cuh"

const int BATCH_SIZE = 64;
const int HIDDEN_SIZE = 1024;
constexpr size_t BLOCK_SIZE = 1024;
constexpr size_t MAX_WARP_PER_BLOCK =32;
static_assert(BLOCK_SIZE > 0 && BLOCK_SIZE <= 1024 && BLOCK_SIZE % 32 == 0,
              "Full-mask reduction requires 1..1024 threads and complete 32-thread warps.");
static_assert(MAX_WARP_PER_BLOCK >= BLOCK_SIZE / 32, "Shared storage must cover all warps.");
const int REPEAT_TIMES = 10;   
constexpr float EPSILON = 1e-5f;

void layernorm(float* input, float* output, float* mean, float* variance, float* gamma, float* beta, const int batch_size, const int hidden_size) {  
    // 计算每行平均值
    for (int i = 0; i < batch_size; i++) {
        // CPU 对照组用 double 局部累加，避免大偏移输入下 float 顺序求和失真。
        double sum = 0.0;
        for (int j = 0; j < hidden_size; j++) {
            sum += input[i * hidden_size + j];
        }
        mean[i] = float(sum / hidden_size);
    }
    // 计算每行方差
    for (int i = 0; i < batch_size; i++) {
        double squared_diff_sum = 0.0;
        for (int j = 0; j < hidden_size; j++) {
            const double diff = double(input[i * hidden_size + j]) - mean[i];
            squared_diff_sum += diff * diff;
        }
        variance[i] = float(squared_diff_sum / hidden_size);
    }

    // 计算每行输出
    for (int i = 0; i < batch_size; i++) {
        for (int j = 0; j < hidden_size; j++) {
            output[i * hidden_size + j] = gamma[j] * (input[i * hidden_size + j] - mean[i]) / sqrt(variance[i] + EPSILON) + beta[j];
        }
    }
}


__global__ void average_kernel(float* input_device, float* output_device, float* mean_device, float* variance_device, float* gamma_device, float* beta_device, const int batch_size, const int hidden_size) {
    __shared__ float shared_mean[MAX_WARP_PER_BLOCK];

    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int row = bid;
    const int warpId = tid / warpSize;
    const int laneId = tid % warpSize;

    float val = 0.0f;
    for (int col = tid; col < hidden_size; col += blockDim.x) {
        val += input_device[row * hidden_size + col];
    }
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    if (laneId == 0) {
        shared_mean[warpId] = val;
    }
    __syncthreads();

    if (warpId == 0) {
        val = (laneId < (blockDim.x / warpSize)) ? shared_mean[laneId] : 0.0f;
        for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }   
        // 一行只有一个 block 写入，直接覆盖本轮均值，不依赖旧缓冲区。
        if (laneId == 0) mean_device[row] = val / hidden_size;
    }
}

__global__ void variant_kernel(float* input_device, float* output_device, float* mean_device, float* variance_device, float* gamma_device, float* beta_device, const int batch_size, const int hidden_size) {
    __shared__ float shared_variance[MAX_WARP_PER_BLOCK];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int row = bid;
    const int warpId = tid / warpSize;
    const int laneId = tid % warpSize;

    float val = 0.0f;
    for (int col = tid; col < hidden_size; col += blockDim.x) {
        const float diff = input_device[row * hidden_size + col] - mean_device[row];
        val += diff * diff;
    }
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    if (laneId == 0) {
        shared_variance[warpId] = val;
    }
    __syncthreads();

    if (warpId == 0) {
        val = laneId < (blockDim.x / warpSize) ? shared_variance[laneId] : 0.0f;
        for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (laneId == 0) variance_device[row] = val / hidden_size;
    }
}

__global__ void output_kernel(float* input_device, float* output_device, float* mean_device, float* variance_device, float* gamma_device, float* beta_device, const int batch_size, const int hidden_size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int row = bid;
    const float inv_std = rsqrtf(variance_device[row] + EPSILON);
    for (int col = tid; col < hidden_size; col += blockDim.x) {
        const int idx = row * hidden_size + col;
        output_device[idx] = gamma_device[col] * (input_device[idx] - mean_device[row]) * inv_std + beta_device[col];
    }
}

void call_layernorm_v1(float* input_device, float* output_device, float* mean_device, float* variance_device, float* gamma_device, float* beta_device, const int batch_size, const int hidden_size) {
    // 固定完整 warp；每个线程步进处理多个列，不要求 hidden_size 是 32 的倍数。
    // 三次 launch 都在默认 stream，后一个 kernel 会等待前一个 kernel 完成。
    average_kernel<<<batch_size, BLOCK_SIZE>>>(input_device, output_device, mean_device, variance_device, gamma_device, beta_device, batch_size, hidden_size);
    cudaCheck(cudaGetLastError());
    
    // 再求方差
    variant_kernel<<<batch_size, BLOCK_SIZE>>>(input_device, output_device, mean_device, variance_device, gamma_device, beta_device, batch_size, hidden_size);
    cudaCheck(cudaGetLastError());

    // 再计算最后输出
    output_kernel<<<batch_size, BLOCK_SIZE>>>(input_device, output_device, mean_device, variance_device, gamma_device, beta_device, batch_size, hidden_size);
    cudaCheck(cudaGetLastError());
}

// Return the block sum in thread 0. All threads must call this helper.
// Each warp contributes one shared-memory value, as in the original kernels.
__device__ float layernorm_block_sum(float value, float* warp_sums) {
    const int lane = threadIdx.x % warpSize;
    const int warp = threadIdx.x / warpSize;
    for (int offset = warpSize / 2; offset > 0; offset >>= 1)
        value += __shfl_down_sync(0xffffffff, value, offset);
    if (lane == 0) warp_sums[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < blockDim.x / warpSize ? warp_sums[lane] : 0.0f;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1)
            value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

// v2 changes the launch boundary, not the statistics algorithm or thread count.
// One block completes one row: mean -> centered variance -> affine output.
__global__ void layernorm_fused_kernel(float* input_device, float* output_device,
    float* mean_device, float* variance_device, float* gamma_device,
    float* beta_device, const int batch_size, const int hidden_size) {
    __shared__ float warp_sums[MAX_WARP_PER_BLOCK];
    __shared__ float row_mean;
    __shared__ float row_inv_std;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= batch_size) return;  // Uniform for every thread in a block.
    const size_t row_offset = size_t(row) * hidden_size;

    float sum = 0.0f;
    for (int col = tid; col < hidden_size; col += blockDim.x)
        sum += input_device[row_offset + col];
    const float total = layernorm_block_sum(sum, warp_sums);
    if (tid == 0) {
        row_mean = total / hidden_size;
        mean_device[row] = row_mean;
    }
    // Publish the mean and finish reading the reduction scratch before reuse.
    __syncthreads();

    float squared_diff_sum = 0.0f;
    for (int col = tid; col < hidden_size; col += blockDim.x) {
        const float diff = input_device[row_offset + col] - row_mean;
        squared_diff_sum += diff * diff;
    }
    const float squared_diff_total = layernorm_block_sum(squared_diff_sum, warp_sums);
    if (tid == 0) {
        const float variance = squared_diff_total / hidden_size;
        variance_device[row] = variance;
        row_inv_std = rsqrtf(variance + EPSILON);
    }
    // Every output thread needs the completed row statistics.
    __syncthreads();

    for (int col = tid; col < hidden_size; col += blockDim.x) {
        const size_t index = row_offset + col;
        output_device[index] = gamma_device[col] *
            (input_device[index] - row_mean) * row_inv_std + beta_device[col];
    }
}

void call_layernorm_v2(float* input_device, float* output_device, float* mean_device,
    float* variance_device, float* gamma_device, float* beta_device,
    const int batch_size, const int hidden_size) {
    layernorm_fused_kernel<<<batch_size, BLOCK_SIZE>>>(input_device, output_device,
        mean_device, variance_device, gamma_device, beta_device, batch_size, hidden_size);
    cudaCheck(cudaGetLastError());
}


// Fixed-width fast path. Each thread keeps its columns across the two
// reductions; the centered variance and all three outputs match v2.
// Only Threads/32 lanes hold partial sums. The final warp need only
// reduce those lanes. Keep all block publication barriers.
template<int Threads>
__device__ float fixed_block_sum(float value,float* scratch){
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    for(int d=16;d;d/=2) value+=__shfl_down_sync(0xffffffff,value,d);
    if(lane==0) scratch[warp]=value;
    __syncthreads();
    if(warp==0){
        value=lane<Threads/32?scratch[lane]:0;
        for(int d=Threads/64;d;d/=2) value+=__shfl_down_sync(0xffffffff,value,d);
    }
    return value;
}
template<int Threads, int Width, bool Vector=false, bool PackedAffine=false, bool Unroll=false, bool Short=false, bool Early=false>
__global__ void cached_layernorm(float* x,float* y,float* mean,float* var,
                                 float* gamma,float* beta) {
    __shared__ float scratch[Threads/32], mu, inv;
    const int tid=threadIdx.x;
    const size_t base=size_t(blockIdx.x)*Width;
    constexpr int Count=Width/Threads;
    float values[Count], sum=0;
    if(Vector){
        const float4 packed=reinterpret_cast<const float4*>(x+base)[tid];
        values[0]=packed.x;values[1]=packed.y;values[2]=packed.z;values[3]=packed.w;
        for(int i=0;i<Count;i++) sum+=values[i];
    } else {
        for(int i=0;i<Count;i++){
            values[i]=x[base+tid+i*Threads];sum+=values[i];
        }
    }
    // LN08: test moving only the scalar affine loads before both reductions.
    static_assert(!Early || (!Vector && !PackedAffine), "scalar affine path only");
    float scale[Count], shift[Count];
    if(Early){
        for(int i=0;i<Count;i++){
            scale[i]=gamma[tid+i*Threads];
            shift[i]=beta[tid+i*Threads];
        }
    }
    float total=Short ? fixed_block_sum<Threads>(sum,scratch) : layernorm_block_sum(sum,scratch);
    if(tid==0){mu=total/Width;mean[blockIdx.x]=mu;}
    __syncthreads();
    float sq=0;
    if(Unroll){
        #pragma unroll
        for(int i=0;i<Count;i++){float d=values[i]-mu;sq+=d*d;}
    } else
    for(int i=0;i<Count;i++){float d=values[i]-mu;sq+=d*d;}
    total=Short ? fixed_block_sum<Threads>(sq,scratch) : layernorm_block_sum(sq,scratch);
    if(tid==0){float variance=total/Width;var[blockIdx.x]=variance;inv=rsqrtf(variance+EPSILON);}
    __syncthreads();
    if(PackedAffine){
        float4 gg=reinterpret_cast<const float4*>(gamma)[tid];
        float4 bb=reinterpret_cast<const float4*>(beta)[tid];
        float4 out=make_float4(gg.x*(values[0]-mu)*inv+bb.x,gg.y*(values[1]-mu)*inv+bb.y,
                               gg.z*(values[2]-mu)*inv+bb.z,gg.w*(values[3]-mu)*inv+bb.w);
        reinterpret_cast<float4*>(y+base)[tid]=out;
    } else
    for(int i=0;i<Count;i++){
        const int col=Vector ? 4*tid+i : tid+i*Threads;
        y[base+col]=(Early ? scale[i] : gamma[col])*(values[i]-mu)*inv+(Early ? shift[i] : beta[col]);
    }
}

static int method_threads(int rows) {return rows==4096 ? 256 : 512;}
void call_layernorm_block(float* x,float* y,float* m,float* v,float* g,float* b,int rows,int w){
    layernorm_fused_kernel<<<rows,method_threads(rows)>>>(x,y,m,v,g,b,rows,w);
    cudaCheck(cudaGetLastError());
}
void call_layernorm_tuned(float* x,float* y,float* m,float* v,float* g,float* b,int rows,int w){
    if(w==1024 && rows==4096) cached_layernorm<256,1024><<<rows,256>>>(x,y,m,v,g,b);
    else if(w==1024) cached_layernorm<512,1024><<<rows,512>>>(x,y,m,v,g,b);
    else if(w==2048) cached_layernorm<512,2048><<<rows,512>>>(x,y,m,v,g,b);
    else {call_layernorm_v2(x,y,m,v,g,b,rows,w);return;}
    cudaCheck(cudaGetLastError());
}

void call_layernorm_unroll(float* x,float* y,float* m,float* v,float* g,float* b,int rows,int w){
    if(w==1024 && rows==4096) cached_layernorm<256,1024,false,false,true><<<rows,256>>>(x,y,m,v,g,b);
    else if(w==1024) cached_layernorm<512,1024,false,false,true><<<rows,512>>>(x,y,m,v,g,b);
    else if(w==2048) cached_layernorm<512,2048,false,false,true><<<rows,512>>>(x,y,m,v,g,b);
    else {call_layernorm_v2(x,y,m,v,g,b,rows,w);return;}
    cudaCheck(cudaGetLastError());
}

void call_layernorm_short(float* x,float* y,float* m,float* v,float* g,float* b,int rows,int w){
    if(w==1024 && rows==4096) cached_layernorm<256,1024,false,false,false,true><<<rows,256>>>(x,y,m,v,g,b);
    else if(w==1024) cached_layernorm<512,1024,false,false,false,true><<<rows,512>>>(x,y,m,v,g,b);
    else if(w==2048) cached_layernorm<512,2048,false,false,false,true><<<rows,512>>>(x,y,m,v,g,b);
    else {call_layernorm_v2(x,y,m,v,g,b,rows,w);return;}
    cudaCheck(cudaGetLastError());
}

void call_layernorm_vector(float* x,float* y,float* m,float* v,float* g,float* b,int rows,int w){
    // A float4 covers four contiguous inputs. The row pitch is a multiple of 16.
    if((reinterpret_cast<size_t>(x)%16)==0 && w==1024 && rows==4096)
        cached_layernorm<256,1024,true><<<rows,256>>>(x,y,m,v,g,b);
    else if((reinterpret_cast<size_t>(x)%16)==0 && w==2048)
        cached_layernorm<512,2048,true><<<rows,512>>>(x,y,m,v,g,b);
    else {call_layernorm_tuned(x,y,m,v,g,b,rows,w);return;}
    cudaCheck(cudaGetLastError());
}

void call_layernorm_packed(float* x,float* y,float* m,float* v,float* g,float* b,int rows,int w){
    // A float4 covers four contiguous inputs. The row pitch is a multiple of 16.
    if(((reinterpret_cast<size_t>(x)|reinterpret_cast<size_t>(y)|reinterpret_cast<size_t>(g)|reinterpret_cast<size_t>(b))%16)==0 && w==1024 && rows==4096)
        cached_layernorm<256,1024,true,true><<<rows,256>>>(x,y,m,v,g,b);
    else if(((reinterpret_cast<size_t>(x)|reinterpret_cast<size_t>(y)|reinterpret_cast<size_t>(g)|reinterpret_cast<size_t>(b))%16)==0 && w==2048)
        cached_layernorm<512,2048,true,true><<<rows,512>>>(x,y,m,v,g,b);
    else {call_layernorm_tuned(x,y,m,v,g,b,rows,w);return;}
    cudaCheck(cudaGetLastError());
}

// Route only the validated shapes. All other shapes keep the generic fused path.
void call_layernorm_best(float* x,float* y,float* m,float* v,float* g,float* b,int rows,int w){
    if((rows==64 && (w==1024 || w==2048)) || (rows==4096 && w==1024))
        call_layernorm_short(x,y,m,v,g,b,rows,w);
    else call_layernorm_v2(x,y,m,v,g,b,rows,w);
}

int main(int argc, char** argv) {
    bool random_input = false;
    bool baseline = false;
    for (int arg = 1; arg < argc; ++arg) {
        if (std::strcmp(argv[arg], "--random") == 0) random_input = true;
        else if (std::strcmp(argv[arg], "--baseline") == 0) baseline = true;
        else {
            fprintf(stderr, "Usage: layernorm.exe [--random] [--baseline]\n");
            return 1;
        }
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
        // 默认连续整数输入；每行都是同一序列的平移。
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
    printf("[layernorm_cpu]: shape=[%d,%d], average_time = %.6f ms\n", BATCH_SIZE, HIDDEN_SIZE, total_time_h / REPEAT_TIMES);
    // printf("Mean [1,%d]\n", BATCH_SIZE);
    // print_matrix(mean_cpu, 1, BATCH_SIZE);
    // printf("Variance [1,%d]\n", BATCH_SIZE);
    // print_matrix(variance_cpu, 1, BATCH_SIZE);
    // printf("Output [%d,%d]\n", BATCH_SIZE, HIDDEN_SIZE);
    // print_matrix(output_cpu, BATCH_SIZE, HIDDEN_SIZE);

    bool passed = true;
#ifndef LAYERNORM_CPU_ONLY
    // 初始化GPU变量；CPU-only 编译不执行这一部分。
    float* input_device = nullptr;
    float* mean_device = nullptr;
    float* variance_device = nullptr;
    float* output_device = nullptr;
    float* gamma_device = nullptr;
    float* beta_device = nullptr;

    cudaCheck(cudaMalloc(&input_device, sizeof(float) * BATCH_SIZE * HIDDEN_SIZE));
    cudaCheck(cudaMalloc(&mean_device, sizeof(float) * BATCH_SIZE));
    cudaCheck(cudaMalloc(&variance_device, sizeof(float) * BATCH_SIZE));    
    cudaCheck(cudaMalloc(&output_device, sizeof(float) * BATCH_SIZE * HIDDEN_SIZE));
    cudaCheck(cudaMalloc(&gamma_device, sizeof(float) * HIDDEN_SIZE));
    cudaCheck(cudaMalloc(&beta_device, sizeof(float) * HIDDEN_SIZE));

    // 初始化的cpu输入搬运到device上
    cudaCheck(cudaMemcpy(input_device, input_cpu, BATCH_SIZE * HIDDEN_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(gamma_device, gamma_cpu, HIDDEN_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(beta_device, beta_cpu, HIDDEN_SIZE * sizeof(float), cudaMemcpyHostToDevice));

    const auto gpu_call = baseline ? call_layernorm_v1 : call_layernorm_best;
    const char* implementation = baseline ? "v1_three_kernel" : "shape_dispatch";
    printf("[launch]: implementation=%s, grid=%d, block=%zu\n", implementation, BATCH_SIZE, baseline ? BLOCK_SIZE : size_t(method_threads(BATCH_SIZE)));
    float total_time_1 = TIME_RECORD(REPEAT_TIMES, ([&]{gpu_call(input_device, output_device, mean_device, variance_device, gamma_device, beta_device, BATCH_SIZE, HIDDEN_SIZE);}));
    printf("[layernorm_%s]: average_time = %f ms\n", implementation, total_time_1 / REPEAT_TIMES);
    float* output = (float*)malloc(sizeof(float) * BATCH_SIZE * HIDDEN_SIZE);
    if (!output) { fprintf(stderr, "GPU readback allocation failed\n"); exit(EXIT_FAILURE); }
    cudaCheck(cudaMemcpy(output, output_device, BATCH_SIZE * HIDDEN_SIZE * sizeof(float), cudaMemcpyDeviceToHost));
    cudaCheck(cudaDeviceSynchronize());
    passed = verify_matrix(output, output_cpu, BATCH_SIZE * HIDDEN_SIZE);
    printf("[CPU vs GPU]: %s\n", passed ? "PASS" : "FAIL");
    if (passed && total_time_1 > 0.0f)
        printf("[demo speedup, resident data]: %.2fx (CPU/GPU; excludes H2D/D2H)\n",
               total_time_h / total_time_1);
    free(output);
    cudaCheck(cudaFree(input_device)); cudaCheck(cudaFree(mean_device));
    cudaCheck(cudaFree(variance_device)); cudaCheck(cudaFree(output_device));
    cudaCheck(cudaFree(gamma_device)); cudaCheck(cudaFree(beta_device));
#endif

    // 释放内存
    bool finite = true;
    for (int i = 0; i < BATCH_SIZE * HIDDEN_SIZE; ++i) finite &= std::isfinite(output_cpu[i]);
    free(input_cpu); free(mean_cpu); free(variance_cpu);
    free(output_cpu); free(gamma_cpu); free(beta_cpu);
    return finite && passed ? 0 : 1;
}
