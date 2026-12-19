// Batch launches into identical CUDA Graphs to reduce WDDM submission jitter.
// Timings describe replay throughput on resident buffers, not one host call.
#define main layernorm_demo_main
#include "layernorm.cu"
#undef main
#include <vector>
#include <cuda_profiler_api.h>
using Launch = decltype(&call_layernorm_v2);
static void early_probe(float* x,float* y,float* m,float* v,float* g,float* b,int r,int n){
    if(r==64 && n==1024) cached_layernorm<512,1024,false,false,false,true,true><<<r,512>>>(x,y,m,v,g,b);
    else if(r==64 && n==2048) cached_layernorm<512,2048,false,false,false,true,true><<<r,512>>>(x,y,m,v,g,b);
    else if(r==4096 && n==1024) cached_layernorm<256,1024,false,false,false,true,true><<<r,256>>>(x,y,m,v,g,b);
    else std::abort();
    cudaCheck(cudaGetLastError());
}
__global__ void copy4_kernel(const float4* x,float4* y,size_t count){
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<count)y[i]=x[i];
}
void copy_probe(float* x,float* y,float*,float*,float*,float*,int rows,int w){
    size_t n=size_t(rows)*w/4;
    copy4_kernel<<<(n+255)/256,256>>>((const float4*)x,(float4*)y,n);
    cudaCheck(cudaGetLastError());
}
int main(int argc, char** argv) {
    const int rows = argc > 1 ? atoi(argv[1]) : 64;
    const int width = argc > 2 ? atoi(argv[2]) : 1024;
    if (rows <= 0 || width <= 0) return 1;
    const size_t n = size_t(rows)*width;
    float *x,*y,*m,*v,*g,*b;
    cudaCheck(cudaMalloc(&x,n*4)); cudaCheck(cudaMalloc(&y,n*4));
    cudaCheck(cudaMalloc(&m,rows*4)); cudaCheck(cudaMalloc(&v,rows*4));
    cudaCheck(cudaMalloc(&g,width*4)); cudaCheck(cudaMalloc(&b,width*4));
    std::vector<float> host(n);
    for(size_t i=0;i<n;i++) host[i]=float(int(i%251)-125)*0.125f;
    cudaCheck(cudaMemcpy(x,host.data(),n*4,cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(g,host.data(),width*4,cudaMemcpyHostToDevice));
    cudaCheck(cudaMemset(b,0,width*4));
    Launch launch[]={call_layernorm_v2,call_layernorm_best};
    if(argc==5 && std::strcmp(argv[3],"single")==0){
        // A single complete LN graph for aggregate NCU counters, no loop inside.
        Launch fn=nullptr;
        if(!strcmp(argv[4],"v1")) fn=call_layernorm_v1;
        if(!strcmp(argv[4],"v2")) fn=call_layernorm_v2;
        if(!strcmp(argv[4],"final")) fn=call_layernorm_best;
        if(!strcmp(argv[4],"early")) fn=early_probe;
        if(!fn) return 1;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        cudaCheck(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeGlobal));
        fn(x,y,m,v,g,b,rows,width);
        cudaCheck(cudaStreamEndCapture(cudaStreamPerThread,&graph));
        size_t nodes=0;
        cudaCheck(cudaGraphGetNodes(graph,nullptr,&nodes));
        if(nodes!=(fn==call_layernorm_v1?3:1)) return 2;
        cudaCheck(cudaGraphInstantiate(&exec,graph,0));
        for(int i=0;i<30;i++) cudaCheck(cudaGraphLaunch(exec,cudaStreamPerThread));
        cudaCheck(cudaDeviceSynchronize());
        cudaCheck(cudaProfilerStart());
        cudaCheck(cudaGraphLaunch(exec,cudaStreamPerThread));
        cudaCheck(cudaDeviceSynchronize());
        cudaCheck(cudaProfilerStop());
        cudaCheck(cudaGraphExecDestroy(exec));cudaCheck(cudaGraphDestroy(graph));
        printf("nodes=%zu\n",nodes);
        for(float* f:{x,y,m,v,g,b}) cudaCheck(cudaFree(f));
        return 0;
    } else if(argc>3 && std::strcmp(argv[3],"early")==0){
        launch[0]=call_layernorm_best;launch[1]=early_probe;
    } else if(argc>3 && std::strcmp(argv[3],"same")==0){
        launch[0]=call_layernorm_best;
    } else if(argc>3 && std::strcmp(argv[3],"copy")==0){
        if(width%4) return 1;
        launch[0]=copy_probe;
    } else if(argc>3){launch[atoi(argv[3])!=0](x,y,m,v,g,b,rows,width);cudaCheck(cudaDeviceSynchronize());return 0;}
    cudaGraphExec_t graphs[2];
    cudaStream_t stream; cudaCheck(cudaStreamCreate(&stream));
    for(int k=0;k<2;k++){
        cudaGraph_t graph;
        cudaCheck(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeGlobal));
        for(int j=0;j<64;j++) launch[k](x,y,m,v,g,b,rows,width);
        cudaCheck(cudaStreamEndCapture(cudaStreamPerThread,&graph));
        cudaCheck(cudaGraphInstantiate(&graphs[k],graph,0));
        cudaCheck(cudaGraphDestroy(graph));
        cudaCheck(cudaGraphLaunch(graphs[k],stream));
    }
    cudaCheck(cudaStreamSynchronize(stream));
    cudaEvent_t start,end; cudaCheck(cudaEventCreate(&start)); cudaCheck(cudaEventCreate(&end));
    puts("rows,width,round,path,us");
    for(int r=0;r<11;r++) for(int j=0;j<2;j++){
        int k=(r+j)%2;
        cudaCheck(cudaEventRecord(start,stream));
        for(int batch=0;batch<8;batch++) cudaCheck(cudaGraphLaunch(graphs[k],stream));
        cudaCheck(cudaEventRecord(end,stream)); cudaCheck(cudaEventSynchronize(end));
        float ms;cudaCheck(cudaEventElapsedTime(&ms,start,end));
        printf("%d,%d,%d,%d,%.6f\n",rows,width,r,k,1000.0*ms/512);
    }
    for(auto graph:graphs) cudaCheck(cudaGraphExecDestroy(graph));
    cudaCheck(cudaStreamDestroy(stream));cudaCheck(cudaEventDestroy(start));cudaCheck(cudaEventDestroy(end));
    cudaCheck(cudaFree(x));cudaCheck(cudaFree(y));cudaCheck(cudaFree(g));cudaCheck(cudaFree(b));
    cudaCheck(cudaFree(m));cudaCheck(cudaFree(v));
}
