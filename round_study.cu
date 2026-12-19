#define main layernorm_demo_main
#include "layernorm.cu"
#undef main
#include <cuda_profiler_api.h>
#include <vector>
#include <string>
#include <random>

using Fn = decltype(&call_layernorm_v1);
template<int T, bool Early=false>
void fixed(float* x,float* y,float* m,float* v,float* g,float* b,int rows,int n) {
    if(n==1024) cached_layernorm<T,1024,false,false,false,true,Early><<<rows,T>>>(x,y,m,v,g,b);
    else if(n==2048) cached_layernorm<T,2048,false,false,false,true,Early><<<rows,T>>>(x,y,m,v,g,b);
    else std::abort();
    cudaCheck(cudaGetLastError());
}
void early(float* x,float* y,float* m,float* v,float* g,float* b,int r,int n) {
    (r==4096 ? fixed<256,true> : fixed<512,true>)(x,y,m,v,g,b,r,n);
}
__global__ void evict(unsigned* p,int count){
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=gridDim.x*blockDim.x)
        p[i]=p[i]*1664525u+1013904223u;
}
__global__ void copy4(float4* x,float4* y,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) y[i]=x[i];
}
void copy_ref(float* x,float* y,float*,float*,float*,float*,int r,int n){
    copy4<<<(r*n/4+255)/256,256>>>((float4*)x,(float4*)y,r*n/4);
    cudaCheck(cudaGetLastError());
}
struct Path { const char* name; Fn launch; };
const Path paths[]={{"v1",call_layernorm_v1},{"v2",call_layernorm_v2},{"final",call_layernorm_best},
    {"early",early},{"copy",copy_ref},{"t128",fixed<128>},{"t256",fixed<256>},
    {"t512",fixed<512>},{"t1024",fixed<1024>}};

template<class T> T* alloc(size_t n){
    T* p; cudaCheck(cudaMalloc(&p,n*sizeof(T))); return p;
}
template<class T> void send(T* dst,const std::vector<T>& h){
    cudaCheck(cudaMemcpy(dst,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));
}
struct Case {
    int r,n,size,words;
    float *x,*y,*m,*v,*g,*b;
    unsigned* pad;
    cudaEvent_t start,stop;
    std::vector<float> a,scale,bias;
    std::vector<double> ref,mean,var;
    Case(int rows,int width,int l2,int factor):r(rows),n(width),size(r*n),words(l2/4*factor),
        x(alloc<float>(size)),y(alloc<float>(size)),m(alloc<float>(r)),v(alloc<float>(r)),
        g(alloc<float>(n)),b(alloc<float>(n)),pad(alloc<unsigned>(words)),
        a(size),scale(n),bias(n),ref(size),mean(r),var(r) {
        cudaCheck(cudaEventCreate(&start)); cudaCheck(cudaEventCreate(&stop));
        cudaCheck(cudaMemset(pad,1,words*4));
        std::mt19937 rng(20261219);
        for(float& f:a) f=(int(rng()%20001)-10000)/1024.f;
        for(int j=0;j<n;j++){scale[j]=(j%7-3)*0.25f;bias[j]=(j%5-2)*0.125f;}
        send(x,a);send(g,scale);send(b,bias);
        for(int i=0;i<r;i++){
            for(int j=0;j<n;j++) mean[i]+=a[i*n+j];
            mean[i]/=n;
            for(int j=0;j<n;j++){double d=a[i*n+j]-mean[i];var[i]+=d*d;}
            var[i]/=n;
            for(int j=0;j<n;j++) ref[i*n+j]=scale[j]*(a[i*n+j]-mean[i])/sqrt(var[i]+EPSILON)+bias[j];
        }
    }
    ~Case(){
        for(float* f:{x,y,m,v,g,b}) cudaCheck(cudaFree(f));
        cudaCheck(cudaFree(pad));cudaCheck(cudaEventDestroy(start));cudaCheck(cudaEventDestroy(stop));
    }
    void call(Path p){ p.launch(x,y,m,v,g,b,r,n); }
    void flush(){ evict<<<1024,256>>>(pad,words);cudaCheck(cudaGetLastError()); }
    template<class T> double check(float* dev,const std::vector<T>& expected){
        std::vector<float> result(expected.size());
        cudaCheck(cudaMemcpy(result.data(),dev,result.size()*4,cudaMemcpyDeviceToHost));
        double worst=0;
        for(size_t i=0;i<result.size();i++){
            double e=std::abs(double(result[i])-expected[i]);
            if(!(e<=1e-4+1e-4*std::abs(double(expected[i])))){
                fprintf(stderr,"FAIL index %zu got %g expected %.10g\n",i,result[i],double(expected[i]));exit(2);
            }
            worst=std::max(worst,e);
        }
        return worst;
    }
    void validate(Path p){
        cudaCheck(cudaMemset(y,255,size*4));cudaCheck(cudaMemset(m,255,r*4));cudaCheck(cudaMemset(v,255,r*4));
        call(p);
        if(p.launch==copy_ref) {check(y,a);return;}
        double ey=check(y,ref),em=check(m,mean),ev=check(v,var);
        fprintf(stderr,"PASS %s %dx%d max_abs y=%.8g mean=%.8g var=%.8g\n",p.name,r,n,ey,em,ev);
    }
    float measure(Path p,bool cold){
        if(cold) flush(); else call(p);
        cudaCheck(cudaEventRecord(start));
        call(p); // No sync, event or eviction between v1's three launches.
        cudaCheck(cudaEventRecord(stop));
        cudaCheck(cudaEventSynchronize(stop));
        float ms;cudaCheck(cudaEventElapsedTime(&ms,start,stop));
        return 1000*ms;
    }
};
int main(int argc,char** argv){
    std::string mode=argc>1?argv[1]:"bench";
    int l2;cudaCheck(cudaDeviceGetAttribute(&l2,cudaDevAttrL2CacheSize,0));
    int factor=mode=="probe"?16:8;
    fprintf(stderr,"L2=%d eviction_bytes=%d\n",l2,l2*factor);
    if(mode=="profile" || mode=="trace"){
        if(argc!=5) return 1;
        for(auto p:paths) if(std::string(p.name)==argv[2]){
            int r=atoi(argv[3]),n=atoi(argv[4]);
            if((r!=64 && r!=4096)||(n!=1024 && n!=2048))return 1;
            Case c(r,n,l2,factor);
            c.validate(p);
            for(int i=0;i<30;i++) c.measure(p,true);
            if(mode=="profile"){c.flush();cudaCheck(cudaDeviceSynchronize());}
            cudaCheck(cudaProfilerStart());
            if(mode=="trace") for(int i=0;i<5;i++) c.measure(p,true);
            else {c.call(p);cudaCheck(cudaDeviceSynchronize());}
            cudaCheck(cudaProfilerStop());
            return 0;
        }
        return 1;
    }
    if(mode!="bench" && mode!="probe" && mode!="check") return 1;
    std::mt19937 order(20261219);
    printf("rows,width,batch,round,cache,path,us\n");
    for(auto shape: {std::make_pair(64,1024),std::make_pair(64,2048),std::make_pair(4096,1024)}){
        Case c(shape.first,shape.second,l2,factor);
        std::vector<Path> test(std::begin(paths),std::end(paths));
        for(auto p:test) c.validate(p);
        if(mode=="check") continue;
        for(int batch=1;batch<=3;batch++){
            for(auto p:test) for(int i=0;i<30;i++){c.measure(p,true);c.measure(p,false);}
            for(int i=1;i<=301;i++){
                std::shuffle(test.begin(),test.end(),order);
                for(auto p:test) for(int j=0;j<(mode=="probe"?1:2);j++){
                    bool cold=mode=="probe" || ((i+j)%2==0);
                    float us=c.measure(p,cold);
                    printf("%d,%d,%d,%d,%s,%s,%.6f\n",c.r,c.n,batch,i,cold?"cold":"warm",p.name,us);
                }
            }
        }
    }
}
