// Synthetic SM89 rate screen only. Fold vector words to observable checksums.
// The plain and packed+unpack arms consume identical reconstructed E2M1 codes.
// The raw packed read is an optimistic bound and deliberately omits lookup cost.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <cassert>
#include <vector>
#include <random>
#include <string>
#define OK(x) do{cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"CUDA error %d line %d\n",int(e),__LINE__);std::exit(2);}}while(0)
using U=unsigned;
using S=unsigned short;
using V=unsigned char;
__device__ __forceinline__ U mixword(U w){
 w^=w>>16;w*=0x7feb352du;w^=w>>15;w*=0x846ca68bu;return w^(w>>16);
}
__device__ __forceinline__ U rotate32(U a){return (a<<5)|(a>>27);}
__device__ __forceinline__ U flatten(uint4 q,U s){
 return (((q.x*31u+q.y)*31u+q.z)*31u+q.w)*31u+s;
}
template<int Bits>
__device__ __forceinline__ uint4 expand(U a,U b,U c,const S* __restrict__ lut){
 U raw[4]={a,b,c,0u};U val[4]={};
 #pragma unroll
 for(int i=0;i<8;i++){
    int shift=8+i*Bits;
    U index=__funnelshift_r(raw[shift/32],raw[shift/32+1],shift%32)&((1u<<Bits)-1u);
    val[i/2]|=U(lut[index])<<(16*(i&1));
 }
 return make_uint4(val[0],val[1],val[2],val[3]);
}
template<int Bits>
__global__ void init(U* q,uint4* w,V* scale,int count,const S* lut){
 for(int i=threadIdx.x+blockDim.x*blockIdx.x;i<count;i+=blockDim.x*gridDim.x){
    U a=(mixword(U(i)*31+17)&0xffffff00u)|(118+(U(i)&3));
    U b=mixword(U(i)*917+5861),c=mixword(U(i)*8765+23);
    q[i]=a;q[i+count]=b;
    if constexpr(Bits==11)q[i+2*count]=c;
    else{c&=65535;reinterpret_cast<S*>(q+2*count)[i]=S(c);}
    // Independent scalar extraction for the uncompressed-copy reference.
    unsigned long long lo=U(a)|((unsigned long long)b<<32);
    U d[4]={};
    #pragma unroll
    for(int j=0;j<8;j++){
       int s=8+j*Bits;
       U a0=s<64?U(lo>>s):U(c>>(s-64));
       if(s<64&&s+Bits>64)a0|=c<<(64-s);
       d[j/2]|=U(lut[a0&((1<<Bits)-1)])<<(16*(j&1));
    }
    w[i]=make_uint4(d[0],d[1],d[2],d[3]);scale[i]=a&255;
 }
}
template<int Bits,int Mode>
__global__ void read_codes(const U* __restrict__ q,const uint4* __restrict__ w,const V* __restrict__ scale,int count,
                           const S* __restrict__ lut,U* sums){
 U acc=0;
 for(int i=threadIdx.x+blockDim.x*blockIdx.x;i<count;i+=blockDim.x*gridDim.x){
    if constexpr(Mode==0){
        uint4 val=w[i];
        acc=rotate32(acc)^flatten(val,scale[i]);
    }else{
        U a=q[i],b=q[i+count],c;
        if constexpr(Bits==11)c=q[i+2*count];
        else c=reinterpret_cast<const S*>(q+2*count)[i];
        if constexpr(Mode==1)acc=rotate32(acc)^(a+31*b+961*c);
        else acc=rotate32(acc)^flatten(expand<Bits>(a,b,c,lut),a&255u);
    }
 }
 #pragma unroll
 for(int j=16;j>0;j/=2)acc^=__shfl_xor_sync(0xffffffff,acc,j);
 if((threadIdx.x&31)==0)sums[blockIdx.x*8+threadIdx.x/32]=acc;
}
template<int Bits>
__global__ void compare_all(const U* q,const uint4* w,const V* scale,int count,const S* lut,U* bad){
 U errors=0;
 for(int i=threadIdx.x+blockDim.x*blockIdx.x;i<count;i+=blockDim.x*gridDim.x){
    U a=q[i],b=q[i+count],c;
    if constexpr(Bits==11)c=q[i+2*count];
    else c=reinterpret_cast<const S*>(q+2*count)[i];
    uint4 v=expand<Bits>(a,b,c,lut),z=w[i];
    if(v.x!=z.x||v.y!=z.y||v.z!=z.z||v.w!=z.w||scale[i]!=(a&255))errors++;
 }
 if(errors)atomicAdd(bad,errors);
}
__global__ void clear_l2(U* base,int n,U seed){
 for(U k=threadIdx.x+blockDim.x*blockIdx.x;k<n;k+=blockDim.x*gridDim.x)base[k]=mixword(k+seed);
}
int card=0;
template<int Bits>
void one(int experts,int blocks,int iters){
 int count=3*experts*(3*(2304/8)*5120/32);
 S* lut;V* scale;U *q,*scratch,*sums,*bad;uint4* w;
 std::mt19937 gen(28401u+card*1727+Bits+experts*31);
 std::vector<S> codebook(1<<Bits);
 for(int j=0;j<(1<<Bits);j++)codebook[j]=static_cast<S>(gen());
 constexpr int tmp=32*1024*1024;
 OK(cudaMalloc(&lut,2*codebook.size()));OK(cudaMemcpy(lut,codebook.data(),2*codebook.size(),cudaMemcpyHostToDevice));
 OK(cudaMalloc(&w,16u*count));OK(cudaMalloc(&scale,count));OK(cudaMalloc(&q,12u*count));
 OK(cudaMalloc(&scratch,4*tmp));OK(cudaMalloc(&sums,blocks*8*4));OK(cudaMalloc(&bad,4));OK(cudaMemset(bad,0,4));
 init<Bits><<<512,256>>>(q,w,scale,count,lut);
 compare_all<Bits><<<512,256>>>(q,w,scale,count,lut,bad);
 OK(cudaDeviceSynchronize());
 U invalid=0;OK(cudaMemcpy(&invalid,bad,4,cudaMemcpyDeviceToHost));assert(!invalid);
 cudaEvent_t t,b;OK(cudaEventCreate(&t));OK(cudaEventCreate(&b));
 std::vector<int> order={0,1,2};std::vector<float> times[3];
 std::vector<U> ref(blocks*8),other(blocks*8);
 for(int k=-7;k<iters;k++){
    std::shuffle(order.begin(),order.end(),gen);
    for(int mode:order){
        clear_l2<<<1024,256>>>(scratch,tmp,U(k+114)*3+mode);
        OK(cudaEventRecord(t));
        if(mode==0)read_codes<Bits,0><<<blocks,256>>>(q,w,scale,count,lut,sums);
        if(mode==1)read_codes<Bits,1><<<blocks,256>>>(q,w,scale,count,lut,sums);
        if(mode==2)read_codes<Bits,2><<<blocks,256>>>(q,w,scale,count,lut,sums);
        OK(cudaEventRecord(b));OK(cudaEventSynchronize(b));
        float result=0;OK(cudaEventElapsedTime(&result,t,b));
        if(k>=0)times[mode].push_back(result*1e3f);
        if(k==-1&&mode!=1)OK(cudaMemcpy((mode==0?ref:other).data(),sums,blocks*32,cudaMemcpyDeviceToHost));
    }
 }
 assert(ref==other);
 for(int m=0;m<3;m++){
    auto &x=times[m];std::sort(x.begin(),x.end());
    printf("%d,%d,%d,%d,%d,%d,%d,%u,%.4f,%.4f\n",card,Bits,experts,blocks,iters,m,count*32,count*(m==0?17u:(Bits+1u)),x[x.size()/2],x[(x.size()*95-1)/100]);
 }
 fflush(stdout);
 OK(cudaEventDestroy(t));OK(cudaEventDestroy(b));
 for(void *a:std::vector<void*>{lut,w,scale,q,scratch,sums,bad})OK(cudaFree(a));
}
int main(int argc,char**argv){
 if(argc!=3)return 3;
 int i=atoi(argv[1]),loops=atoi(argv[2]);
 if((i!=2&&i!=3)||loops<7||loops>500)return 3;
 int n=0;OK(cudaGetDeviceCount(&n));size_t avail,cap;
 OK(cudaMemGetInfo(&avail,&cap));assert(n==1&&avail>(14ull<<30));
 card=i;
 puts("card,bits,active,ctas,loops,mode,weights,bytes,med_us,p95_us");
 for(int a:{8,12,16,21})for(int blocks:{512,1024}){
   one<11>(a,blocks,loops);one<9>(a,blocks,loops);
 }
}
