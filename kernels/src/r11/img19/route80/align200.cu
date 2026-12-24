// Isolated stable packing for 384 routed experts. Histogram and scan
// use integer counts. A route never trades places with an earlier row
// in the same expert, regardless of the CTA completion order.
#include <cuda_runtime.h>
#include <stdint.h>
namespace align200 {
constexpr int E=384, B=256;
__device__ __forceinline__ int scanwarp(int x){
    int lane=int(threadIdx.x)&31;
    #pragma unroll
    for(int i=1;i<32;i<<=1){
        int tmp=__shfl_up_sync(0xffffffffu,x,i);
        if(lane>=i)x+=tmp;
    }
    return x;
}
template<class T>
__global__ void histogram(const T*__restrict__ id,int*__restrict__ hist,
        int*__restrict__ sorted,int*__restrict__ expert,int n,int cap,int maxblocks){
    __shared__ unsigned freq[E];const int t=threadIdx.x;
    int j=blockIdx.x*B+t;
    for(int e=t;e<E;e+=B)freq[e]=0;
    for(int q=j;q<cap;q+=B*gridDim.x)sorted[q]=n;
    for(int q=j;q<maxblocks;q+=B*gridDim.x)expert[q]=-1;
    __syncthreads();
    if(j<n){
        T item=id[j];
        if(item>=0&&item<E)atomicAdd(freq+int(item),1);
    }
    __syncthreads();
    for(int e=t;e<E;e+=B)hist[blockIdx.x*E+e]=freq[e];
}
__global__ void prefix(int*__restrict__ hist,int*__restrict__ experts,int*count,int nseg,int tile,int cap){
    const int t=threadIdx.x,l=t&31,w=t>>5;
    int total=0;
    #pragma unroll 4
    for(int i=0;i<nseg;i++){
        int a=hist[i*E+t];
        hist[i*E+t]=total;
        total+=a;
    }
    __shared__ int warp[12];
    int units=(total+tile-1)/tile;
    int u=scanwarp(units);
    if(l==31)warp[w]=u;
    __syncthreads();
    if(w==0){
       int all=scanwarp(l<12?warp[l]:0);
       if(l<12)warp[l]=all;
       if(l==11)*count=all*tile;
    }
    __syncthreads();
    int offset=(w?warp[w-1]:0)+u-units;
    hist[nseg*E+t]=offset*tile;
    for(int j=0;j<units;j++)if((offset+j)*tile<cap)experts[offset+j]=t;
}
template<class T>
__global__ void publish(const T*__restrict__ id,const int*__restrict__ hist,int*__restrict__ sorted,int n,int cap){
    const int t=threadIdx.x,j=blockIdx.x*B+t,l=t&31,w=t>>5;
    __shared__ unsigned char visits[8][E];
    for(int i=t;i<8*E;i+=B)reinterpret_cast<unsigned char*>(visits)[i]=0;
    T k=j<n?id[j]:T(-1);
    int peer=(k>=0&&k<E)?int(k):E;
    unsigned matches=__match_any_sync(0xffffffffu,peer);
    __syncthreads();
    if(l==__ffs(matches)-1 && peer<E)visits[w][peer]=__popc(matches);
    __syncthreads();
    if(peer<E){
       int place=hist[blockIdx.x*E+peer]+hist[gridDim.x*E+peer];
       #pragma unroll
       for(int i=0;i<8;i++)if(i<w)place+=visits[i][peer];
       place+=__popc(matches&((1u<<l)-1));
       if(place>=0&&place<cap)sorted[place]=j;
    }
}
template<class T> int run(const T*ids,int*x,int*y,int*q,int*aux,int n,int tile,int cap,int maxblocks,cudaStream_t s){
    int nb=(n+B-1)/B;
    histogram<<<nb,B,0,s>>>(ids,aux,x,y,n,cap,maxblocks);
    prefix<<<1,E,0,s>>>(aux,y,q,nb,tile,cap);
    publish<<<nb,B,0,s>>>(ids,aux,x,n,cap);
    return int(cudaPeekAtLastError());
}
}
extern "C" int stable200(const void*ids,int*x,int*y,int*c,int*tmp,int m,int tile,int cap,int blocks,int length,int bytes,cudaStream_t st){
    if(m<1||m>4096||!ids||!x||!y||!c||!tmp||(bytes!=4&&bytes!=8))return -10;
    int n=6*m;
    if(tile!=8&&tile!=16&&tile!=32&&tile!=48&&tile!=64)return -11;
    int high=n+384*(tile-1);high=high<n*tile?high:n*tile;
    if(cap<high||cap>n*tile||blocks!=(cap+tile-1)/tile||length<384*(1+(n+255)/256))return -12;
    if(((uintptr_t(x)|uintptr_t(y)|uintptr_t(c)|uintptr_t(tmp))&3u)||(uintptr_t(ids)&unsigned(bytes-1)))return -13;
    if(bytes==4)return align200::run((const int*)ids,x,y,c,tmp,n,tile,cap,blocks,st);
    return align200::run((const int64_t*)ids,x,y,c,tmp,n,tile,cap,blocks,st);
}
