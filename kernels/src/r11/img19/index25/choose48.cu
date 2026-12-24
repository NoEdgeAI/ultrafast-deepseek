// Deterministic, one-block per index query, full precision 512-of-N.
// A smaller live width alters only the dispatch shape. No approximate keys.
#include <cuda_runtime.h>
#include <cstdint>
#include <math_constants.h>
using U=uint32_t;
static constexpr U mask=~0u;
__device__ __forceinline__ U scorekey(float x){
    if(isnan(x)||x==-CUDART_INF_F)return 0u;
    U u=(x==0.f)?0u:__float_as_uint(x);
    return u^(u>>31?~0u:0x80000000u);
}
__device__ __forceinline__ U prefix_warp(U value){
   int lane=threadIdx.x%32;
   #pragma unroll
   for(int d=1;d<32;d*=2){
       U other=__shfl_up_sync(mask,value,d);
       if(lane>=d)value+=other;
   }
   return value;
}
// Only the first 256 threads consume the prefix array. All threads
// participate in block-wide barriers. Small counts use 16-bit exact lanes.
template<int NT>
__device__ __forceinline__ U prefix256(U value,U* workspace){
   const int t=threadIdx.x,lane=t&31,warp=t>>5;
   U r=0;
   if(t<256){r=prefix_warp(value);if(lane==31)workspace[warp]=r;}
   __syncthreads();
   if(warp==0){
      U z=lane<8?workspace[lane]:0;
      U y=prefix_warp(z);
      if(lane<8)workspace[lane]=y;
   }
   __syncthreads();
   U out=(t>=32&&t<256?workspace[warp-1]:0)+r-value;
   __syncthreads();
   return out;
}
template<int N,int NT,int H>
__device__ __forceinline__ void routine(const float*x,int n,int*out){
    static_assert(N%NT==0 && N<=8192 && NT>=256 && NT<=1024);
    constexpr int LOOPS=N/NT;
    const int t=threadIdx.x;
    const int lane=t&31;
    __shared__ U hist[H][256];
    __shared__ U scratch[16],pivot,before,done,total;
    U keys[LOOPS];
    #pragma unroll
    for(int j=0;j<LOOPS;j++){
        int e=t+j*NT;
        keys[j]=e<n?scorekey(x[e]):0;
    }
    U selected=0,less=0,limit=512;
    if(n>512){
        #pragma unroll 1
        for(int bit=24;bit>=0;bit-=8){
            for(int k=t;k<256*H;k+=NT)hist[k/256][k%256]=0;
            if(!t){pivot=0;before=0;done=1;}
            __syncthreads();
            #pragma unroll
            for(int j=0;j<LOOPS;j++){
                U key=keys[j];
                if(key && (key&less)==selected){
                    U idx=(key>>bit)&255u;
                    atomicAdd(&hist[(t/32)%H][idx],1u);
                }
            }
            __syncthreads();
            U cnt=0;
            if(t<256){
                #pragma unroll
                for(int h=0;h<H;h++)cnt+=hist[h][255-t];
            }
            U earlier=prefix256<NT>(cnt,scratch);
            if(t<256 && earlier<limit && earlier+cnt>=limit){
                pivot=255-t;before=earlier;done=earlier+cnt==limit;
            }
            __syncthreads();
            U block=pivot;
            selected|=block<<bit;less|=255u<<bit;
            limit-=before;
            if(done)break;
            __syncthreads();
        }
    }
    // Highest values first, in ascending logical position within the
    // greater set. Boundary ties are taken in ascending position order.
    __syncthreads();
    U high[LOOPS],same[LOOPS];
    #pragma unroll
    for(int j=0;j<LOOPS;j++){
        int warp=j*(NT/32)+(t/32);
        U u=keys[j];
        high[j]=__ballot_sync(mask,u>selected);
        same[j]=__ballot_sync(mask,u==selected && u!=0u);
        if(!lane)hist[0][warp]=__popc(high[j])+(__popc(same[j])<<16);
    }
    __syncthreads();
    U pair=t<N/32?hist[0][t]:0u;
    U skip=prefix256<NT>(pair,scratch);
    if(t<N/32)hist[0][t]=skip;
    if(t==N/32-1)total=pair+skip;
    __syncthreads();
    U gt=total&65535u;
    const U sub=(1u<<lane)-1;
    #pragma unroll
    for(int j=0;j<LOOPS;j++){
        U val=hist[0][j*(NT/32)+(t/32)];
        U k=keys[j],r=512;
        if(k>selected)r=(val&65535u)+__popc(high[j]&sub);
        else if(k==selected&&k)r=gt+(val>>16)+__popc(same[j]&sub);
        if(r<512)out[r]=j*NT+t;
    }
    for(int k=t;k<512;k+=NT)if(unsigned(k)>=gt+(total>>16))out[k]=-1;
}
template<int NT,int H>
__global__ void select48(const float* src,const int*ends,int*dest,int width,int stride,int out_stride){
    int id=blockIdx.x,n=ends[id];
    // Oversized requests cannot use this path. The capture branch is
    // chosen by a checked upper bound. Make misdispatch fail in tests.
    if(n<0||n>width){if(!threadIdx.x)dest[id*out_stride]=-2;return;}
    const float*x=src+id*stride;
    int* y=dest+id*out_stride;
    if(n<=1024)routine<1024,NT,H>(x,n,y);
    else if(n<=2048)routine<2048,NT,H>(x,n,y);
    else if(n<=4096)routine<4096,NT,H>(x,n,y);
    else routine<8192,NT,H>(x,n,y);
}
extern "C" int shortlist48(const float*src,const int*ends,int*idx,int rows,int width,int stride,int out_stride,int mode,cudaStream_t stream){
    if(!src||!ends||!idx||rows<1||rows>128||width<1||width>8192||stride<width||stride>(1<<22)||out_stride<512||out_stride>8192)return -2;
    #define PICK(t,h) select48<t,h><<<rows,t,0,stream>>>(src,ends,idx,width,stride,out_stride)
    switch(mode){
        case 0:PICK(256,1);break;
        case 1:PICK(512,1);break;
        case 2:PICK(1024,1);break;
        case 3:PICK(256,4);break;
        case 4:PICK(512,4);break;
        case 5:PICK(1024,4);break;
        default:return -3;
    }
    return int(cudaPeekAtLastError());
}
