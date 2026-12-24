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

// Sum packed counts for each 32-item warp. The lower lane counts
// strict winners and the upper lane tracks equal IDs. No field exceeds
// 16,384. Shared read happens before overwriting the vote map.
template<int NR>__device__ __forceinline__ U scan233(U a,U*ws){
    int tid=threadIdx.x,l=tid&31,w=tid>>5;
    U b=prefix_warp(a);
    if(l==31&&tid<NR)ws[w]=b;
    __syncthreads();
    if(!w){
        U u=l<NR/32?ws[l]:0;
        U c=prefix_warp(u);
        if(l<NR/32)ws[l]=c;
    }
    __syncthreads();
    return b-a+(w&&tid<NR?ws[w-1]:0u);
}
template<int NT,int Aggregation,int Parts>
__device__ __forceinline__ void add233(U*hist,U value,int pos,bool active){
    U t=threadIdx.x,w=t>>5,l=t&31;
    int v=active?(value>>pos)&255u:256u;
    if constexpr(Aggregation==0){
        if(active)atomicAdd(hist+256*(w%Parts)+v,1u);
    }else{
        if(Aggregation==1||pos>=16){
            U m=__match_any_sync(mask,v);
            if(active&&l==__ffs(m)-1)atomicAdd(hist+256*(w%Parts)+v,__popc(m));
        }else if(active)atomicAdd(hist+256*(w%Parts)+v,1u);
    }
}
template<int N,int NT,int AG,int Parts,bool Ordered>
__device__ __forceinline__ void choose(const float*src,int n,int*dest){
    static_assert(N<=16384&&NT>=512&&N%NT==0);
    constexpr int EACH=N/NT,NW=N/32;
    int t=threadIdx.x,l=t&31,w=t>>5;
    __shared__ U hist[2][256*Parts],starts[NW],tmp[32],decision,global;
    U k[EACH];
    #pragma unroll
    for(int j=0;j<EACH;j++){
        unsigned p=t+j*NT;
        k[j]=p<unsigned(n)?scorekey(src[p]):0u;
    }
    U selected=0,covered=0,rank=512;
    if(n>512){
        #pragma unroll 1
        for(int pos=24;pos>=0;pos-=8){
            U*counts=hist[(pos>>3)&1];
            #pragma unroll
            for(int a=t;a<256*Parts;a+=NT)counts[a]=0;
            __syncthreads();
            #pragma unroll
            for(int j=0;j<EACH;j++){
                bool test=(k[j]!=0)&&((k[j]&covered)==selected);
                add233<NT,AG,Parts>(counts,k[j],pos,test);
            }
            __syncthreads();
            if(!w){
                // Warp zero traverses 256 bins in descending score order.
                U c[8],sum=0;
                #pragma unroll
                for(int i=0;i<8;i++){
                    U x=0;
                    #pragma unroll
                    for(int a=0;a<Parts;a++)x+=counts[256*a+255-8*l-i];
                    c[i]=x;sum+=x;
                }
                U acc=prefix_warp(sum);
                U start=acc-sum,word=0;
                #pragma unroll
                for(int i=0;i<8;i++){
                    if(start<rank&&start+c[i]>=rank)
                       word=0x80000000u|((start+c[i]==rank)?0x40000000u:0u)|(start<<8)|(255-8*l-i);
                    start+=c[i];
                }
                U result=__reduce_or_sync(mask,word);
                if(l==0)decision=result;
            }
            __syncthreads();
            U value=decision;
            if(!value)break;
            selected|=(value&255u)<<pos;
            covered|=255u<<pos;
            rank-=(value>>8)&0xffffu;
            if(value&0x40000000u)break;
        }
    }
    // When the first bucket was underfilled, selected == 0 and every
    // finite input wins. The same handling covers padding and NaNs.
    U gt[EACH],eq[EACH];
    #pragma unroll
    for(int j=0;j<EACH;j++){
        U u=k[j];
        gt[j]=__ballot_sync(mask,u>selected);
        eq[j]=__ballot_sync(mask,u==selected&&u);
        if(!l)starts[j*(NT/32)+w]=__popc(gt[j])+(__popc(eq[j])<<16);
    }
    __syncthreads();
    U own=t<NW?starts[t]:0,offset=scan233<NW>(own,tmp);
    if(t<NW)starts[t]=offset;
    if(t==NW-1)global=offset+own;
    __syncthreads();
    U n_gt=global&0xffffu,n_eq=global>>16;
    U lower=(1u<<l)-1;
    #pragma unroll
    for(int j=0;j<EACH;j++){
        U a=starts[j*(NT/32)+w];
        U ahead=(a&0xffffu)+__popc(gt[j]&lower);
        U equal=(a>>16)+__popc(eq[j]&lower);
        U v=k[j],r=512;
        if constexpr(Ordered){
            if(v>selected||(v==selected&&v&&n_gt+equal<512))
                r=ahead+min(equal,512u-n_gt);
        }else{
            if(v>selected)r=ahead;
            else if(v==selected&&v)r=n_gt+equal;
        }
        if(r<512)dest[r]=j*NT+t;
    }
    if(t<512&&t>=n_gt+n_eq)dest[t]=-1;
}
template<int NT,int AG,int Parts,bool Ordered>
__global__ void kernel233(const float*src,const int*ends,int*dest,int width,int stride,int pitch){
    int r=blockIdx.x,n=ends[r];
    const float*x=src+size_t(stride)*r;
    int*y=dest+size_t(pitch)*r;
    if(n<0||n>width){if(!threadIdx.x)y[0]=-2;return;}
    if(n<=1024)choose<1024,NT,AG,Parts,Ordered>(x,n,y);
    else if(n<=2048)choose<2048,NT,AG,Parts,Ordered>(x,n,y);
    else if(n<=4096)choose<4096,NT,AG,Parts,Ordered>(x,n,y);
    else if(n<=8192)choose<8192,NT,AG,Parts,Ordered>(x,n,y);
    else choose<16384,NT,AG,Parts,Ordered>(x,n,y);
}
extern "C" int choose233(const float*src,const int*ends,int*idx,int rows,int width,int stride,int pitch,int mode,cudaStream_t stream){
    if(!src||!ends||!idx||rows<1||rows>128||width<1||width>16384||stride<width||stride>(1<<22)||pitch<512||pitch>8192)return -2;
    #define TRY(t,a,p,o) kernel233<t,a,p,o><<<rows,t,0,stream>>>(src,ends,idx,width,stride,pitch)
    switch(mode){
        case 0:TRY(512,0,1,0);break;
        case 1:TRY(512,1,1,0);break;
        case 2:TRY(512,2,1,0);break;
        case 3:TRY(512,1,4,0);break;
        case 4:TRY(1024,0,1,0);break;
        case 5:TRY(1024,1,1,0);break;
        case 6:TRY(1024,2,1,0);break;
        case 7:TRY(1024,1,4,0);break;
        case 8:TRY(512,0,1,1);break;
        case 9:TRY(512,1,1,1);break;
        case 10:TRY(512,2,1,1);break;
        case 11:TRY(512,1,4,1);break;
        case 12:TRY(1024,0,1,1);break;
        case 13:TRY(1024,1,1,1);break;
        case 14:TRY(1024,2,1,1);break;
        case 15:TRY(1024,1,4,1);break;
        default:return -3;
    }
    #undef TRY
    return int(cudaPeekAtLastError());
}
