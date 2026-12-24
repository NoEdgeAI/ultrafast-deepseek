
// Q-only projection. Includes the existing packed-word implementation.
#include "../head_trial.cu"
namespace pr95 {
template<int Style,int Unroll>
__device__ __forceinline__
void original95(const U* __restrict__ x,const Packet* __restrict__ p,const uint2* __restrict__ compact,
       BF* __restrict__ y,int m,int n,const int* gate){
    constexpr int width=16384;
    int lane=threadIdx.x,g=lane>>2,t=lane&3;
    int tile=blockIdx.x;
    int r=t*2,col=tile*16+g;
    float4 sum={};
    if(tile<n/16){
        const U* src=x+(g<m?g:0)*2560+t;
        if(*gate){
            const auto* row=compact+tile*320*32+lane;
            #pragma unroll Unroll
            for(int j=0;j<320;j++){
                uint4 a=expand8<Style>(row[j*32]);
                uint2 v=make_uint2(src[j*8],src[j*8+4]);
                sum=product(a,v,sum);
            }
        }else{
            const auto* row=p+tile*320;
            #pragma unroll 16
            for(int j=0;j<320;j++){
                uint4 a=unpack(row+j,lane);
                uint2 v=make_uint2(src[j*8],src[j*8+4]);
                sum=product(a,v,sum);
            }
        }
    }
    if(r<m){y[r*width+col]=__float2bfloat16_rn(sum.x);y[r*width+col+8]=__float2bfloat16_rn(sum.z);}
    if(r+1<m){y[(r+1)*width+col]=__float2bfloat16_rn(sum.y);y[(r+1)*width+col+8]=__float2bfloat16_rn(sum.w);}
}
template<int Unroll>
__device__ __forceinline__
void partial95(const U*__restrict__ x,const Packet*__restrict__ full,const Packet*__restrict__ small,
       const int*__restrict__ keys,const int*__restrict__ extras,BF*__restrict__ y,
       int n,int width){
    constexpr int cols=16384;
    int lane=threadIdx.x,g=lane>>2,t=lane&3,r=t*2;
    int tile=blockIdx.x;
    bool dynamic=tile>=width/16;
    int chosen=-1;
    const Packet*table=small;
    if(dynamic){
        chosen=extras[tile-width/16];
        if(unsigned(chosen)>=unsigned(n))return;
        tile=chosen/16;table=full;
    }
    const Packet*row=table+tile*320;
    const U*src=x+(g<7?g:0)*2560+t;
    float4 sum={};
    #pragma unroll Unroll
    for(int j=0;j<320;j++){
        uint4 a=unpack(row+j,lane);
        uint2 v=make_uint2(src[8*j],src[8*j+4]);
        sum=product(a,v,sum);
    }
    int a=dynamic?chosen:keys[tile*16+g];
    int b=dynamic?chosen:keys[tile*16+g+8];
    if((!dynamic||g==(chosen&15))&&unsigned(a)<unsigned(n)){
        y[r*cols+a]=__float2bfloat16_rn(sum.x);
        if(r<6)y[(r+1)*cols+a]=__float2bfloat16_rn(sum.y);
    }
    if((!dynamic||g+8==(chosen&15))&&unsigned(b)<unsigned(n)){
        y[r*cols+b]=__float2bfloat16_rn(sum.z);
        if(r<6)y[(r+1)*cols+b]=__float2bfloat16_rn(sum.w);
    }
}

// Alternatives 2/3 keep 8192 entries, 4/5 keep 6144. Modes 3/4 union
// these with the current committed context only. Other modes stay dense.
struct Context {
    const int* words;
    const int* len;
    const int* slot;
    const long long* position;
    const int* anchor;
    int capacity;
    int first;
    int valid;
};
__device__ __forceinline__ int rows95(int m){return m>=4?6144:8192;}
__device__ __forceinline__ bool recent95(int m){return m==3||m==4;}
__global__ void init95(BF*y,const int*mode,const int*order,int*extra,int*seen,Context ctx){
    const int code=*mode;
    if(code<2||code>5)return;
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<7*16384/2)reinterpret_cast<unsigned*>(y)[j]=0xff80ff80u;
    if(blockIdx.x!=0)return;
    const int t=threadIdx.x;
    __shared__ int copy[128];
    __shared__ int count;
    if(!t){
        count=0;
        if(recent95(code)&&*ctx.slot==0){
            const int total=*ctx.len;
            if(total>0&&total<=ctx.capacity&&*ctx.position==static_cast<long long>(total)&&
               *ctx.anchor>=0&&*ctx.anchor<129280&&ctx.words[total-1]==*ctx.anchor)count=total;
        }
    }
    __syncthreads();
    if(t<128){
        const int offset=count-1-t;
        int token=-1;
        if(offset>=0){
            const int word=ctx.words[offset];
            if(word>=ctx.first&&word<ctx.first+ctx.valid){
                const int local=word-ctx.first;
                if(order[local]>=rows95(code))token=local;
            }
        }
        copy[t]=token;
    }
    __syncthreads();
    if(t<128){
        int key=copy[t];
        if(key>=0){
            #pragma unroll 4
            for(int i=0;i<t;i++)if(copy[i]==key){key=-1;break;}
        }
        extra[t]=key;
    }
    if(!t)*seen=count;
}
__global__ __launch_bounds__(32)
void scores(const U*__restrict__ x,const Packet* __restrict__ full,const uint2*__restrict__ e8,
     const Packet*__restrict__ part,const int*__restrict__ keys,const int* __restrict__ extra,
     BF* __restrict__ y,const int* __restrict__ mode,int n){
    const int code=*mode;
    if(code<2||code>5){
        // Only the original 0/1 choices can request the compact q8 branch.
        original95<1,16>(x,full,e8,y,7,n,mode);
        return;
    }
    const int count=rows95(code);
    if(blockIdx.x<count/16+(recent95(code)?128:0))
        partial95<8>(x,full,part,keys,extra,y,n,count);
}
}
extern "C" int sample95(const U*x,const Packet*full,const uint2*compact,const Packet*part,const int*keys,const int*order,
         int*extras,int*seen,BF*y,const int*mode,const int*words,const int*len,const int*slot,const long long*position,
         const int*anchor,int capacity,int first,int n,cudaStream_t st){
    if(!x||!full||!compact||!part||!keys||!order||!extras||!seen||!y||!mode||!words||!len||!slot||!position||!anchor||
        capacity<128||capacity>1048576||first<0||first%16384||first>114688||n!=(first==114688?14592:16384)||
        uintptr_t(full)%128||uintptr_t(part)%128||uintptr_t(compact)%16||uintptr_t(y)%4||uintptr_t(position)%8)return -18;
    pr95::Context ctx{words,len,slot,position,anchor,capacity,first,n};
    pr95::init95<<<224,256,0,st>>>(y,mode,order,extras,seen,ctx);
    pr95::scores<<<1024,32,0,st>>>(x,full,compact,part,keys,extras,y,mode,n);
    return int(cudaPeekAtLastError());
}
