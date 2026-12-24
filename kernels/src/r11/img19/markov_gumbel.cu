// Isolated seven-word Markov/Gumbel experiment, no loaded model or service links.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
using BF=__nv_bfloat16;
struct Item {float val; int id;};
__device__ __forceinline__ Item pick(Item a, Item b){
 return (a.val>b.val||(a.val==b.val&&a.id<=b.id))?a:b;
}
template<int widths>
__device__ __forceinline__ Item warpbest(Item in){
 #pragma unroll
 for(int j=16;j>=widths;j/=2){
    Item b{__shfl_xor_sync(0xffffffff,in.val,j),__shfl_xor_sync(0xffffffff,in.id,j)};
    in=pick(in,b);
 }
 return in;
}
template<int CT,int style>
__global__ void active_score(const BF* __restrict__ w,const BF* __restrict__ emb,
 const BF* __restrict__ raw,BF*__restrict__ q,const float*__restrict__ noise,
 float*__restrict__ dst,const float*__restrict__ bias,int valid,int start,int step){
 int t=blockIdx.x*CT+threadIdx.x;
 int row=t/8,lane=t%8;
 Item part{-__int_as_float(0x7f800000),start+row};
 if(row<valid){
    uint4 a[4],b[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        a[j]=reinterpret_cast<const uint4*>(w+row*256)[lane*4+j];
        b[j]=reinterpret_cast<const uint4*>(emb)[lane*4+j];
    }
    float acc=0.f;
    #pragma unroll
    for(int j=0;j<32;j++)acc=__fmaf_rn(__bfloat162float(reinterpret_cast<BF*>(a)[j]),__bfloat162float(reinterpret_cast<BF*>(b)[j]),acc);
    #pragma unroll
    for(int j=4;j;j/=2)acc=__fadd_rn(acc,__shfl_xor_sync(0xffffffff,acc,j,8));
    if(lane==0){
        float x=__bfloat162float(raw[row]);
        if constexpr(style==1){x=__fmul_rn(bias[step*2],x);acc=__fmul_rn(bias[step*2+1],acc);}
        BF y=__float2bfloat16_rn(__fadd_rn(acc,x));
        q[row]=y;
        part.val=__fadd_rn(__bfloat162float(y),noise[row]);
    }
 }else if(lane==0)q[row]=__ushort_as_bfloat16(0xff80);
 // The first selected lane in each eight-lane segment owns one word.
 part=warpbest<8>(part);
 __shared__ Item ready[CT/32];
 int warp=threadIdx.x>>5;
 if(!(threadIdx.x&31))ready[warp]=part;
 __syncthreads();
 if(!warp){
    Item x=threadIdx.x<CT/32?ready[threadIdx.x]:Item{-__int_as_float(0x7f800000),0x7fffffff};
    x=warpbest<1>(x);
    if(!threadIdx.x){
        dst[blockIdx.x]=x.val;
        dst[gridDim.x+blockIdx.x]=(float)x.id;
    }
 }
}
__global__ void resolve_vote(const float* __restrict__ pairs, float*dst,int width){
 Item a{-__int_as_float(0x7f800000),0x7fffffff};
 for(int j=threadIdx.x;j<width;j+=blockDim.x)a=pick(a,{pairs[j],(int)pairs[width+j]});
 a=warpbest<1>(a);
 __shared__ Item group[16];int warp=threadIdx.x/32;
 if(!(threadIdx.x&31))group[warp]=a;
 __syncthreads();
 if(!warp){
    if(threadIdx.x<blockDim.x/32)a=group[threadIdx.x];
    else a={-__int_as_float(0x7f800000),0x7fffffff};
    a=warpbest<1>(a);
    if(!threadIdx.x){dst[0]=a.val;dst[1]=float(a.id);}
 }
}
extern "C" int mark21(const BF*w,const BF*x,const BF*l,BF*y,const float*noise,float*dst,const float*bias,int valid,int rank,int step,int block,int mode,cudaStream_t s){
 if(!w||!x||!l||!y||!noise||!dst||!bias||step<0||step>6||rank<0||rank>=8||valid!=(rank==7?14592:16384)||mode<0||mode>1)return -12;
 #define ISSUE(m,t) active_score<t,m><<<131072/t,t,0,s>>>(w,x,l,y,noise,dst,bias,valid,rank*16384,step)
 #define WHICH(m) if(block==128){ISSUE(m,128);}else if(block==256){ISSUE(m,256);}else if(block==512){ISSUE(m,512);}else return -13
 if(mode==0){WHICH(0);}else{WHICH(1);}
 return int(cudaPeekAtLastError());
}
extern "C" int vote21(const float*pairs,float*out,int count,cudaStream_t s){
 if(!pairs||!out)return -31;
 if(count==32)resolve_vote<<<1,32,0,s>>>(pairs,out,count);
 else if(count==256||count==512||count==1024)resolve_vote<<<1,256,0,s>>>(pairs,out,count);
 else return -32;
 return int(cudaPeekAtLastError());
}
