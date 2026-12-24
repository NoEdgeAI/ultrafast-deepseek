// Pre-draw mixing of hidden positions and lower-triangular conditional
// Markov embeddings. Never read the ID being proposed or a subsequent ID.
// The guide receives the original hidden states. No change to P.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace af22 {
using bf=__nv_bfloat16;
constexpr int H=5120,V=129280,D=256;
struct __align__(8) Line {bf x[4];};
template<int Items>
__device__ __forceinline__ Line adjust(const Line(&v)[Items],const float*co,int i){
 Line y;
 #pragma unroll
 for(int u=0;u<4;u++){
    float sum=0.f;
    #pragma unroll
    for(int j=0;j<Items;j++)sum=__fmaf_rn(co[j],__bfloat162float(v[j].x[u]),sum);
    y.x[u]=__float2bfloat16_rn(__fadd_rn(__bfloat162float(v[i].x[u]),sum));
 }
 return y;
}
template<int Mode>
__global__ void head(const Line*__restrict__ src,const Line*__restrict__ anchor,Line*__restrict__ out,
               Line*__restrict__ first,const float*__restrict__ a,const float*__restrict__ b,const unsigned*gate){
 const int t=threadIdx.x;
 const bool enabled=gate[0]!=0;
 const int span=H/4;
 if(blockIdx.x==gridDim.x-1){
   if(t<64){
     auto x=anchor[t];Line v[1]={x};
     first[t]=enabled?adjust<1>(v,b,0):x;
   }
   return;
 }
 if constexpr(Mode==0){
   int j=blockIdx.x*blockDim.x+t;
   if(j>=span)return;
   Line temp[7];
   #pragma unroll
   for(int i=0;i<7;i++)temp[i]=src[i*span+j];
   #pragma unroll
   for(int i=0;i<7;i++){
      Line value=temp[i];
      if(i<5&&enabled)value=adjust<7>(temp,a+i*7,i);
      out[i*span+j]=value;
   }
 }else{
   constexpr int T=128;
   int row=blockIdx.x/10, j=(blockIdx.x%10)*T+t;
   if(row>=5||!enabled){out[row*span+j]=src[row*span+j];return;}
   Line temp[7];
   #pragma unroll
   for(int i=0;i<7;i++)temp[i]=src[i*span+j];
   out[row*span+j]=adjust<7>(temp,a+row*7,row);
 }
}
template<int I,typename ID,typename A>
__global__ void mark(const Line*__restrict__ table,const A* anchor,const ID* history,Line*out,
                     const float*__restrict__ b,const unsigned*gate,unsigned*bad){
 const int t=threadIdx.x;
 Line v[I+1];
 #pragma unroll
 for(int j=0;j<=I;j++){
   // j=0 is the already committed correction. j=I is proposal I-1.
   int64_t id=0;
   if(j==0)id=(int64_t)anchor[0];else id=(int64_t)history[j-1];
   if((uint64_t)id>=V){if(!t)atomicExch(bad,1u);id=0;}
   v[j]=table[id*64+t];
 }
 out[t]=*gate?adjust<I+1>(v,b+I*5,I):v[I];
 out[64+t]=v[I]; // unmodified embedding for the confidence fallback
}
}
extern "C" int head23(const void*x,const void*anchor,void*y,void*out,const float*a,const float*b,const unsigned*gate,int mode,cudaStream_t s){
 if(!x||!anchor||!y||!out||!a||!b||!gate||mode<0||mode>1)return -1;
 if(((uintptr_t)x|(uintptr_t)y|(uintptr_t)anchor|(uintptr_t)out)&7)return -2;
 #define HC22(M,N) af22::head<M><<<N+1,128,0,s>>>((const af22::Line*)x,(const af22::Line*)anchor,(af22::Line*)y,(af22::Line*)out,a,b,gate)
 if(mode==0){HC22(0,10);}else{HC22(1,70);}
 #undef HC22
 return int(cudaPeekAtLastError());
}
template<class Z,class A>
static inline int go22(const void*w,const void*c,const void*ids,void*y,const float*b,const unsigned*gate,unsigned*bad,int pos,cudaStream_t s){
 #define CELL22(J) case J:af22::mark<J,Z,A><<<1,64,0,s>>>((const af22::Line*)w,(const A*)c,(const Z*)ids,(af22::Line*)y,b,gate,bad);break
 switch(pos){CELL22(1);CELL22(2);CELL22(3);CELL22(4);default:return -5;}
 #undef CELL22
 return int(cudaPeekAtLastError());
}
extern "C" int embed23(const void*w,const void*c,const void*ids,void*y,const float*b,const unsigned*gate,unsigned*bad,int j,int width,int startwidth,cudaStream_t s){
 if(!w||!c||!ids||!y||!gate||!b||!bad)return -3;
 if(((uintptr_t)w|(uintptr_t)y)&7)return -4;
 #define DIRECT22(T,U) go22<T,U>(w,c,ids,y,b,gate,bad,j,s)
 if(width==4&&startwidth==4)return DIRECT22(int,int);
 if(width==4&&startwidth==8)return DIRECT22(int,int64_t);
 if(width==8&&startwidth==4)return DIRECT22(int64_t,int);
 if(width==8&&startwidth==8)return DIRECT22(int64_t,int64_t);
 #undef DIRECT22
 return -6;
}

