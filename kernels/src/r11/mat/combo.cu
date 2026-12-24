#include "engine.cuh"
template<int N,int K,int S,bool Q>
static int versions(const unsigned*x,const void*w, const unsigned char*scale, float4*buf,int m,int code,cudaStream_t st){
    if constexpr(Q){if(!scale)return -8;}
    constexpr int blocks=N/16*S;
    #define FIRE(L,W) case L*2+W:pieces<N,K,S,L,W,Q><<<blocks,32,0,st>>>(x,w,scale,buf,m);break
    switch(code){
        FIRE(2,0);FIRE(2,1);FIRE(4,0);FIRE(4,1);
        FIRE(8,0);FIRE(8,1);FIRE(16,0);FIRE(16,1);
        default:return -7;
    }
    #undef FIRE
    return int(cudaPeekAtLastError());
}
extern "C" int multi(const unsigned*x,const void*w,const unsigned char*scale,float4*scratch,int m,int n,int k,int version,cudaStream_t st){
    if(!x||!w||!scratch||m<1||m>8)return -11;
    if(n==384 && k==5120 && !scale)
        return versions<384,5120,16,false>(x,w,nullptr,scratch,m,version,st);
    if(n==1024&&k==4096){
        if(scale)return versions<1024,4096,8,true>(x,w,scale,scratch,m,version,st);
        return versions<1024,4096,8,false>(x,w,nullptr,scratch,m,version,st);
    }
    return -12;
}
template<int N,int S,bool ROUND,int THREADS>
__global__ void merge(const float4* __restrict__ tmp,void* __restrict__ out,int m){
    const int i=blockIdx.x*THREADS+threadIdx.x;
    int lane=i&31,col=(lane&3)*2,row=(i/32)*16+(lane>>2);
    const float4 *base=tmp+(i/32)*32*S+lane;
    float4 v={};
    #pragma unroll
    for(int s=0;s<S;s++){
        float4 t=base[s*32];
        if constexpr(ROUND){
            auto z=__floats2bfloat162_rn(t.x,t.y);
            auto b=__floats2bfloat162_rn(t.z,t.w);
            auto xy=__bfloat1622float2(z),zw=__bfloat1622float2(b);
            t=make_float4(xy.x,xy.y,zw.x,zw.y);
        }
        v.x=__fadd_rn(v.x,t.x);
        v.y=__fadd_rn(v.y,t.y);
        v.z=__fadd_rn(v.z,t.z);
        v.w=__fadd_rn(v.w,t.w);
    }
    if constexpr(ROUND){
        BF* o=(BF*)out;
        if(col<m){o[col*N+row]=__float2bfloat16_rn(v.x);o[col*N+row+8]=__float2bfloat16_rn(v.z);}
        if(col+1<m){o[(col+1)*N+row]=__float2bfloat16_rn(v.y);o[(col+1)*N+row+8]=__float2bfloat16_rn(v.w);}
    }else{
        float*o=(float*)out;
        if(col<m){o[col*N+row]=v.x;o[col*N+row+8]=v.z;}
        if(col+1<m){o[(col+1)*N+row]=v.y;o[(col+1)*N+row+8]=v.w;}
    }
}
extern "C" int output14(const float4*buf,void*out,int m,int n,int t,cudaStream_t st){
    if(m<1||m>8||!buf||!out||(n!=384&&n!=1024))return -1;
    #define GO(T) case T:if(n==384){merge<384,16,false,T><<<768/T,T,0,st>>>(buf,out,m);}else{merge<1024,8,true,T><<<2048/T,T,0,st>>>(buf,out,m);}break
    switch(t){GO(32);GO(64);GO(128);GO(256);default:return -3;}
    #undef GO
    return int(cudaPeekAtLastError());
}
