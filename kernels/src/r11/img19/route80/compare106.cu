// Numeric experiment only. Measure equivalence of two native E4M3 MMA
// instructions to the incumbent BF16 MMA on exactly representable inputs.
#include <cuda_runtime.h>
#include <stdint.h>
namespace bits106 {
using V=unsigned;
__device__ __forceinline__ float4 mul16bf(uint4 w,uint2 x,float4 c){
    float4 r;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
       :"=f"(r.x),"=f"(r.y),"=f"(r.z),"=f"(r.w)
       :"r"(w.x),"r"(w.y),"r"(w.z),"r"(w.w),"r"(x.x),"r"(x.y),
        "f"(c.x),"f"(c.y),"f"(c.z),"f"(c.w));
    return r;
}
__device__ __forceinline__ float4 mul16f8(uint2 w,V x,float4 c){
    float4 r;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.e4m3.e4m3.f32 "
       "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};"
       :"=f"(r.x),"=f"(r.y),"=f"(r.z),"=f"(r.w)
       :"r"(w.x),"r"(w.y),"r"(x),
        "f"(c.x),"f"(c.y),"f"(c.z),"f"(c.w));
    return r;
}
__device__ __forceinline__ float4 mul32f8(uint4 w,uint2 x,float4 c){
    float4 r;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
       :"=f"(r.x),"=f"(r.y),"=f"(r.z),"=f"(r.w)
       :"r"(w.x),"r"(w.y),"r"(w.z),"r"(w.w),"r"(x.x),"r"(x.y),
        "f"(c.x),"f"(c.y),"f"(c.z),"f"(c.w));
    return r;
}
__device__ __forceinline__ float shift(int v){return __int_as_float((127+v)<<23);}
__device__ __forceinline__ float4 adjust(float4 y,int4 exp,int sign){
    return make_float4(y.x*shift(sign*exp.x),y.y*shift(sign*exp.y),
                y.z*shift(sign*exp.z),y.w*shift(sign*exp.w));
}
__global__ void compare(const V*__restrict__ wb,const V*__restrict__ xb,
       const V*__restrict__ wf,const V*__restrict__ xf,
       const int*__restrict__ sw,const int*__restrict__ sx,
       float4*__restrict__ out,int n,int g){
    int id=blockIdx.x*4+threadIdx.x/32;
    if(id>=n)return;
    int lane=threadIdx.x&31,r=lane/4,t=lane%4;
    float4 ref={},short8={},long8={};
    #pragma unroll 1
    for(int i=0;i<g;i++){
        int off=id*g+i;
        int a=sw[off*16+r],b=sw[off*16+r+8];
        int x=sx[off*8+t*2],y=sx[off*8+t*2+1];
        int4 e=make_int4(a+x,a+y,b+x,b+y);
        const V* l=wf+(off*16+r)*8+t;
        const V* c=xf+(off*8+r)*8+t;
        uint4 f=make_uint4(l[0],l[64],l[4],l[68]);
        uint2 h=make_uint2(c[0],c[4]);
        short8=adjust(short8,e,-1);
        #pragma unroll
        for(int j=0;j<2;j++){
            const V* p=wb+(off*16+r)*16+t+j*8;
            const V* q=xb+(off*8+r)*16+t+j*8;
            ref=mul16bf(make_uint4(p[0],p[128],p[4],p[132]),make_uint2(q[0],q[4]),ref);
            short8=mul16f8(make_uint2(l[j*4],l[j*4+64]),c[j*4],short8);
        }
        short8=adjust(short8,e,1);
        long8=adjust(mul32f8(f,h,adjust(long8,e,-1)),e,1);
        float4* d=out+off*(3*32)+lane;
        d[0]=ref;d[32]=short8;d[64]=long8;
    }
}
}
extern "C" int compare106(const unsigned*wb,const unsigned*xb,const unsigned*wf,const unsigned*xf,
    const int*sw,const int*sx,float4*out,int n,int g,cudaStream_t st){
    if(!wb||!xb||!wf||!xf||!sw||!sx||!out||n<1||n>16384||g<1||g>40)return -3;
    bits106::compare<<<(n+3)/4,128,0,st>>>(wb,xb,wf,xf,sw,sx,out,n,g);
    return int(cudaPeekAtLastError());
}
