// Additional optional draft-only projection. The 13-bit table remains
// untouched and in use by every target call. All 129280 words participate.
#include "../vocab/runtime.cu"
using U=unsigned;
using Byte=unsigned char;
__device__ __forceinline__ Byte transcode(unsigned short w,int style){
    int sign=(w>>8)&128, mag=w&32767;
    int z=0;
    if(style==3)z=__float2int_rn(__bfloat162float(__ushort_as_bfloat16(mag))*128.f);
    else{
        int delta=style==1?3:4;
        int off=(style==1?119:112)*128;
        int a=mag-off;
        z=(a+((1<<(delta-1))-1)+((a>>delta)&1))>>delta;
    }
    return Byte(sign|min(max(z,0),127));
}
__global__ void prepare8(const Packet* layers,uint2* out,int valid,int mode){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    uint2 code={};
    if(idx/32<valid/16*320){
        uint4 decoded=unpack(layers+idx/32,idx&31);
        #pragma unroll
        for(int j=0;j<8;j++)reinterpret_cast<Byte*>(&code)[j]=transcode(reinterpret_cast<unsigned short*>(&decoded)[j],mode);
    }
    out[idx]=code;
}
extern "C" int make8(const Packet*src,uint2*dst,int n,int mode,cudaStream_t s){
    if(!src||!dst||(n!=16384&&n!=14592)||mode<1||mode>3)return -9;
    prepare8<<<40960,256,0,s>>>(src,dst,n,mode);
    return int(cudaPeekAtLastError());
}
template<int style>
__device__ __forceinline__ U pair8(U bits){
    U magnitude=bits&0x007f007fu;
    U value;
    if constexpr(style==3){
        U base=0x3f803f80u;
        U plus=base+magnitude;
        __nv_bfloat162 v=__hsub2(*reinterpret_cast<__nv_bfloat162*>(&plus),*reinterpret_cast<__nv_bfloat162*>(&base));
        value=*reinterpret_cast<U*>(&v);
    }else if constexpr(style==1)value=0x3b803b80u+(magnitude<<3);
    else value=0x38003800u+(magnitude<<4);
    return value|((bits<<8)&0x80008000u);
}
template<int style>
__device__ __forceinline__ uint4 expand8(uint2 data){
    return make_uint4(pair8<style>(__byte_perm(data.x,0,0x4140)),
       pair8<style>(__byte_perm(data.x,0,0x4342)),
       pair8<style>(__byte_perm(data.y,0,0x4140)),
       pair8<style>(__byte_perm(data.y,0,0x4342)));
}
template<int Style>
__global__ void restore8(const uint2* in,U* dst,int valid){
    int q=blockIdx.x*blockDim.x+threadIdx.x,packet=q>>5,lane=q&31;
    int k=packet%320,tile=packet/320,g=lane/4,t=lane&3;
    U* row=dst+(tile*16+g)*2560+k*8+t;
    uint4 v={};
    if(tile*16<valid)v=expand8<Style>(in[q]);
    row[0]=v.x;row[20480]=v.y;row[4]=v.z;row[20484]=v.w;
}
extern "C" int recover8(const uint2*in,U*out,int n,int style,cudaStream_t s){
    if(!in||!out||(n!=16384&&n!=14592)||style<1||style>3)return -9;
    if(style==1)restore8<1><<<40960,256,0,s>>>(in,out,n);
    if(style==2)restore8<2><<<40960,256,0,s>>>(in,out,n);
    if(style==3)restore8<3><<<40960,256,0,s>>>(in,out,n);
    return int(cudaPeekAtLastError());
}
template<int Style,int Unroll>
__global__ __launch_bounds__(32)
void proposal8(const U* __restrict__ x,const Packet* __restrict__ p,const uint2* __restrict__ compact,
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
extern "C" int request8(const U*x,const Packet*p,const uint2*q,BF*y,const int* gate,int m,int n,int style,cudaStream_t s){
    if(!x||!p||!q||!y||!gate||m!=7||(n!=16384&&n!=14592)||style<1||style>3)return -14;
    if(style==1)proposal8<1,16><<<1024,32,0,s>>>(x,p,q,y,m,n,gate);
    if(style==2)proposal8<2,16><<<1024,32,0,s>>>(x,p,q,y,m,n,gate);
    if(style==3)proposal8<3,16><<<1024,32,0,s>>>(x,p,q,y,m,n,gate);
    return int(cudaPeekAtLastError());
}
