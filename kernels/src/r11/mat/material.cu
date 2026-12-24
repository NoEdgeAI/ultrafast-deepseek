#include <stdint.h>
// Add only the inverse packed view and diagnostics to the tested projection.
#include "combo.cu"
namespace mat14 {
__global__ void row_major(const uint2* __restrict__ w,const uint8_t* __restrict__ scales,
                          unsigned* __restrict__ out){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    int lane=t&31,g=lane>>2,c=lane&3;
    int tile=t/(256*32),k=(t>>5)&255;
    unsigned scale=(112u+unsigned(scales[(tile>>1)*128+(k>>1)]))*0x00800080u;
    uint4 a=restore4(w[t],scale);
    int b=(tile*16+g)*2048+k*8+c;
    out[b]=a.x;out[b+8*2048]=a.y;
    out[b+4]=a.z;out[b+8*2048+4]=a.w;
}
__global__ void take(const int*flag,uint4*dst,const uint4*x,const uint4*y,int row,int nx,int ny){
    if(!*flag)return;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int stride=gridDim.x*blockDim.x;
    if(!i)dst[0]=make_uint4(row,nx,ny,1);
    for(int j=i;j<nx;j+=stride)dst[1+j]=x[j];
    for(int j=i;j<ny;j+=stride)dst[1+5120+j]=y[j];
}
}
extern "C" int expand14(const uint2*w,const uint8_t*s,unsigned*out,cudaStream_t st){
    if(!w||!s||!out)return -2;
    mat14::row_major<<<4096,128,0,st>>>(w,s,out);
    return int(cudaPeekAtLastError());
}
extern "C" int snap14(const int*flag,uint4*dst,const uint4*x,const uint4*y,int m,int k,cudaStream_t st){
    if(!flag||!dst||!x||!y||m<4||m>8||(k!=4096&&k!=5120))return -7;
    int nx=m*k/8;
    int ny=m*(k==4096?128:96);
    mat14::take<<<8,128,0,st>>>(flag,dst,x,y,m,nx,ny);
    return int(cudaPeekAtLastError());
}
