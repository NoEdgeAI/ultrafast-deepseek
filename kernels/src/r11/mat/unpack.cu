#include "unpack.cuh"
__global__ void decode_map(const uint2*src,const unsigned char*scales,uint4*dst,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)dst[i]=restore4(src[i],(112+int(scales[i]))*0x00800080u);
}
extern "C" int prove(const uint2*src,const unsigned char*scales,uint4*dst,int n,cudaStream_t st){
    if(!src||!scales||!dst||n<=0||n>64000000)return -1;
    decode_map<<<(n+255)/256,256,0,st>>>(src,scales,dst,n);
    return int(cudaPeekAtLastError());
}
