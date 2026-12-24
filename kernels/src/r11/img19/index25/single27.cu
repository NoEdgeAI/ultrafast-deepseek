// Single contiguous request only. Keep original 128 causal slots and 192
// DSpark indices, pad invalid rows and clear the entire unused length tail.
#include <cuda_runtime.h>
#include <cstdint>
template<class S, int W>
__global__ void single27(const int *__restrict__ cu,const int *__restrict__ seq,
       const int *__restrict__ table,const S *__restrict__ mapping,
       int *requests,unsigned char *__restrict__ valid,int *__restrict__ columns,
       int *__restrict__ length,int n,int capacity,int page,int count,int k){
    int row=blockIdx.x,t=threadIdx.x;
    if(row>=n){
        int off=n+(row-n)*256+t;
        if(off<capacity)length[off]=0;
        return;
    }
    if(t>=W)return;
    bool present=mapping[row]>=0;
    int first=cu[0],end=cu[1],prefix=seq[0]-(end-first);
    int until=(W==128)?(prefix+row-first+1):seq[0];
    int start=max((W==128?until:prefix)-128,0);
    int size=present?until-start:0;
    if constexpr(W==192){
        if(k>=4 && k<=6 && row<k && first==0 && end==7 && size>=7 && size<=135)
            size-=7-k;
    }
    int col=-1;
    if(t<size){
        int p=start+t;
        int ix=p/page;
        if(unsigned(ix)<unsigned(count)){
            int base=table[ix];
            col=base*page+(p-ix*page);
        }
    }
    columns[row*W+t]=col;
    if(t==0){
        length[row]=size;
        if(requests)requests[row]=0;
        valid[row]=(unsigned char)present;
    }
}
extern "C" int drive27(const int *cu,const int *seq,const int *table,const void *mapping,
         int *requests,unsigned char *valid,int *columns,int *length,
         int n,int cap,int page,int count,int k,int width,int bytes,cudaStream_t stream){
    if(!cu||!seq||!table||!mapping||!valid||!columns||!length||n<1||n>8||cap<n||
       cap>65536||page<1||page>1024||count<1||count>1048576||
       (k!=0&&k!=4&&k!=5&&k!=6)||(width!=128&&width!=192)||
       (bytes!=4&&bytes!=8)||((uintptr_t(mapping))%bytes)!=0)return -1;
    int blocks=n+(cap-n+255)/256;
    #define KERNEL(T,W) single27<T,W><<<blocks,256,0,stream>>>(cu,seq,table,(const T*)mapping,requests,valid,columns,length,n,cap,page,count,k)
    if(width==128){
        if(bytes==4)KERNEL(int,128);else KERNEL(int64_t,128);
    }else{
        if(bytes==4)KERNEL(int,192);else KERNEL(int64_t,192);
    }
    #undef KERNEL
    return int(cudaPeekAtLastError());
}
