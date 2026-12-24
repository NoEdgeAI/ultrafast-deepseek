// Eager one-sequence text prefill metadata. No writes to KV storage.
#include <cuda_runtime.h>
#include <stdint.h>
#include <climits>
template<class I>
__global__ void prefill294(const I *slot,const int *bounds,const int *seq,const int *table,
    int *request,bool *live,int *where,int *length,int *gather,
    int n,int width,int block,int cap){
    int i=blockIdx.x;
    if(i>=n)return;
    int first=bounds[0], count=bounds[1]-first,last=seq[0];
    int prior=last-count;
    bool valid=slot[i]>=0;
    int stop=prior+i-first+1,left=max(0,stop-width);
    if(threadIdx.x==0){
        request[i]=0;
        live[i]=valid;
        length[i]=valid?stop-left:0;
        if(!i)gather[0]=count+min(prior,width-1);
    }
    for(int c=threadIdx.x;c<width;c+=blockDim.x){
        int pos=left+c,index=-1;
        if(valid&&pos<stop&&uint32_t(pos/block)<uint32_t(cap)){
            int page=table[pos/block];
            index=int(uint32_t(page)*uint32_t(block)+uint32_t(pos%block));
        }
        where[i*width+c]=index;
    }
}
extern "C" int swa294(void*slot,int*query,int*seq,int*table,int*req,bool*live,int*idx,int*len,int*gather,
                     int n,int width,int bs,int cap,int bytes,cudaStream_t st){
    if(!slot||!query||!seq||!table||!req||!live||!idx||!len||!gather||n<128||n>4096||
        width<=0||width>4096||bs<=0||bs>4096||cap<1||cap>1048576||
        (bytes!=4&&bytes!=8)||(uintptr_t(slot)%bytes))return -1;
    int nt=width>128?256:128;
    if(bytes==4)prefill294<<<n,nt,0,st>>>((int*)slot,query,seq,table,req,live,idx,len,gather,n,width,bs,cap);
    else prefill294<<<n,nt,0,st>>>((int64_t*)slot,query,seq,table,req,live,idx,len,gather,n,width,bs,cap);
    return int(cudaPeekAtLastError());
}
