// Calendar-free GPU nanoseconds within one replay. No request contents.
#include <cuda_runtime.h>
__global__ void timer(unsigned long long *d){
    unsigned long long a;
    asm volatile("mov.u64 %0, %%globaltimer;":"=l"(a));
    d[0]=a;
}
extern "C" int marker(void *buf,int i,cudaStream_t s){
    if(!buf||i<0||i>=128)return -1;
    timer<<<1,1,0,s>>>((unsigned long long*)buf+i);
    return int(cudaPeekAtLastError());
}
