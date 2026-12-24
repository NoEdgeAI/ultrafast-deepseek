// Optional on-host transfer test. All tensors and mappings are test-owned.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cassert>
#include <sys/mman.h>
#include <numeric>
using namespace std;
#define CK(c) do{auto e=(c);if(e!=cudaSuccess){fprintf(stderr,"%d line %d: %s\n",__LINE__,(int)e,cudaGetErrorString(e));return 12;}}while(0)
constexpr size_t R=4090,A=R*40960u,M=R*16,H=R*768u*2u,K=R*(512*4+144+1),X=A+M,Q=X+8*H+K;
using Byte=unsigned char;
using clocktype=chrono::steady_clock;
double now(){return chrono::duration<double,milli>(clocktype::now().time_since_epoch()).count();}
static size_t alignp(size_t n){return ((n+4095)/4096)*4096;}
static uint8_t value(int r,unsigned j,int phase){return ((j*127u)^(j>>11)^(r*31u)^(51u+phase*73))&255u;}
__global__ void pattern(Byte* p,size_t n,int r,int phase) {
 for(unsigned j=blockIdx.x*blockDim.x+threadIdx.x;j<n;j+=gridDim.x*blockDim.x)
     p[j]=((j*127u)^(j>>11)^(r*31u)^(51u+phase*73))&255u;
}
struct Plan {int id;int spans[8];};
Plan plans[]={{0,{1}},{1,{2,1}},{2,{2,1,1,1}},{3,{2,1,1,1,1,1,2,1}},
              {4,{1,1,1,1,1,1,1,1}},{5,{2,1,0,0,0,0,2,1}},{6,{0,1,1,1,1,1,2,1}}};
int main(){
 int total=0; CK(cudaGetDeviceCount(&total));
 assert(total==10||total==1);
 size_t need=alignp(Q);
 Byte *buffer=(Byte*)mmap(nullptr,need,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
 assert(buffer!=MAP_FAILED);
 memset(buffer,0,need);
 cudaStream_t streams[10];Byte* gpu[10]={};
 CK(cudaSetDevice(0));
 CK(cudaHostRegister(buffer,need,cudaHostRegisterPortable));
 size_t least=1ull<<39;
 for(int i=0;i<total;i++){
    CK(cudaSetDevice(i));CK(cudaStreamCreateWithFlags(&streams[i],cudaStreamNonBlocking));
    size_t n=i==0?X+H+K:i<8?A/2+H:Q;
    size_t free,mem;CK(cudaMemGetInfo(&free,&mem));
    if(free<n+(320ull<<20))return 9;
    CK(cudaMalloc(&gpu[i],n));
    pattern<<<2048,256,0,streams[i]>>>(gpu[i],n,i,1);CK(cudaGetLastError());CK(cudaStreamSynchronize(streams[i]));
    CK(cudaMemGetInfo(&free,&mem));least=min(least,free);
 }
 printf("minfree %zu\n",least>>20);fflush(stdout);
 if(total==1){CK(cudaHostUnregister(buffer));return 0;}
 vector<Byte> ref(Q),target(Q);
 for(int mode=0;mode<2;mode++){
    const size_t count=mode?Q:X;
    for(auto &p:plans){
        int denom=accumulate(p.spans,p.spans+8,0),sum=0;
        size_t from[8],qty[8],cursor=0;
        int phase=100*mode+p.id;
        for(int r=0;r<8;r++){
            from[r]=cursor;
            sum+=p.spans[r];cursor=40960*(R*sum/denom);
            qty[r]=cursor-from[r];assert(qty[r]<=(r?A/2:A));
            CK(cudaSetDevice(r));size_t totalbytes=qty[r]+(!r?M:0)+(mode?(H+(!r?K:0)):0);
            if(totalbytes)pattern<<<2048,256,0,streams[r]>>>(gpu[r],totalbytes,r,phase);
            CK(cudaGetLastError());CK(cudaStreamSynchronize(streams[r]));
            size_t start=qty[r];
            for(size_t v=0;v<qty[r];v++)ref[from[r]+v]=value(r,v,phase);
            if(r==0){for(size_t v=0;v<M;v++)ref[A+v]=value(r,start+v,phase);start+=M;}
            if(mode){
                for(size_t v=0;v<H;v++)ref[X+r*H+v]=value(r,start+v,phase);
                if(r==0)for(size_t v=0;v<K;v++)ref[X+8*H+v]=value(r,start+H+v,phase);
            }
        }
        assert(cursor==A);
        vector<double> save,rx;
        memset(buffer,phase+1,count);
        for(int step=-3;step<17;step++){
            double t=now();
            for(int r=0;r<8;r++){
                if(!mode&&!qty[r]&&r)continue;
                CK(cudaSetDevice(r));
                if(qty[r])CK(cudaMemcpyAsync(buffer+from[r],gpu[r],qty[r],cudaMemcpyDeviceToHost,streams[r]));
                size_t start=qty[r];
                if(!r){CK(cudaMemcpyAsync(buffer+A,gpu[r]+start,M,cudaMemcpyDeviceToHost,streams[r]));start+=M;}
                if(mode){
                    CK(cudaMemcpyAsync(buffer+X+H*r,gpu[r]+start,H,cudaMemcpyDeviceToHost,streams[r]));
                    if(!r)CK(cudaMemcpyAsync(buffer+X+8*H,gpu[r]+start+H,K,cudaMemcpyDeviceToHost,streams[r]));
                }
            }
            for(int r=0;r<8;r++){CK(cudaSetDevice(r));CK(cudaStreamSynchronize(streams[r]));}
            double l=now();
            for(int r=8;r<10;r++){
                CK(cudaSetDevice(r));
                CK(cudaMemcpyAsync(gpu[r],buffer,X,cudaMemcpyHostToDevice,streams[r]));
                if(mode)CK(cudaMemcpyAsync(gpu[r]+X,buffer+X,Q-X,cudaMemcpyHostToDevice,streams[r]));
            }
            for(int r=8;r<10;r++){CK(cudaSetDevice(r));CK(cudaStreamSynchronize(streams[r]));}
            double w=now();
            if(step>=0){save.push_back(l-t);rx.push_back(w-l);}
        }
        // Two full receiver checks and the sender check are outside timing.
        if(memcmp(ref.data(),buffer,count)){fprintf(stderr,"host mismatch\n");return 16;}
        for(int r=8;r<10;r++){
            CK(cudaSetDevice(r));CK(cudaMemcpy(target.data(),gpu[r],count,cudaMemcpyDeviceToHost));
            if(memcmp(ref.data(),target.data(),count)){fprintf(stderr,"receiver mismatch\n");return 17;}
        }
        printf("checked %d %d %zu",mode,p.id,3*count);
        for(size_t j=0;j<save.size();j++)printf(" %.5f %.5f",save[j],rx[j]);
        printf("\n");fflush(stdout);
    }
 }
 for(int r=0;r<total;r++){CK(cudaSetDevice(r));CK(cudaFree(gpu[r]));CK(cudaStreamDestroy(streams[r]));}
 CK(cudaSetDevice(0));CK(cudaHostUnregister(buffer));munmap(buffer,need);
 printf("done307\n");return 0;
}
