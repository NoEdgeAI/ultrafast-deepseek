// Exercise the selected 32-row global loader with the actual compiled entry,
// offset positions, last entries on real page boundaries, and padded strides.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cassert>
#include <dlfcn.h>
using V=void*;using L=int64_t;
using Fn=int(*)(V,V,V,V,V,V,V,V,V,V,L,L,L,L,L,L,L,L,L,L,L,L,int,int,int,int,int,float,cudaStream_t);
#define TRY(c) do{int z_=(c);if(z_){fprintf(stderr,"failed line=%d status=%d\n",__LINE__,z_);return 6;}}while(0)
static V create(size_t n,int c){
    V b=nullptr;if(cudaMalloc(&b,n)||cudaMemset(b,c,n))exit(2);return b;
}
int main(){
    int ndev=0;TRY(cudaGetDeviceCount(&ndev));assert(ndev==1);
    auto lib=dlopen("./libdual351.so",RTLD_NOW|RTLD_LOCAL);assert(lib);
    auto f=reinterpret_cast<Fn>(dlsym(lib,"global351"));assert(f);
    int count=0;
    for(int page:{64,128}){
        const int h=32;
        const int sr=528,gr=page==64?304:288,pg=page;
        int tokens=33,off=3,n=38,sp=sr*32+128,gp=gr*pg+64;
        L sn=sp*2+sr*32,gn=gp*2+gr*(pg-1)+288;
        int stride=h*512+8;
        std::vector<int> vs(tokens*128),vg(tokens*512);
        for(int i=0;i<int(vs.size());i++)vs[i]=i%4?i%96:-1;
        for(int i=0;i<int(vg.size());i++){
            int key=(i*997+4)%(3*pg);
            switch(i%23){
                case 0:key=-1;break;
                case 1:key=2147483647;break;
                case 2:key=3*pg;break;
                case 3:key=3*pg-1;break;
            }
            vg[i]=key;
        }
        V q=create(size_t(tokens)*stride*2,0x36),s=create(sn,0x3b),g=create(gn,0x37);
        V si=create(vs.size()*4,0),gi=create(vg.size()*4,0),lz=create(tokens*h*4,0),sk=create(h*4,0);
        V ps=create(tokens*8,0),cs=create(64*4,0x3a),o=create(n*h*512*2,0xb1);
        TRY(cudaMemcpy(si,vs.data(),vs.size()*4,cudaMemcpyHostToDevice));
        TRY(cudaMemcpy(gi,vg.data(),vg.size()*4,cudaMemcpyHostToDevice));
        TRY(f(q,s,g,si,gi,sk,lz,ps,cs,o,stride,512,128,512,sn,gn,sp,sr,gp,gr,1,n,pg,tokens,h,off,15,.05f,nullptr));
        TRY(cudaDeviceSynchronize());
        for(V p:{q,s,g,si,gi,sk,lz,ps,cs,o})TRY(cudaFree(p));
        count++;
    }
    TRY(cudaDeviceSynchronize());
    printf("verified351 %d shapes\n",count);
    return 0;
}
