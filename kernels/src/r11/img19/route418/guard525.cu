#include <cstring>
#include <cstdlib>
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
int main(int argc,char** argv){
    assert(argc==1||(argc==2&&!strcmp(argv[1],"short")));
    assert(getenv("SM89_525")&&!strcmp(getenv("SM89_525"),"yes"));
    cudaDeviceProp info{};TRY(cudaGetDeviceProperties(&info,0));
    size_t money,all;TRY(cudaMemGetInfo(&money,&all));
    assert(money>(3300ull<<20)&&info.major==8&&info.minor==9);
    int ndev=0;TRY(cudaGetDeviceCount(&ndev));assert(ndev==1);
    auto lib=dlopen("../route310/libmixed328.so",RTLD_NOW|RTLD_LOCAL);assert(lib);
    auto f=reinterpret_cast<Fn>(dlsym(lib,"global328"));assert(f);
    auto second=dlopen("./libmixed525.so",RTLD_NOW|RTLD_LOCAL);assert(second);
    auto extra=reinterpret_cast<Fn>(dlsym(second,"global525"));assert(extra);
    int count=0;
    long long compared=0;
    for(int h:{8,32})for(int which=0;which<(argc==1?5:1);which++){
        const int sr=528,gr=h==32?288:304,pg=h==8?64:128;
        int tokens=33+which*4,off=3,n=tokens+5,sp=sr*32+128,gp=gr*pg+64;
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
        TRY(f(q,s,g,si,gi,sk,lz,ps,cs,o,stride,512,128,512,sn,gn,sp,sr,gp,gr,1,n,pg,tokens,h,off,10,.05f,nullptr));
        TRY(cudaDeviceSynchronize());
        size_t sz=size_t(n)*h*512*2;
        size_t ln=tokens*h*4;
        std::vector<unsigned char> ref(sz+ln),got(sz+ln);
        auto collect=[&](unsigned char*dst){
            if(cudaMemcpy(dst,o,sz,cudaMemcpyDeviceToHost))return 1;
            if(cudaMemcpy(dst+sz,lz,ln,cudaMemcpyDeviceToHost))return 2;
            return 0;
        };
        assert(collect(ref.data())==0);
        for(int mode=0;mode<12;mode++){
            if(argc!=1 && mode!=0&&mode!=4&&mode!=8&&mode!=11)continue;
            TRY(cudaMemset(o,0xb1,sz));TRY(cudaMemset(lz,0,ln));
            TRY(extra(q,s,g,si,gi,sk,lz,ps,cs,o,stride,512,128,512,sn,gn,sp,sr,gp,gr,1,n,pg,tokens,h,off,mode,.05f,nullptr));
            TRY(cudaDeviceSynchronize());
            assert(collect(got.data())==0);
            if(got!=ref){
                fprintf(stderr,"difference h%d case%d mode%d\n",h,which,mode);return 73;
            }
            compared+=sz+ln;
        }
        for(V p:{q,s,g,si,gi,sk,lz,ps,cs,o})TRY(cudaFree(p));
        count++;
        printf("checked525 %d %lld\n",count,compared);
    }
    TRY(cudaDeviceSynchronize());
    printf("verified328 %d shapes\n",count);
    return 0;
}
