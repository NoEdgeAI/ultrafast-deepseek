// Test layers, tied logits, disabled state, 2..8 rows, both hint shapes.
// Private process, deterministic CPU comparison. No service shared memory.
#include <cuda_runtime.h>
#include <array>
#include <algorithm>
#include <numeric>
#include <vector>
#include <random>
#include <cstdio>
#include <cassert>
#include <dlfcn.h>
#include "map26.cuh"
#define REQUIRE24(call) do{int e=(int)(call);if(e){std::fprintf(stderr,"error=%d line=%d\n",e,__LINE__);return 3;}}while(0)
using Launch24=int(*)(const int*,int*,int*,int*,const void*,void*,int,int,cudaStream_t,const RouteBook18*,const Prior24*,int);
int main(){
  int n=0; REQUIRE24(cudaGetDeviceCount(&n));assert(n==1);REQUIRE24(cudaSetDevice(0));
  auto h=dlopen("./libhistory26.so",RTLD_NOW|RTLD_LOCAL);assert(h);
  auto f=(Launch24)dlsym(h,"cross26");assert(f);
  int index=0;
  std::vector<int*> b;
  for(int size:{384,8,384,1,48,384,48,1,20480,20480,384*128,384,384,384,8,1}){
      int*x=nullptr;REQUIRE24(cudaMalloc(&x,size*4));REQUIRE24(cudaMemset(x,0,size*4));b.push_back(x);
  }
  std::mt19937 gen(277183);
  std::array<int,384> off,prior,history,prev,newp,order;
  std::array<int,8> orig={1,2,3,4,5,6,7,8};
  std::vector<unsigned> row(384*128);
  for(int trial=0;trial<2;trial++){
    for(unsigned&z:row)z=trial?(gen()&0x3fffffffu):((512u<<20)|(512u<<10)|512u);
    REQUIRE24(cudaMemcpy(b[10],row.data(),row.size()*4,cudaMemcpyHostToDevice));
    for(int j=0;j<384;j++){
        off[j]=trial?int(gen()%501)-250:0;
        prior[j]=trial?gen()%28:0;
        prev[j]=trial?gen()%72:0;
        newp[j]=trial?gen()%42:0;
    }
    REQUIRE24(cudaMemcpy(b[2],prior.data(),384*4,cudaMemcpyHostToDevice));
    REQUIRE24(cudaMemcpy(b[11],off.data(),384*4,cudaMemcpyHostToDevice));
    REQUIRE24(cudaMemcpy(b[12],prev.data(),384*4,cudaMemcpyHostToDevice));
    REQUIRE24(cudaMemcpy(b[13],newp.data(),384*4,cudaMemcpyHostToDevice));
    for(int m=2;m<=8;m++)for(int split=1;split<=2;split++)for(int arm=0;arm<5;arm++){
        int ok=arm!=0,enabled=arm!=1;
        int first=arm==2,last=arm==4;
        int id[48]={};
        for(int j=0;j<m*6;j++)id[j]=trial?int(gen()%384):(j%6*59+27)%384;
        for(int&x:history)x=gen()%144;
        REQUIRE24(cudaMemcpy(b[0],history.data(),384*4,cudaMemcpyHostToDevice));
        REQUIRE24(cudaMemcpy(b[1],orig.data(),32,cudaMemcpyHostToDevice));
        REQUIRE24(cudaMemcpy(b[3],&ok,4,cudaMemcpyHostToDevice));
        REQUIRE24(cudaMemcpy(b[4],id,m*6*4,cudaMemcpyHostToDevice));
        REQUIRE24(cudaMemcpy(b[14],orig.data(),32,cudaMemcpyHostToDevice));
        REQUIRE24(cudaMemcpy(b[15],&enabled,4,cudaMemcpyHostToDevice));
        RouteBook18 freq{b[0],b[1],b[2],b[3],2,3};
        Prior24 change{(unsigned*)b[10],b[11],b[12],b[13],b[14],b[15],first,last};
        REQUIRE24(f(b[4],b[5],b[6],b[7],b[8],b[9],m,256,nullptr,&freq,&change,split));
        REQUIRE24(cudaDeviceSynchronize());
        if(ok){
          for(int&x:history)x=x*2>>2;
          for(int j=0;j<m*6;j++)history[id[j]]+=8;
        }
        std::array<int,384> real;
        REQUIRE24(cudaMemcpy(real.data(),b[0],384*4,cudaMemcpyDeviceToHost));assert(real==history);
        for(int side=0;side<2;side++){
            std::array<int,8> actual,want=orig;
            REQUIRE24(cudaMemcpy(actual.data(),b[side?14:1],32,cudaMemcpyDeviceToHost));
            if(ok&&(side?enabled&&!last:(!enabled||first))){
                std::array<int,384> score;
                for(int j=0;j<384;j++){
                    score[j]=history[j]*3+prior[j];
                    if(side){
                        score[j]=(prev[j]*3+newp[j])*8+off[j]*m;
                        for(int k=0;k<m*6;k++)
                            score[j]+=int((row[id[k]*128+(j&127)]>>(10*(j/128)))&1023)-512;
                    }
                }
                std::iota(order.begin(),order.end(),0);
                std::stable_sort(order.begin(),order.end(),[&](int a,int b){return score[a]>score[b];});
                for(int k=0;k<8;k++)want[k]=order[k];
            }
            assert(want==actual);
        }
        index++;
    }
  }
  using Prime=int(*)(const void*,const void*,const int*,const int*,int,int,int,int,int,cudaStream_t);
  auto feed=(Prime)dlsym(h,"ahead25");assert(feed);
  void* up;void* down;
  REQUIRE24(cudaMalloc(&up,384ull*1638400));
  REQUIRE24(cudaMalloc(&down,384ull*819200));
  REQUIRE24(cudaMemset(up,10,384ull*1638400));
  REQUIRE24(cudaMemset(down,13,384ull*819200));
  int inv[8]={1,3,27,124,0,383,-1,384};int positive=1;
  REQUIRE24(cudaMemcpy(b[3],&positive,4,cudaMemcpyHostToDevice));
  REQUIRE24(cudaMemcpy(b[1],inv,32,cudaMemcpyHostToDevice));
  for(int mode:{0,1,2})for(int cut:{4,5})for(int width:{8,32,112}){
      REQUIRE24(feed(up,down,b[1],b[3],1,cut,8-cut,mode,width,nullptr));
      REQUIRE24(cudaDeviceSynchronize());
  }
  assert(feed(up,down,b[1],b[3],1,5,4,1,32,nullptr)!=0);
  int after[8];REQUIRE24(cudaMemcpy(after,b[1],32,cudaMemcpyDeviceToHost));
  for(int i=0;i<8;i++)assert(after[i]==inv[i]);
  REQUIRE24(cudaFree(up));REQUIRE24(cudaFree(down));
  for(auto d:b)REQUIRE24(cudaFree(d));
  std::printf("verified %d inputs both schedules and 384 counters with two rankings\n",index);
}
