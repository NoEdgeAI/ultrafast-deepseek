#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>
#include <tuple>
#include <ctime>
#include <cstdint>
#include <set>
using namespace std;
#define C(x) do{cudaError_t rc_=(x);if(rc_){fprintf(stderr,"CUDA line=%d %s\n",__LINE__,cudaGetErrorString(rc_));exit(2);}}while(0)
#define B(x) do{int rc_=(int)(x);if(rc_){fprintf(stderr,"Lt line=%d error=%d\n",__LINE__,rc_);exit(3);}}while(0)
template<bool FP8,int Chains>
__global__ void peak(float* out, unsigned a, int its){
  float4 sum[Chains]={};
  for(int iter=0;iter<its;iter++){
    #pragma unroll
    for(int i=0;i<Chains;i++){
#define MMA(OP) asm volatile("mma.sync.aligned." OP " {%0,%1,%2,%3}, {%4,%4,%4,%4}, {%4,%4}, {%0,%1,%2,%3};" : "+f"(sum[i].x),"+f"(sum[i].y),"+f"(sum[i].z),"+f"(sum[i].w) : "r"(a));
      if constexpr(FP8) { MMA("m16n8k32.row.col.f32.e4m3.e4m3.f32") }
      else { MMA("m16n8k16.row.col.f32.bf16.bf16.f32") }
#undef MMA
    }
  }
  float v=0;
  #pragma unroll
  for(int i=0;i<Chains;i++)v+=sum[i].x+sum[i].y+sum[i].z+sum[i].w;
  out[threadIdx.x+blockDim.x*blockIdx.x]=v;
}
template<typename F> double measure(F op,int loops,int repeat){
  cudaEvent_t st,ed;C(cudaEventCreate(&st));C(cudaEventCreate(&ed));
  vector<float> samples;
  for(int i=0;i<repeat;i++){
    C(cudaEventRecord(st));
    for(int j=0;j<loops;j++)op();
    C(cudaEventRecord(ed));C(cudaEventSynchronize(ed));float ms;C(cudaEventElapsedTime(&ms,st,ed));samples.push_back(ms/loops);
  }
  C(cudaEventDestroy(st));C(cudaEventDestroy(ed));
  sort(samples.begin(),samples.end());return samples[samples.size()/2];
}
template<bool F,int N> void issue(float* out,int grid,int threads){
  constexpr int K=F?32:16;
  int it=F?512:4096;
  auto launch=[&](){peak<F,N><<<grid,threads>>>(out,F?0x38383838U:0x3f803f80U,it);};
  launch();C(cudaGetLastError());C(cudaDeviceSynchronize());
  auto ms=measure(launch,F?38:5,9);
  vector<float> data(grid*threads);C(cudaMemcpy(data.data(),out,data.size()*4,cudaMemcpyDeviceToHost));
  for(float f:data)if(f!=float(K*N*4*it)){fprintf(stderr,"MMA check failed observed %f expected %f\n",f,float(K*N*4*it));exit(5);}
  double flops=double(grid)*threads/32*it*N*2*16*8*K;
  printf("issue,%s,%d,%d,%d,%.6f,%.3f,%ld\n",F?"FP8":"BF16",grid,threads,N,ms,flops/ms/1e9,time(nullptr));fflush(stdout);
}
int get(const cublasLtMatmulAlgo_t &a,cublasLtMatmulAlgoConfigAttributes_t attr){
   int res=-1;size_t written=0;
   if(cublasLtMatmulAlgoConfigGetAttribute(&a,attr,&res,sizeof(res),&written)!=CUBLAS_STATUS_SUCCESS)return -1;
   return res;
}
__global__ void fill2(unsigned* ptr,int cnt,unsigned x){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j<cnt)ptr[j]=x;
}
struct Bench {
 cublasLtHandle_t handle;void *a,*b,*c,*workspace; float *one;size_t worksize=64ULL<<20;
 Bench(){B(cublasLtCreate(&handle)); C(cudaMalloc(&a,256ULL<<20));C(cudaMalloc(&b,256ULL<<20)); C(cudaMalloc(&c,256ULL<<20));C(cudaMalloc(&one,4));C(cudaMalloc(&workspace,worksize));float single=1.f;C(cudaMemcpy(one,&single,4,cudaMemcpyHostToDevice));}
 void run(int m,int n,int k,bool fp8,int count){
   auto type=fp8?CUDA_R_8F_E4M3:CUDA_R_16BF;
   cublasLtMatmulDesc_t op;
   cublasLtMatrixLayout_t A,Bm,Cm;
   cublasLtMatmulPreference_t pref;
   B(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
   cublasOperation_t trans=CUBLAS_OP_T;
   B(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
   if(fp8){
     int8_t fast=0;
     B(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_FAST_ACCUM,&fast,sizeof(fast)));
     B(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&one,sizeof(one)));
     B(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&one,sizeof(one)));
   }
   B(cublasLtMatrixLayoutCreate(&A,type,k,n,k));
   B(cublasLtMatrixLayoutCreate(&Bm,type,k,m,k));
   B(cublasLtMatrixLayoutCreate(&Cm,CUDA_R_16BF,n,m,n));
   B(cublasLtMatmulPreferenceCreate(&pref));
   B(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&worksize,sizeof(worksize)));
   int elems=fp8?4:2;
   for(auto shape:{pair<void*,int>(a,k*n),{b,k*m}}) {
       int cnt=shape.second/elems;
       if(cnt*4>int(256<<20))abort();
       fill2<<<(cnt+255)/256,256>>>((unsigned*)shape.first,cnt,fp8?0x38383838U:0x3f803f80U);
   }
   C(cudaDeviceSynchronize());
   vector<cublasLtMatmulHeuristicResult_t> algs(count);int found=0;
   B(cublasLtMatmulAlgoGetHeuristic(handle,op,A,Bm,Cm,Cm,pref,count,algs.data(),&found));
#ifdef SCAN_LT
   algs.resize(found);
   const int limit=512;
   int ids[limit],ni=0;
   B(cublasLtMatmulAlgoGetIds(handle,CUBLAS_COMPUTE_32F,CUDA_R_32F,type,type,CUDA_R_16BF,CUDA_R_16BF,limit,ids,&ni));
   set<tuple<int,int,int>> trial;
   for(int i=0;i<ni;i++){
      cublasLtMatmulAlgo_t base;
      if(cublasLtMatmulAlgoInit(handle,CUBLAS_COMPUTE_32F,CUDA_R_32F,type,type,CUDA_R_16BF,CUDA_R_16BF,ids[i],&base)!=CUBLAS_STATUS_SUCCESS)continue;
      auto cap=[&](cublasLtMatmulAlgoCapAttributes_t attr){
        size_t sz=0;
        auto r=cublasLtMatmulAlgoCapGetAttribute(&base,attr,nullptr,0,&sz);
        vector<int> v(sz/4);
        if(!sz||r!=CUBLAS_STATUS_SUCCESS||cublasLtMatmulAlgoCapGetAttribute(&base,attr,v.data(),sz,&sz)!=CUBLAS_STATUS_SUCCESS)v={0};
        return v;
      };
      auto tiles=cap(CUBLASLT_ALGO_CAP_TILE_IDS),stages=cap(CUBLASLT_ALGO_CAP_STAGES_IDS);
      for(auto tile:tiles)for(auto stage:stages){
        if(!trial.emplace(ids[i],tile,stage).second)continue;
        auto algo=base;
        auto change=[&](cublasLtMatmulAlgoConfigAttributes_t attr,int param){return cublasLtMatmulAlgoConfigSetAttribute(&algo,attr,&param,sizeof(param))==CUBLAS_STATUS_SUCCESS;};
        if(tile&&!change(CUBLASLT_ALGO_CONFIG_TILE_ID,tile))continue;
        if(stage&&!change(CUBLASLT_ALGO_CONFIG_STAGES_ID,stage))continue;
        cublasLtMatmulHeuristicResult_t acheck{};
        if(cublasLtMatmulAlgoCheck(handle,op,A,Bm,Cm,Cm,&algo,&acheck)!=CUBLAS_STATUS_SUCCESS||
            acheck.state!=CUBLAS_STATUS_SUCCESS||acheck.workspaceSize>worksize)continue;
        acheck.algo=algo;
        algs.push_back(acheck);
      }
   }
   fprintf(stderr,"scan %d x %d x %d n_id=%d heuristic=%d configs=%lu valid=%lu\n",m,n,k,ni,found,trial.size(),algs.size());
   found=algs.size();
#endif
   float alpha=1.f,beta=0.f;
   vector<pair<double,int>> times;
   for(int i=0;i<found;i++){
      auto &ret=algs[i];
      if(ret.state!=CUBLAS_STATUS_SUCCESS)continue;
      auto launch=[&](){return cublasLtMatmul(handle,op,&alpha,a,A,b,Bm,&beta,c,Cm,c,Cm,&ret.algo,workspace,worksize,0);};
      if(launch()!=CUBLAS_STATUS_SUCCESS)continue;
      C(cudaDeviceSynchronize());
      uint16_t y=0;C(cudaMemcpy(&y,(char*)c+2ULL*(m*n-1),2,cudaMemcpyDeviceToHost));
      uint32_t w=uint32_t(y)<<16;float val;memcpy(&val,&w,4);
      if(fabsf(val-k)>k*.006)continue;
      int repeat=(m<=16?15:m==8192?2:4);
      auto ms=measure(launch,repeat,5);
      times.emplace_back(ms,i);
   }
   if(!times.empty()){
       int first=times.front().second;double def=times.front().first;sort(times.begin(),times.end());
       double factor=2.*m*n*k/1.e9;
       auto now=time(nullptr);int ix=0;
       for(auto t:times){
           auto&alg=algs[t.second].algo;
           printf("gemm,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.6f,%.3f,%.3f,%ld\n",fp8?"FP8":"BF16",m,n,k,(int)times.size(),ix++,t.second==first,
           get(alg,CUBLASLT_ALGO_CONFIG_ID),get(alg,CUBLASLT_ALGO_CONFIG_TILE_ID),get(alg,CUBLASLT_ALGO_CONFIG_STAGES_ID),
           get(alg,CUBLASLT_ALGO_CONFIG_SPLITK_NUM),t.first,factor/t.first,factor/def,now);
       }
       fflush(stdout);
   }else{printf("unavailable,%s,%d,%d,%d\n",fp8?"FP8":"BF16",m,n,k);fflush(stdout);}
   cublasLtMatmulPreferenceDestroy(pref);cublasLtMatrixLayoutDestroy(A);cublasLtMatrixLayoutDestroy(Bm);cublasLtMatrixLayoutDestroy(Cm);cublasLtMatmulDescDestroy(op);
 }
};
int main(int argc,char**argv){
 cudaDeviceProp prop;C(cudaGetDeviceProperties(&prop,0));C(cudaSetDevice(0));
 int sms=prop.multiProcessorCount;
 printf("gpu,%s,%d,%d,%d,%ld\n",prop.name,prop.major,prop.minor,sms,time(nullptr));
 float *out;C(cudaMalloc(&out,sms*8*256*4));
 for(int q=0;q<240;q++)peak<false,8><<<sms*8,128>>>(out,0x3f803f80U,1024);
 C(cudaDeviceSynchronize());
 for(int t: {128,256})for(int mult: {4,8}){
  int blocks=mult*sms;
  issue<false,4>(out,blocks,t);issue<false,8>(out,blocks,t);issue<false,12>(out,blocks,t);issue<false,16>(out,blocks,t);
  issue<true,4>(out,blocks,t);issue<true,8>(out,blocks,t);issue<true,12>(out,blocks,t);issue<true,16>(out,blocks,t);
 }
 C(cudaFree(out));
 Bench run;
#ifdef SCAN_LT
 for(bool f:{false,true}){
    run.run(8192,8192,8192,f,64);
    run.run(4096,4096,4096,f,64);
    for(auto shape:vector<pair<int,int>>{{1792,5120},{5120,4096},{16384,1280},{3200,6144},{12800,6144}})run.run(4096,shape.first,shape.second,f,32);
 }
#else
 for(bool f:{false,true}){
    run.run(4096,4096,4096,f,64);run.run(8192,8192,8192,f,64);
    for(int m:{2048,4096,8192}){
        for(auto shape: vector<pair<int,int>>{{1792,5120},{4096,1280},{16384,1280},{5120,1024},{5120,4096},{3200,6144},{12800,6144},{640,5120},{2304,5120},{5120,320},{5120,1152}})run.run(m,shape.first,shape.second,f,32);
    }
    for(int m:{4,6,8,10,12,16})run.run(m,16160,5120,f,24);
 }
#endif
}
