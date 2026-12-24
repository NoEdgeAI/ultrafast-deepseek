// Decode-only research launcher. Uses FlashInfer's public Apache-2.0 types and inverse-RoPE store.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "deepseek_v41_mixed_sparse.cuh"
namespace p102_experimental::deepseek_v41 {
using ::flashinfer::deepseek_v41::V41EpilogueParams;
using ::flashinfer::deepseek_v41::store_v41_inv_rope_pair;
}
#define flashinfer p102_experimental
#include "mixed13.cuh"
#undef flashinfer
using namespace flashinfer::deepseek_v41;
using U=long long;
#include "tile.cuh"
namespace r13 {
template<int S,int NT,bool PACK>
__global__ void combine(V41MergeParams p){
    int token=blockIdx.x,head=blockIdx.y,t=threadIdx.x;
    int start=(token*S*8+head);
    __shared__ float lse[S];
    __shared__ float weights[S];
    __shared__ float total;
    if(t<S)lse[t]=p.partial_lse[start+8*t];
    __syncthreads();
    // Intra-warp max does not reorder the FP32 sum. The denominator
    // and every numerator have the original left-to-right split order.
    if(t<32){
        float peak=lse[t%S];
        if constexpr(S>32){if(t+32<S)peak=fmaxf(peak,lse[t+32]);}
        #pragma unroll
        for(int q=16;q>0;q>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,q));
        float scale=peak>-CUDART_INF_F ? expf(lse[t%S]-peak):0.f;
        if(t<S)weights[t]=scale;
        if constexpr(S>32)if(t+32<S)weights[t+32]=peak>-CUDART_INF_F?expf(lse[t+32]-peak):0.f;
        __syncwarp();
        if(t==0){
            float z=0.f;
            #pragma unroll
            for(int k=0;k<S;k++)z+=weights[k];
            total=z;
        }
    }
    int pos=blockIdx.z*NT+t;
    int base=start*512;
    if constexpr(PACK){
        unsigned word[S];
        #pragma unroll
        for(int k=0;k<S;k++)
            word[k]=reinterpret_cast<const unsigned*>(p.partial_out+base+k*4096)[pos];
        __syncthreads();
        float l=0.f,r=0.f;
        #pragma unroll
        for(int k=0;k<S;k++){
            const float2 pair=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&word[k]));
            l+=pair.x*weights[k]; r+=pair.y*weights[k];
        }
        float denom=total;
        store_v41_inv_rope_pair(p.epilogue,token,head,2*pos,denom>0?l/denom:0.f,denom>0?r/denom:0.f);
    }else{
        bf16 values[S];
        #pragma unroll
        for(int k=0;k<S;k++)values[k]=p.partial_out[base+k*4096+pos];
        __syncthreads();
        float a=0.f;
        #pragma unroll
        for(int k=0;k<S;k++)a+=__bfloat162float(values[k])*weights[k];
        float denom=total,z=denom>0?a/denom:0.f;
        float b=__shfl_xor_sync(0xffffffffu,z,1);
        if(!(pos&1))store_v41_inv_rope_pair(p.epilogue,token,head,pos,z,b);
    }
}
template<int S>
int launch(int type,int m,V41MergeParams p,cudaStream_t st){
    #define CALL(J,T,PACKED) case J: combine<S,T,PACKED><<<dim3(m,8,(PACKED?256:512)/T),T,0,st>>>(p);break;
    switch(type){
      case 0:deepseek_v41_mixed_sparse_merge_kernel<true><<<dim3(m,8),256,0,st>>>(p);break;
      CALL(1,64,true)
      CALL(2,128,true)
      CALL(3,256,true)
      CALL(4,64,false)
      CALL(5,128,false)
      CALL(6,256,false)
      default:return -2;
    }
    return int(cudaPeekAtLastError());
}
}
extern "C" int mixed13(const bf16*q,const uint8_t*swa,const uint8_t*gl,
        const int*nearby,const int*faraway,const float*sinks,void*work,
        const int64_t*pos,const float*cs,bf16*out,
        int m,int qs,int qh,int swp,int swps,int swrs,int gp,int gps,int grs,
        int swa_blocks,int global_blocks,int groups,int tokens,int step,int npos,
        int splits,int path,float scale,cudaStream_t stream){
    if(m<2||m>8||splits!=(m==8?16:40)||groups<1||8%groups||!gl||!faraway)return -1;
    V41AttentionParams params{};
    params.q=q;params.swa_cache=swa;params.global_cache=gl;
    params.swa_slots=nearby;params.global_slots=faraway;params.sinks=sinks;
    params.partial_out=(bf16*)work;
    params.partial_lse=(float*)(params.partial_out+m*splits*8*512);
    params.q_stride_token=qs;params.q_stride_head=qh;
    params.swa_slots_stride_token=128;params.global_slots_stride_token=512;
    params.partial_out_stride_token=splits*4096;params.partial_out_stride_split=4096;params.partial_out_stride_head=512;
    params.partial_lse_stride_token=splits*8;params.partial_lse_stride_split=8;params.partial_lse_stride_head=1;
    params.swa_nbytes=U(swp-1)*swrs+528+U(swa_blocks-1)*swps;
    params.global_nbytes=U(gp-1)*grs+288+U(global_blocks-1)*gps;
    params.swa_page_stride=swps;params.swa_row_stride=swrs;params.global_page_stride=gps;params.global_row_stride=grs;
    params.swa_page_size=swp;params.global_page_size=gp;params.swa_topk=128;params.global_topk=512;
    params.num_tokens=m;params.num_heads=8;params.num_splits=splits;params.sm_scale=scale;
    params.has_global=true;params.unified_tiles=m<8;
    params.epilogue={pos,cs,out,64,npos,tokens,step,8/groups};
    constexpr int bytes=2*kV41HeadTile*kV41SmemDim*sizeof(bf16)+kV41ScratchBytes+
        kV41HeadTile*kV41MmaTile*sizeof(bf16)+kV41MmaTile*sizeof(int)+kV41MmaTile*sizeof(int64_t)+3*kV41HeadTile*sizeof(float);
    int kind=path/10,merge=path%10;
    // Variant 2 only repeats the merge over previously filled storage.
    if(kind==0||kind==4){
        deepseek_v41_mixed_sparse_main_kernel<int32_t,int32_t,true,false><<<dim3(m,1,splits),kV41Threads,bytes,stream>>>(params);
    }else if(kind==1||kind==5){
        p102_experimental::deepseek_v41::V41AttentionParams other;
        static_assert(sizeof(other)==sizeof(params));memcpy(&other,&params,sizeof(other));
        p102_experimental::deepseek_v41::deepseek_v41_mixed_sparse_main_kernel<int32_t,int32_t,true,false><<<dim3(m,1,splits),kV41Threads,bytes,stream>>>(other);
    }else if(kind==3||kind==6||kind==7||kind==8){
        const dim3 grid(m,1,splits);
        if(kind==3||kind==6){
            if(splits==40)r13::main8<40,true><<<grid,256,0,stream>>>(params);
            else r13::main8<16,true><<<grid,256,0,stream>>>(params);
        }else{
            if(splits==40)r13::main8<40,false><<<grid,256,0,stream>>>(params);
            else r13::main8<16,false><<<grid,256,0,stream>>>(params);
        }
    }else if(kind!=2)return -3;
    if(kind==4||kind==5||kind==6||kind==8)return int(cudaPeekAtLastError());
    V41MergeParams meta{params.partial_out,params.partial_lse,nullptr,params.partial_out_stride_token,4096,512,
                       params.partial_lse_stride_token,8,1,4096,512,m,8,splits,params.epilogue};
    return splits==40?r13::launch<40>(merge,m,meta,stream):r13::launch<16>(merge,m,meta,stream);
}
namespace mirror13 {
struct Trace {
   bf16 q[8][8][512];
   bf16 actual[8][8][512];
   int32_t sw[8][128];
   int32_t gl[8][512];
   int64_t pos[8];
   float sink[8];
   int ran;
};
__global__ void copy12(const int*flag,Trace*t,const bf16*q,const bf16*actual,const int*sw,const int*gl,const int64_t*pos,const float*sinks,int m,int qs,int qh){
    if(!*flag)return;
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    int r=index/512,col=index%512;
    int head=col/64;int offset=col%64;
    if(r<m){
        reinterpret_cast<uint4*>(t->q[r][head])[offset]=reinterpret_cast<const uint4*>(q+r*qs+head*qh)[offset];
        reinterpret_cast<uint4*>(t->actual[r][head])[offset]=reinterpret_cast<const uint4*>(actual+r*4096+head*512)[offset];
        t->gl[r][col]=gl[index];
        if(col<128)t->sw[r][col]=sw[r*128+col];
        if(col==0)t->pos[r]=pos[r];
    }
    if(index<8)t->sink[index]=sinks[index];
    if(!index)t->ran=m;
}
}
extern "C" int snap13(const int*flag,void*dest,const bf16*q,const bf16*y,const int*sw,const int*gl,const int64_t*p,const float*s,int m,int qs,int qh,cudaStream_t st){
    if(m<1||m>8||qs%8||qh%8||uintptr_t(q)%16||uintptr_t(y)%16)return -11;
    mirror13::copy12<<<m*2,256,0,st>>>(flag,(mirror13::Trace*)dest,q,y,sw,gl,p,s,m,qs,qh);
    return int(cudaPeekAtLastError());
}
