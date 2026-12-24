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
#include "photo53.cuh"
extern "C" int photoPrefill53(const bf16*q,const uint8_t*swa,const uint8_t*gl,
        const int*nearby,const int*faraway,const float*sinks,void*work,
        const int64_t*pos,const float*cs,bf16*out,
        int m,int qs,int qh,int swp,int swps,int swrs,int gp,int gps,int grs,
        int swa_blocks,int global_blocks,int groups,int tokens,int step,int npos,
        int width,int stride,int global_width,int global_stride,int path,float scale,cudaStream_t stream){
    const int splits=1;

    if(!q||!swa||!nearby||!sinks||!pos||!cs||!out||m<33||m>4096||groups<1||8%groups||
        width<=128||width>4096||width%16||stride<width||stride>131072||
        (global_width!=0&&global_width!=512)||global_stride<global_width||global_stride>131072||
        bool(gl)!=bool(faraway)||bool(gl)!=bool(global_width)||
        step<0||step>tokens-m||tokens>32768||npos<1||
        (swp!=32&&swp!=64&&swp!=128)||(gp!=64&&gp!=128)||swrs<528||grs<288||
        qs<4096||qh<512||swa_blocks<1||global_blocks<1)return -1;

    V41AttentionParams params{};
    params.q=q;params.swa_cache=swa;params.global_cache=gl;
    params.swa_slots=nearby;params.global_slots=faraway;params.sinks=sinks;
    params.partial_out=(bf16*)work;
    params.partial_lse=(float*)work;
    params.q_stride_token=qs;params.q_stride_head=qh;
    params.swa_slots_stride_token=stride;params.global_slots_stride_token=global_stride;
    params.partial_out_stride_token=splits*4096;params.partial_out_stride_split=4096;params.partial_out_stride_head=512;
    params.partial_lse_stride_token=splits*8;params.partial_lse_stride_split=8;params.partial_lse_stride_head=1;
    params.swa_nbytes=U(swp-1)*swrs+528+U(swa_blocks-1)*swps;
    params.global_nbytes=U(gp-1)*grs+288+U(global_blocks-1)*gps;
    params.swa_page_stride=swps;params.swa_row_stride=swrs;params.global_page_stride=gps;params.global_row_stride=grs;
    params.swa_page_size=swp;params.global_page_size=gp;params.swa_topk=width;params.global_topk=global_width;
    params.num_tokens=m;params.num_heads=8;params.num_splits=splits;params.sm_scale=scale;
    params.has_global=bool(gl);params.unified_tiles=false;
    params.epilogue={pos,cs,out,64,npos,tokens,step,8/groups};

    if(path==0&&!work)return -7;
    if(path==0)
        return int(::flashinfer::deepseek_v41::launch_v41_attention_impl<int,int,true>(params,nullptr,4096,512,stream));
    #define RUN53(I,SK,C,STYLE) case I:reg25::photo53<C,SK,STYLE><<<m,256,0,stream>>>(params);break;
    switch(path){
        RUN53(1,false,0,1)
        RUN53(2,true,0,1)
        RUN53(3,false,1,1)
        RUN53(4,true,1,1)
        RUN53(5,false,0,2)
        RUN53(6,true,0,2)
        RUN53(7,false,1,2)
        RUN53(8,true,1,2)
        default:return -5;
    }
    return int(cudaPeekAtLastError());
}
