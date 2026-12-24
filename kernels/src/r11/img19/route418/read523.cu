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
// Eight genuine heads. Transpose both tensor-core products to avoid padded
// heads. Preserve the original eight 64-dimension QK partial sums, BF16
// probability conversion, split rows, sink handling and linear merge.
namespace reg25 {
struct __align__(16) Shared {
    bf16 kv[8][520];
    float pieces[8][8][16];
    bf16 prob523[8*24];
    template<int Style>__device__ __forceinline__ bf16* probs(int h){
        return prob523+h*((((Style-10)>>3)&2)?24:16);
    }
    template<int Style>__device__ __forceinline__ float& slot(int w,int h,int k){
        int u=h*16+k;
        if constexpr((((Style-10)>>3)&1)!=0)u^=(h>>1)*8;
        return pieces[w][u>>4][u&15];
    }
    int valid[16];
    int64_t row[16];
    float hi[8],den[8],alpha[8];
};
__device__ __forceinline__ unsigned across(const bf16* x,int stride){
    return unsigned(__bfloat16_as_ushort(x[0])) | (unsigned(__bfloat16_as_ushort(x[stride]))<<16);
}

__device__ __forceinline__ unsigned transpose_pair25(unsigned bits){
    unsigned z;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;":"=r"(z):"r"(bits));
    return z;
}
__device__ __forceinline__ unsigned pair25(float x,float y){
    __nv_bfloat162 v=__floats2bfloat162_rn(x,y);
    return *reinterpret_cast<unsigned*>(&v);
}
template<bool Full>__device__ __forceinline__ unsigned code25(unsigned x,float scale){
    if constexpr(Full){
        unsigned n=x&7;
        unsigned m=(n<2?n*(126u<<23):(126u<<23)+(n<<22))|((x&8u)<<28);
        return __bfloat16_as_ushort(__float2bfloat16_rn(__uint_as_float(m)*scale));
    }
    return 0;
}

__device__ __forceinline__ unsigned e2pair521(unsigned x,float scale){
    unsigned keys=x&0x77u;
    unsigned low=__byte_perm(0xc0800000u,0xc0804000u,keys);
    unsigned high=__byte_perm(0x3f3f3f00u,0x40404040u,keys);
    unsigned pair=__byte_perm(low,high,0x5140u)|((x&8u)<<12)|((x&128u)<<24);
    __nv_bfloat162 parts=*reinterpret_cast<__nv_bfloat162*>(&pair);
    __nv_bfloat162 y=__hmul2(parts,__float2bfloat162_rn(scale));
    return *reinterpret_cast<unsigned*>(&y);
}
__device__ __forceinline__ unsigned e4pair521(unsigned short bits,float scale){
    __half2 pair=__nv_cvt_fp8x2_to_halfraw2(bits,__NV_E4M3);
    float2 z=__half22float2(pair);
    return pair25(z.x*scale,z.y*scale);
}
__global__ void all521(unsigned*errors){
    unsigned u=threadIdx.x,v=blockIdx.x;
    float scale=decode_fp8_e4m3(v);
    unsigned val=code25<true>(u&15,scale)|(code25<true>(u>>4,scale)<<16);
    if(val!=e2pair521(u,scale))atomicAdd(errors,1u);
    unsigned z=(u|(v<<8));
    for(unsigned e=0;e<256;e+=1){
        float w=__uint_as_float(e<<23);
        unsigned wanted=pair25(decode_fp8_e4m3(u)*w,decode_fp8_e4m3(v)*w);
        if(wanted!=e4pair521((unsigned short)z,w))atomicAdd(errors+1,1u);
    }
}
template<int Style,bool Global>__device__ __forceinline__ void direct25(const V41AttentionParams&p,Shared& sh,int pos,
                 int lane,int warp,unsigned(&a)[4][4]){
    const uint8_t*src=(Global?p.global_cache:p.swa_cache)+sh.row[pos];
    const int shift=pos>=8;
    const bool valid=sh.valid[pos];
    constexpr bool bits=((Style-3)&1)!=0;
    constexpr bool vectorized=((Style-3)&2)!=0;
    constexpr bool local=((Style-3)&4)!=0;
    if constexpr(Global){
        unsigned sc=0;
        if(valid)sc=load_u32_unaligned(src+256+warp*4);
        #pragma unroll
        for(int j=0;j<4;j++){
            float w=decode_fp8_e4m3((sc>>(j*8))&255);
            const uint8_t*u=src+warp*32+j*8+(lane&3);
            uint2 pair={};
            if constexpr(vectorized)if(valid)
                pair=*reinterpret_cast<const uint2*>(src+warp*32+j*8);
            #pragma unroll
            for(int h=0;h<2;h++){
                unsigned t=0;
                if constexpr(vectorized)t=((h?pair.y:pair.x)>>(8*(lane&3)))&255;
                else t=valid?u[4*h]:0;
                if constexpr(bits)a[j][shift+2*h]=e2pair521(t,w);
                else a[j][shift+2*h]=code25<true>(t&15,w)|(code25<true>(t>>4,w)<<16);
            }
        }
    }else{
        #pragma unroll
        for(int j=0;j<4;j++){
            uint8_t e=valid?src[512+warp*2+j/2]:0;
            const float w=__uint_as_float(unsigned(e)<<23);
            const uint8_t*u=src+warp*64+j*16+(lane&3)*2;
            #pragma unroll
            for(int h=0;h<2;h++){
                if constexpr(local){
                    unsigned short t=valid?*reinterpret_cast<const unsigned short*>(u+8*h):0;
                    a[j][shift+2*h]=e4pair521(t,w);
                }else{
                unsigned lo=valid?u[8*h]:0;
                unsigned hi=valid?u[8*h+1]:0;
                a[j][shift+2*h]=pair25(decode_fp8_e4m3(lo)*w,decode_fp8_e4m3(hi)*w);
                }
            }
        }
    }
}

template<bool G,bool Skip,int Style>
__device__ __forceinline__ void tile(const V41AttentionParams&p,Shared& sh,int begin,
                                    const unsigned (&qr)[4][2],float (&v)[4][4]){
    const int t=threadIdx.x,warp=t>>5,lane=t&31,row=lane>>2,tt=2*(lane&3);
    const int token=blockIdx.x;
    const int*slots=(const int*)(G?p.global_slots:p.swa_slots);
    constexpr int width=G?512:128;
    if constexpr(Skip&&G){
        const bool has=t<16&&slots[token*width+begin+t]>=0;
        if(!__syncthreads_or(has))return;
    }
    unsigned fragment[4][4];
    if constexpr(Style==0){
    p102_experimental::deepseek_v41::load_v41_kv_tile<G>(
        G?p.global_cache:p.swa_cache,slots,width,token,begin,width,
        G?p.global_page_size:p.swa_page_size,
        G?p.global_page_stride:p.swa_page_stride,G?p.global_row_stride:p.swa_row_stride,
        G?p.global_nbytes:p.swa_nbytes,&sh.kv[0][0],&sh.pieces[0][0][0],sh.valid,sh.row);
        #pragma unroll
        for(int j=0;j<4;j++)v41_load_mma_a(&sh.kv[0][0],520,warp*64+j*16,16,fragment[j]);
    }else{
        if(t<16){
            int64_t offset=0;
            const bool ok=p102_experimental::deepseek_v41::resolve_v41_row(
                slots,token*width+begin+t,G?p.global_page_size:p.swa_page_size,
                G?p.global_page_stride:p.swa_page_stride,G?p.global_row_stride:p.swa_row_stride,
                G?p.global_nbytes:p.swa_nbytes,G?288:528,&offset);
            sh.valid[t]=ok;sh.row[t]=offset;
        }
        __syncthreads();
        direct25<Style,G>(p,sh,row,lane,warp,fragment);
        direct25<Style,G>(p,sh,row+8,lane,warp,fragment);
    }
    float dot[4]={};
    #pragma unroll
    for(int j=0;j<4;j++){
        v41_mma_bf16(dot,fragment[j],qr[j]);
    }
    #pragma unroll
    for(int u=0;u<4;u++)
        sh.slot<Style>(warp,tt+(u&1),row+(u>>1)*8)=dot[u];
    __syncthreads();
    if(t<128){
        const int h=t/16,key=t%16;
        float s=0.f;
        #pragma unroll
        for(int j=0;j<8;j++)s+=sh.slot<Style>(j,h,key);
        float z=s*p.sm_scale;
        bool valid=sh.valid[key]!=0;
        float peak=valid?z:-CUDART_INF_F;
        #pragma unroll
        for(int k=1;k<16;k*=2)peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,k,16));
        bool live=peak>-CUDART_INF_F;
        float old=sh.hi[h],now=fmaxf(peak,old);
        float w=valid?expf(z-now):0.f;
        sh.slot<Style>(0,h,key)=w;
        sh.probs<Style>(h)[key]=__float2bfloat16_rn(w);
        __syncwarp();
        if(key==0){
            float beta=live?expf(old-now):1.f;
            float sum=0.f;
            #pragma unroll
            for(int j=0;j<16;j++)sum+=sh.slot<Style>(0,h,j);
            sh.hi[h]=now;
            sh.den[h]=sh.den[h]*beta+sum;
            sh.alpha[h]=beta;
        }
    }
    __syncthreads();
    unsigned b[2]={v41_load_bf16_pair(sh.probs<Style>(row)+tt),
                   v41_load_bf16_pair(sh.probs<Style>(row)+tt+8)};
    float alpha[2]={sh.alpha[tt],sh.alpha[tt+1]};
    #pragma unroll
    for(int j=0;j<4;j++){
        // K fragments (top left, bottom left, top right, bottom right)
        // -> transpose of each 8x8 sub-block and swap off-diagonal positions.
        unsigned a[4]={transpose_pair25(fragment[j][0]),transpose_pair25(fragment[j][2]),
                       transpose_pair25(fragment[j][1]),transpose_pair25(fragment[j][3])};
        float val[4]={};
        v41_mma_bf16(val,a,b);
        #pragma unroll
        for(int k=0;k<4;k++)v[j][k]=v[j][k]*alpha[k&1]+val[k];
    }
    __syncthreads();
}
template<int S,bool Skip,int Style>
__global__ __launch_bounds__(256) void main8(V41AttentionParams p){
    __shared__ Shared sh;
    const int t=threadIdx.x,warp=t>>5,lane=t&31,row=lane>>2,tt=(lane&3)*2;
    const int token=blockIdx.x,split=blockIdx.z;
    const int dest=(token*S+split)*8;
    if(t<8){sh.hi[t]=-CUDART_INF_F;sh.den[t]=0;}
    unsigned qr[4][2];
    const bf16* q=p.q+token*p.q_stride_token+row*p.q_stride_head+warp*64+tt;
    #pragma unroll
    for(int i=0;i<4;i++){
        qr[i][0]=v41_load_bf16_pair(q+16*i);
        qr[i][1]=v41_load_bf16_pair(q+16*i+8);
    }
    float v[4][4]={};
    __syncthreads();
    if constexpr(S==40){
        if(split<8)tile<false,Skip,Style>(p,sh,split*16,qr,v);
        else tile<true,Skip,Style>(p,sh,(split-8)*16,qr,v);
    }else{
        if(split<4){
            tile<false,Skip,Style>(p,sh,split*32,qr,v);
            tile<false,Skip,Style>(p,sh,split*32+16,qr,v);
        }
        tile<true,Skip,Style>(p,sh,split*32,qr,v);
        tile<true,Skip,Style>(p,sh,split*32+16,qr,v);
    }
    if(t<8){
        float alpha=1.f,peak=sh.hi[t],den=sh.den[t];
        if(split==0){
            float sink=p.sinks[t];
            if(sink>-CUDART_INF_F){
                const float n=fmaxf(peak,sink);
                alpha=expf(peak-n);
                den=den*alpha+expf(sink-n);
                peak=n;
            }
        }
        sh.alpha[t]=alpha;sh.den[t]=den;
        p.partial_lse[dest+t]=den>0?peak+logf(den):-CUDART_INF_F;
    }
    __syncthreads();
    if constexpr((((Style-10)>>3)&4)!=0){
        #pragma unroll
        for(int k=0;k<4;k+=2){
            const float d0=sh.den[tt],d1=sh.den[tt+1],s0=sh.alpha[tt],s1=sh.alpha[tt+1];
            #pragma unroll
            for(int j=0;j<4;j++){
                float r0=d0>0?v[j][k]*s0/d0:0.f;
                float r1=d1>0?v[j][k+1]*s1/d1:0.f;
                int col=warp*64+j*16+tt+(k>>1)*8;
                unsigned packed=transpose_pair25(pair25(r0,r1));
                *reinterpret_cast<unsigned*>(sh.kv[row]+col)=packed;
            }
        }
    }else{
    #pragma unroll
    for(int k=0;k<4;k++){
        const int head=tt+(k&1);
        const float den=sh.den[head],mul=sh.alpha[head];
        #pragma unroll
        for(int j=0;j<4;j++){
            const int col=warp*64+j*16+row+(k>>1)*8;
            const float z=den>0?v[j][k]*mul/den:0.f;
            sh.kv[head][col]=__float2bfloat16_rn(z);
        }
    }
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<2;i++){
        int w=t+i*256;
        reinterpret_cast<uint4*>(p.partial_out+dest*512)[w]
            =reinterpret_cast<uint4*>(sh.kv[w/64])[w%64];
    }
}
}

// A single 16-entry tile per split for M2–7. Write the same BF16
// partials, but the first tile has no earlier statistics to merge.
namespace reg25 {
template<int Style,bool Skip>
__global__ __launch_bounds__(256) void single25(V41AttentionParams p){
    __shared__ Shared sh;
    const int t=threadIdx.x,warp=t>>5,lane=t&31,row=lane>>2,tt=2*(lane&3);
    const int token=blockIdx.x,split=blockIdx.z;
    const bool gl=split>=8;
    const int dest=(token*40+split)*8;
    const int width=gl?512:128;
    const int begin=16*(gl?split-8:split);
    bool ok=false;
    if(t<16){
        int64_t address=0;
        const int*slots=(const int*)(gl?p.global_slots:p.swa_slots);
        ok=p102_experimental::deepseek_v41::resolve_v41_row(slots,token*width+begin+t,
            gl?p.global_page_size:p.swa_page_size,gl?p.global_page_stride:p.swa_page_stride,
            gl?p.global_row_stride:p.swa_row_stride,gl?p.global_nbytes:p.swa_nbytes,gl?288:528,&address);
        sh.row[t]=address;sh.valid[t]=ok;
    }
    if constexpr(Skip){
        if(!__syncthreads_or(ok)){
            if(t<8){
                float k=split==0?p.sinks[t]:-CUDART_INF_F;
                p.partial_lse[dest+t]=isfinite(k)?k:-CUDART_INF_F;
            }
            uint4*empty=(uint4*)(p.partial_out+dest*512);
            empty[t]=make_uint4(0,0,0,0);
            empty[t+256]=make_uint4(0,0,0,0);
            return;
        }
    }else __syncthreads();
    unsigned a[4][4],qr[4][2];
    const bf16* q=p.q+token*p.q_stride_token+row*p.q_stride_head+warp*64+tt;
    #pragma unroll
    for(int i=0;i<4;i++){
        qr[i][0]=v41_load_bf16_pair(q+16*i);
        qr[i][1]=v41_load_bf16_pair(q+16*i+8);
    }
    if(gl){
        direct25<Style,true>(p,sh,row,lane,warp,a);
        direct25<Style,true>(p,sh,row+8,lane,warp,a);
    }else{
        direct25<Style,false>(p,sh,row,lane,warp,a);
        direct25<Style,false>(p,sh,row+8,lane,warp,a);
    }
    float d[4]={};
    #pragma unroll
    for(int j=0;j<4;j++)v41_mma_bf16(d,a[j],qr[j]);
    #pragma unroll
    for(int i=0;i<4;i++)sh.slot<Style>(warp,tt+(i&1),row+8*(i>>1))=d[i];
    __syncthreads();
    if(t<128){
        const int h=t>>4,k=t&15;
        const bool good=sh.valid[k]!=0;
        float s=0.f;
        #pragma unroll
        for(int i=0;i<8;i++)s+=sh.slot<Style>(i,h,k);
        const float z=s*p.sm_scale;
        float peak=good?z:-CUDART_INF_F;
        #pragma unroll
        for(int i=1;i<16;i*=2)peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,i,16));
        const float w=good?expf(z-peak):0.f;
        sh.slot<Style>(0,h,k)=w;
        sh.probs<Style>(h)[k]=__float2bfloat16_rn(w);
        __syncwarp();
        if(k==0){
            float total=0.f;
            #pragma unroll
            for(int i=0;i<16;i++)total+=sh.slot<Style>(0,h,i);
            float factor=1.f;
            if(split==0){
                float sink=p.sinks[h];
                if(sink>-CUDART_INF_F){
                    const float cur=fmaxf(peak,sink);
                    factor=expf(peak-cur);
                    total=total*factor+expf(sink-cur);
                    peak=cur;
                }
            }
            sh.den[h]=total;sh.alpha[h]=factor;
            p.partial_lse[dest+h]=total>0?peak+logf(total):-CUDART_INF_F;
        }
    }
    __syncthreads();
    unsigned b[2]={v41_load_bf16_pair(sh.probs<Style>(row)+tt),v41_load_bf16_pair(sh.probs<Style>(row)+tt+8)};
    const float den0=sh.den[tt],den1=sh.den[tt+1];
    const float f0=sh.alpha[tt],f1=sh.alpha[tt+1];
    #pragma unroll
    for(int j=0;j<4;j++){
        unsigned z[4]={transpose_pair25(a[j][0]),transpose_pair25(a[j][2]),transpose_pair25(a[j][1]),transpose_pair25(a[j][3])};
        float v[4]={};
        v41_mma_bf16(v,z,b);
        #pragma unroll
        for(int k=0;k<4;k+=2){
            int col=warp*64+j*16+row+(k>>1)*8;
            float value0=den0>0?__fadd_rn(v[k],0.f)*f0/den0:0.f;
            float value1=den1>0?__fadd_rn(v[k+1],0.f)*f1/den1:0.f;
            if constexpr((((Style-10)>>3)&4)!=0){
                int lane_col=warp*64+j*16+tt+(k>>1)*8;
                unsigned packed=transpose_pair25(pair25(value0,value1));
                *reinterpret_cast<unsigned*>(sh.kv[row]+lane_col)=packed;
            }else{
            sh.kv[tt][col]=__float2bfloat16_rn(value0);
            sh.kv[tt+1][col]=__float2bfloat16_rn(value1);
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<2;i++){
        int w=t+i*256;
        reinterpret_cast<uint4*>(p.partial_out+dest*512)[w]=reinterpret_cast<uint4*>(sh.kv[w/64])[w%64];
    }
}
}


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
extern "C" int decode521(unsigned*errors,cudaStream_t s){
    if(!errors||uintptr_t(errors)%4)return -83;
    reg25::all521<<<256,256,0,s>>>(errors);
    return int(cudaPeekAtLastError());
}
extern "C" int read521(const bf16*q,const uint8_t*swa,const uint8_t*gl,
        const int*nearby,const int*faraway,const float*sinks,void*work,
        const int64_t*pos,const float*cs,bf16*out,
        int m,int qs,int qh,int swp,int swps,int swrs,int gp,int gps,int grs,
        int swa_blocks,int global_blocks,int groups,int tokens,int step,int npos,
        int splits,int path,float scale,cudaStream_t stream){
    if(m<2||m>8||splits!=(m==8?16:40)||groups<1||8%groups||!gl||!faraway)return -1;
    if(!q||!swa||!sinks||!nearby||!out||!work||!pos||!cs||path<0||path>=16||
       (uintptr_t(gl)|uintptr_t(swa)|uintptr_t(work)|uintptr_t(out)|uintptr_t(q))&15u||
       (swrs&1)||(swps&1)||(gps&7)||(grs&7)||swp!=32||(gp!=128&&gp!=64)||
       swa_blocks<=0||global_blocks<=0||swrs<528||grs<288||swps<U(swrs)*swp||gps<U(grs)*gp||
       qh<512||qs<U(qh)*8||qh%8||qs%8||step<0||U(step)+m>tokens||npos<1||groups!=1)return -59;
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
    int kind=path,merge=2;
    // Variant 2 only repeats the merge over previously filled storage.
    const dim3 grid(m,1,splits);
    #define RUN_REG25(I,S) if(splits==40)reg25::single25<I,S><<<grid,256,0,stream>>>(params);else reg25::main8<16,S,I><<<grid,256,0,stream>>>(params)
    switch(kind){
      case 0: {RUN_REG25(10,false);} break;
      case 1: {RUN_REG25(18,false);} break;
      case 2: {RUN_REG25(26,false);} break;
      case 3: {RUN_REG25(34,false);} break;
      case 4: {RUN_REG25(42,false);} break;
      case 5: {RUN_REG25(50,false);} break;
      case 6: {RUN_REG25(58,false);} break;
      case 7: {RUN_REG25(66,false);} break;
      case 8: {RUN_REG25(10,true);} break;
      case 9: {RUN_REG25(18,true);} break;
      case 10: {RUN_REG25(26,true);} break;
      case 11: {RUN_REG25(34,true);} break;
      case 12: {RUN_REG25(42,true);} break;
      case 13: {RUN_REG25(50,true);} break;
      case 14: {RUN_REG25(58,true);} break;
      case 15: {RUN_REG25(66,true);} break;
      default:return -8;
    }
    #undef RUN_REG25
    V41MergeParams meta{params.partial_out,params.partial_lse,nullptr,params.partial_out_stride_token,4096,512,
                       params.partial_lse_stride_token,8,1,4096,512,m,8,splits,params.epilogue};
    return splits==40?r13::launch<40>(merge,m,meta,stream):r13::launch<16>(merge,m,meta,stream);
}
