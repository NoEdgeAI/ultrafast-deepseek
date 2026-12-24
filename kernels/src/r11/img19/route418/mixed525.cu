// Copyright (c) 2026 FlashInfer contributors.
// SPDX-License-Identifier: Apache-2.0
#include "deepseek_v41_mixed_sparse.cuh"
// SPDX-License-Identifier: Apache-2.0
// Supplemental packed global loader for the installed Apache-2.0
// FlashInfer single-split BF16 prefill kernel. Local experiment on SM89.
// Generated kernels preserve QK and PV accumulation order, sinks, scales,
// probability rounding, inverse rotary and valid-slot masks.
namespace flashinfer::deepseek_v41 {
struct alignas(16) Stage328 {
    bf16 kv[kV41PrefillRows * kV41SmemDim];
    union {
        alignas(16) uint8_t packed[2][8*kV41SwaPayloadBytes];
        alignas(16) uint8_t global[32][kV41GlobalPayloadBytes];
    };
    bf16 probs[kV41HeadTile*kV41PrefillRows];
    float maxima[kV41PrefillWarps*kV41HeadTile];
    float sums[kV41PrefillWarps*kV41HeadTile];
    int valid[kV41PrefillRows];
    int64_t rows[kV41PrefillRows];
    int valid_next[32];
};
static_assert(sizeof(Stage328)<=48*1024);
__device__ __forceinline__ uint32_t p328_mul(uint32_t a,uint32_t b){
    using Pair=__nv_bfloat162;
    Pair r=__hmul2(*reinterpret_cast<Pair*>(&a),*reinterpret_cast<Pair*>(&b));
    return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint2 p328_pairs(uint32_t n, uint32_t scale){
    const uint32_t sel=n&0x7777u;
    const uint32_t v=__byte_perm(0xc0800000u,0xc0804000u,sel);
    const uint32_t h=__byte_perm(0x3f3f3f00u,0x40404040u,sel);
    const uint32_t a=__byte_perm(v,h,0x5140)|((n&0x8u)<<12)|((n&0x80u)<<24);
    const uint32_t b=__byte_perm(v,h,0x7362)|((n&0x800u)<<4)|((n&0x8000u)<<16);
    return make_uint2(p328_mul(a,scale),p328_mul(b,scale));
}
__device__ __forceinline__ uint32_t p328_two(uint32_t n,uint32_t scale){
    const uint32_t vals=((n&7u)<<6)|((n&8u)<<12)|((n&0x70u)<<18)|((n&0x80u)<<24);
    const uint32_t unscaled=p328_mul(vals,0x7e807e80u);
    return p328_mul(unscaled,scale);
}
__device__ __forceinline__ uint32_t p328_factor(int u){
    bf16 v=__float2bfloat16_rn(decode_fp8_e4m3(u));
    return uint32_t(__bfloat16_as_ushort(v))*0x10001u;
}
template<int Style>
__device__ __forceinline__ uint4 p328_expand(uint32_t bits,uint32_t scale){
    if constexpr(Style==1){
        uint2 a=p328_pairs(bits,scale),b=p328_pairs(bits>>16,scale);
        return make_uint4(a.x,a.y,b.x,b.y);
    }else{
        return make_uint4(p328_two(bits,scale),p328_two(bits>>8,scale),
                          p328_two(bits>>16,scale),p328_two(bits>>24,scale));
    }
}
template<int Style>
__device__ __forceinline__ void p328_unpack(const uint8_t* raw,int sub,bf16* dst){
    const uint4 data=reinterpret_cast<const uint4*>(raw)[sub];
    const uint32_t a=p328_factor(raw[256+sub*2]),b=p328_factor(raw[257+sub*2]);
    auto* out=reinterpret_cast<uint4*>(dst);
    out[0]=p328_expand<Style>(data.x,a);
    out[1]=p328_expand<Style>(data.y,a);
    out[2]=p328_expand<Style>(data.z,b);
    out[3]=p328_expand<Style>(data.w,b);
}
template<int Style>
__device__ __forceinline__ void stage328(const V41AttentionParams& p,int token,int begin,Stage328& s){
    const int t=threadIdx.x;
    if(t<32){
        const int idx=static_cast<const int32_t*>(p.global_slots)[token*p.global_slots_stride_token+begin+t];
        const int shift=p.global_page_size==64?6:7;
        const uint32_t page=uint32_t(idx)>>shift;
        const uint32_t row=uint32_t(idx)&(p.global_page_size-1);
        const int64_t offset=int64_t(page)*p.global_page_stride+int64_t(row)*p.global_row_stride;
        const bool valid=idx>=0&&offset>=0&&offset<=p.global_nbytes-kV41GlobalPayloadBytes;
        s.rows[t]=valid?offset:0;
        s.valid_next[t]=valid?16:0;
    }
    __syncthreads();
    #pragma unroll
    for(int i=t;i<32*18;i+=128){
        const int r=i/18,col=i%18;
        int amount=s.valid_next[r];
        const uint8_t* src=p.global_cache+s.rows[r]+16*col;
        const uint32_t addr=static_cast<uint32_t>(__cvta_generic_to_shared(s.global[r]+16*col));
        if constexpr(Style&1)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(addr),"l"(src),"r"(amount):"memory");
        else
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"::"r"(addr),"l"(src),"r"(amount):"memory");
    }
    asm volatile("cp.async.commit_group;\n":::"memory");
}
template<int Kind>
__device__ __forceinline__ void fill328(Stage328& smem){
    const int tid=threadIdx.x;
    asm volatile("cp.async.wait_group 0;\n":::"memory");
    __syncthreads();
    if(tid<32)smem.valid[tid]=smem.valid_next[tid]!=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int row=j*8+(tid>>4);
        int col=tid&15;
        p328_unpack<Kind>(smem.global[row],col,smem.kv+row*kV41SmemDim+col*32);
    }
    __syncthreads();
}

template <bool Global>
__device__ __forceinline__ void v41_prefetch328(const V41AttentionParams& params, int stage,
                                                   Stage328& smem) {
  constexpr int payload = Global ? kV41GlobalPayloadBytes : kV41SwaPayloadBytes;
  constexpr int chunks = payload / 16;
  const uint8_t* cache = Global ? params.global_cache : params.swa_cache;
  for (int linear = threadIdx.x; linear < 8 * chunks; linear += kV41PrefillThreads) {
    const int row = stage * 8 + linear / chunks;
    const int chunk = linear % chunks;
    uint8_t* dst = smem.packed[stage & 1] + linear * 16;
    if (smem.valid[row]) {
      const uint8_t* src = cache + smem.rows[row] + chunk * 16;
      if ((reinterpret_cast<uintptr_t>(src) & 15U) == 0) {
        const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(address), "l"(src)
                     : "memory");
      } else {
        *reinterpret_cast<uint4*>(dst) = load_u128(src);
      }
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
    }
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <bool Global, typename SlotT>
__device__ __forceinline__ void swa328(const V41AttentionParams& params, int token,
                                                      int begin, Stage328& smem) {
  constexpr int payload = Global ? kV41GlobalPayloadBytes : kV41SwaPayloadBytes;
  constexpr int chunks = Global ? 16 : 32;
  const auto* slots = static_cast<const SlotT*>(Global ? params.global_slots : params.swa_slots);
  const int topk = Global ? params.global_topk : 128;
  const int tid = threadIdx.x;
  if (tid < kV41PrefillRows) {
    smem.rows[tid] = 0;
    smem.valid[tid] =
        begin + tid < topk &&
        resolve_v41_row(slots,
                        static_cast<int64_t>(token) * (Global ? params.global_slots_stride_token
                                                              : params.swa_slots_stride_token) +
                            begin + tid,
                        Global ? params.global_page_size : 32,
                        Global ? params.global_page_stride : params.swa_page_stride,
                        Global ? params.global_row_stride : params.swa_row_stride,
                        Global ? params.global_nbytes : params.swa_nbytes, payload,
                        &smem.rows[tid]);
  }
  __syncthreads();
  v41_prefetch328<Global>(params, 0, smem);
#pragma unroll
  for (int stage = 0; stage < kV41PrefillRows / 8; ++stage) {
    if (stage + 1 < kV41PrefillRows / 8) {
      v41_prefetch328<Global>(params, stage + 1, smem);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();
    for (int linear = tid; linear < 8 * chunks; linear += kV41PrefillThreads) {
      const int row = linear / chunks;
      const int chunk = linear % chunks;
      const uint8_t* src = smem.packed[stage & 1] + row * payload;
      const uint4 packed = *reinterpret_cast<const uint4*>(src + chunk * 16);
      float scales[2];
      if constexpr (Global) {
        scales[0] = decode_fp8_e4m3(src[256 + chunk * 2]);
        scales[1] = decode_fp8_e4m3(src[256 + chunk * 2 + 1]);
      } else {
        scales[0] = __uint_as_float(static_cast<uint32_t>(src[512 + chunk / 2]) << 23);
      }
#pragma unroll
      for (int half = 0; half < (Global ? 4 : 2); ++half) {
        uint32_t words[4];
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
          float even, odd;
          if constexpr (Global) {
            const uint8_t codes = extract_u8(packed, half * 4 + pair);
            even = decode_e2m1(codes & 0xf) * scales[half / 2];
            odd = decode_e2m1(codes >> 4) * scales[half / 2];
          } else {
            const int byte = half * 8 + pair * 2;
            even = decode_fp8_e4m3(extract_u8(packed, byte)) * scales[0];
            odd = decode_fp8_e4m3(extract_u8(packed, byte + 1)) * scales[0];
          }
          const __nv_bfloat162_raw values = __floats2bfloat162_rn(even, odd);
          words[pair] = static_cast<uint32_t>(values.x) | (static_cast<uint32_t>(values.y) << 16);
        }
        *reinterpret_cast<uint4*>(smem.kv + (stage * 8 + row) * kV41SmemDim +
                                  chunk * (Global ? 32 : 16) + half * 8) =
            make_uint4(words[0], words[1], words[2], words[3]);
      }
    }
    __syncthreads();
  }
}


template<int Cut>
__device__ __forceinline__ void product525(float *acc,const uint32_t *a,const uint32_t *b){
    if constexpr(Cut){
        // Upper rows do not influence any lower product or cross lane.
        float tmp[4]={acc[0],acc[1],0.f,0.f};
        v41_mma_bf16(tmp,a,b);
        acc[0]=tmp[0];acc[1]=tmp[1];
    }else v41_mma_bf16(acc,a,b);
}
template <typename SwaSlotT, typename GlobalSlotT, bool HasGlobal, bool FuseEpilogue, int Mode, int Heads, int Cached, int Trim>
__global__ void __launch_bounds__(kV41PrefillThreads)
    mixed525(V41AttentionParams params) {
  const int token = blockIdx.x;
  const int head_start = blockIdx.y * kV41HeadTile;
  static_assert(Heads==8 || Heads==32);
  constexpr int valid_heads=Heads==8?8:16;
  constexpr int groups=valid_heads/8;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  const int row = lane >> 2;
  const int col = (lane & 3) * 2;
  extern __shared__ __align__(16) uint8_t storage[];
  auto& smem = *reinterpret_cast<Stage328*>(storage);
  const bf16* q = params.q + static_cast<int64_t>(token) * params.q_stride_token +
                  static_cast<int64_t>(head_start) * params.q_stride_head;
#if __CUDA_ARCH__ == 890
  // Ada needs more registers for FP8 decoding. Retain most Q fragments while
  // leaving enough registers for the mixed-cache loader without local spills.
  constexpr int cached_query_tiles = Cached;
#else
  constexpr int cached_query_tiles = kV41Dim / 16;
#endif
  uint32_t query_fragments[cached_query_tiles][4];
#pragma unroll
  for (int k = 0; k < cached_query_tiles; ++k) {
    v41_load_mma_a(q, params.q_stride_head, k * 16, valid_heads, query_fragments[k]);
  }
  float acc[kV41PrefillOutputTiles][4] = {};
  float running_m[2] = {-CUDART_INF_F, -CUDART_INF_F};
  float running_l[2] = {};

#pragma unroll 1
  for (int tile = 0;
       tile < 128 / kV41PrefillRows +
                  (HasGlobal ? (params.global_topk + kV41PrefillRows - 1) / kV41PrefillRows : 0);
       ++tile) {
    constexpr int Style=(Mode&1)?1:2;
    constexpr bool Ahead=bool(Mode&2);
    if(tile<4){
        swa328<false,SwaSlotT>(params,token,tile*32,smem);
    }else{
        if constexpr(!Ahead)stage328<(Mode>>2)&1>(params,token,(tile-4)*32,smem);
        fill328<Style>(smem);
    }
    if constexpr(Ahead){
        if(tile>=3&&tile<19)stage328<(Mode>>2)&1>(params,token,(tile-3)*32,smem);
    }
    float scores[4] = {};
#pragma unroll
    for (int k = 0; k < kV41Dim; k += 16) {
      uint32_t b[2];
      const bf16* key = smem.kv + (warp * 8 + row) * kV41SmemDim + k + col;
      b[0] = v41_load_bf16_pair(key);
      b[1] = v41_load_bf16_pair(key + 8);
      if (k / 16 < cached_query_tiles) {
        product525<Trim>(scores, query_fragments[k / 16], b);
      } else {
        uint32_t a[4];
        v41_load_mma_a(q, params.q_stride_head, k, valid_heads, a);
        product525<Trim>(scores, a, b);
      }
    }
    float alpha[2];
#pragma unroll
    for (int r = 0; r < groups; ++r) {
      const int head = row + r * 8;
      float maximum = -CUDART_INF_F;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float& score = scores[r * 2 + c];
        score = smem.valid[warp * 8 + col + c] ? score * params.sm_scale : -CUDART_INF_F;
        maximum = fmaxf(maximum, score);
      }
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 1));
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 2));
      if ((lane & 3) == 0) smem.maxima[warp * kV41HeadTile + head] = maximum;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < groups; ++r) {
      const int head = row + r * 8;
      float maximum = running_m[r];
#pragma unroll
      for (int w = 0; w < kV41PrefillWarps; ++w) {
        maximum = fmaxf(maximum, smem.maxima[w * kV41HeadTile + head]);
      }
      alpha[r] = maximum > -CUDART_INF_F ? expf(running_m[r] - maximum) : 1.0f;
      running_m[r] = maximum;
      float sum = 0.0f;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int candidate = warp * 8 + col + c;
        const float p = smem.valid[candidate] ? expf(scores[r * 2 + c] - maximum) : 0.0f;
        sum += p;
        smem.probs[head * kV41PrefillRows + candidate] = __float2bfloat16_rn(p);
      }
      sum += __shfl_xor_sync(0xffffffff, sum, 1);
      sum += __shfl_xor_sync(0xffffffff, sum, 2);
      if ((lane & 3) == 0) smem.sums[warp * kV41HeadTile + head] = sum;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < groups; ++r) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < kV41PrefillWarps; ++w) {
        sum += smem.sums[w * kV41HeadTile + row + r * 8];
      }
      running_l[r] = running_l[r] * alpha[r] + sum;
    }
#pragma unroll
    for (int n = 0; n < kV41PrefillOutputTiles; ++n) {
#pragma unroll
      for (int i = 0; i < 2*groups; ++i) acc[n][i] *= alpha[i / 2];
    }
#pragma unroll
    for (int k = 0; k < kV41PrefillRows; k += 16) {
      uint32_t a[4];
      v41_load_mma_a(smem.probs, kV41PrefillRows, k, valid_heads, a);
#pragma unroll
      for (int n = 0; n < kV41PrefillOutputTiles; ++n) {
        uint32_t b[2];
        v41_load_mma_v(smem.kv, k, warp * kV41PrefillOutputTiles * 8 + n * 8, b);
        product525<Trim>(acc[n], a, b);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < groups; ++r) {
    const int head = row + r * 8;
    if (head >= valid_heads) continue;
    const float sink = params.sinks[head_start + head];
    float scale = 1.0f;
    if (sink > -CUDART_INF_F) {
      const float maximum = fmaxf(running_m[r], sink);
      scale = expf(running_m[r] - maximum);
      running_l[r] = running_l[r] * scale + expf(sink - maximum);
      running_m[r] = maximum;
    }
    const int64_t output_base = static_cast<int64_t>(token) * params.partial_out_stride_token +
                                (head_start + head) * params.partial_out_stride_head;
#pragma unroll
    for (int n = 0; n < kV41PrefillOutputTiles; ++n) {
      float values[2];
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        values[c] = running_l[r] > 0.0f ? acc[n][r * 2 + c] * scale / running_l[r] : 0.0f;
      }
      const int dim = warp * kV41PrefillOutputTiles * 8 + n * 8 + col;
      if constexpr (FuseEpilogue) {
        store_v41_inv_rope_pair(params.epilogue, token, head_start + head, dim, values[0],
                                values[1]);
      } else {
        params.partial_out[output_base + dim] = __float2bfloat16_rn(values[0]);
        params.partial_out[output_base + dim + 1] = __float2bfloat16_rn(values[1]);
      }
    }
    if (warp == 0 && (lane & 3) == 0) {
      const int64_t lse_index = static_cast<int64_t>(token) * params.partial_lse_stride_token +
                                (head_start + head) * params.partial_lse_stride_head;
      params.partial_lse[lse_index] =
          running_l[r] > 0.0f ? running_m[r] + logf(running_l[r]) : -CUDART_INF_F;
    }
  }
}

} // namespace
extern "C" int global525(const void* q,const void* swa,const void* glob,const int* si,const int* gi,
    const float* sink,float* lse,const int64_t* pos,const float* cs,void* group,
    int64_t qs,int64_t qh,int64_t sis,int64_t gis,int64_t sn,int64_t gn,
    int64_t sp,int64_t sr,int64_t gp,int64_t gr,int64_t slots,int64_t ntok,
    int page,int tokens,int heads,int offset,int mode,float scale,cudaStream_t stream){
    using namespace flashinfer::deepseek_v41;
    if(tokens<33||tokens>4090||offset<0||offset>4096||slots<1||ntok>1048576||
        (heads!=8&&heads!=32)||qs<1||qs>(1LL<<30)||qh<512||qh>(1LL<<25)||
        sr<528||gr<288||sr>(1LL<<24)||gr>(1LL<<24)||sis>(1LL<<28)||gis>(1LL<<28)||
        page<64||page>128||((uintptr_t(q)|uintptr_t(lse)|uintptr_t(pos)|uintptr_t(si)|uintptr_t(gi)|
        uintptr_t(sink)|uintptr_t(group)|uintptr_t(cs))&3u))return -33;
    if(!q||!swa||!glob||!si||!gi||!sink||!lse||!pos||!cs||!group||
       tokens<=32||tokens>4096||(heads!=8&&heads!=32)||offset<0||tokens+offset>ntok||
       qs<heads*qh||qh<512||sis<128||gis<512||sn<528||gn<288||
       sp<32*sr||gp<page*gr||sr<528||gr<288||
       sp>(1LL<<31)||gp>(1LL<<31)||(page!=64&&page!=128)||((gp|gr|sp|sr|uintptr_t(glob)|uintptr_t(swa))&15))return -1;
    V41EpilogueParams epilogue{pos,cs,(bf16*)group,64,slots,ntok,offset,8};
    V41AttentionParams p{(const bf16*)q,(const uint8_t*)swa,(const uint8_t*)glob,
        si,gi,sink,nullptr,lse,qs,qh,sis,gis,heads*512,heads*512,512,heads,heads,1,
        sn,gn,sp,sr,gp,gr,32,page,128,512,tokens,heads,1,scale,true,false,epilogue};
    dim3 grid(tokens,(heads+15)/16);
    #define GO(M,H,N,T) mixed525<int32_t,int32_t,true,true,M,H,N,T><<<grid,kV41PrefillThreads,sizeof(Stage328),stream>>>(p)
    if(heads==8){switch(mode){
      case 0:GO(10,8,32,0);break;
      case 1:GO(10,8,28,0);break;
      case 2:GO(10,8,24,0);break;
      case 3:GO(10,8,16,0);break;
      case 4:GO(10,8,32,1);break;
      case 5:GO(10,8,28,1);break;
      case 6:GO(10,8,24,1);break;
      case 7:GO(10,8,16,1);break;
      case 8:GO(11,8,32,1);break;
      case 9:GO(14,8,32,1);break;
      case 10:GO(15,8,32,1);break;
      case 11:GO(10,8,8,1);break;
      default:return -54;}}
    if(heads==32){switch(mode){
      case 0:GO(10,32,32,0);break;
      case 1:GO(10,32,31,0);break;
      case 2:GO(10,32,30,0);break;
      case 3:GO(10,32,29,0);break;
      case 4:GO(10,32,28,0);break;
      case 5:GO(10,32,27,0);break;
      case 6:GO(10,32,26,0);break;
      case 7:GO(10,32,25,0);break;
      case 8:GO(14,32,30,0);break;
      case 9:GO(14,32,32,0);break;
      case 10:GO(11,32,30,0);break;
      case 11:GO(15,32,32,0);break;
      default:return -54;}}
    return int(cudaPeekAtLastError());
    #undef GO
}
