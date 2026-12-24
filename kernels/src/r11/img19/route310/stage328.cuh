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

