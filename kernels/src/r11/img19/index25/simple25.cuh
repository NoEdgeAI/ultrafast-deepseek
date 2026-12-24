// Eight genuine heads. Transpose both tensor-core products to avoid padded
// heads. Preserve the original eight 64-dimension QK partial sums, BF16
// probability conversion, split rows, sink handling and linear merge.
namespace reg25 {
struct __align__(16) Shared {
    bf16 kv[1][520];
    float pieces[8][8][16];
    bf16 probability[8][16];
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
template<int Style,bool Global>__device__ __forceinline__ void direct25(const V41AttentionParams&p,Shared& sh,int pos,
                 int lane,int warp,unsigned(&a)[4][4]){
    const uint8_t*src=(Global?p.global_cache:p.swa_cache)+sh.row[pos];
    const int shift=pos>=8;
    const bool valid=sh.valid[pos];
    if constexpr(Global){
        unsigned sc=0;
        if(valid)sc=load_u32_unaligned(src+256+warp*4);
        #pragma unroll
        for(int j=0;j<4;j++){
            float w=decode_fp8_e4m3((sc>>(j*8))&255);
            const uint8_t*u=src+warp*32+j*8+(lane&3);
            #pragma unroll
            for(int h=0;h<2;h++){
                unsigned t=valid?u[4*h]:0;
                if constexpr(Style==1)a[j][shift+2*h]=pair25(decode_e2m1(t&15)*w,decode_e2m1(t>>4)*w);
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
                unsigned lo=valid?u[8*h]:0;
                unsigned hi=valid?u[8*h+1]:0;
                a[j][shift+2*h]=pair25(decode_fp8_e4m3(lo)*w,decode_fp8_e4m3(hi)*w);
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
        sh.pieces[warp][tt+(u&1)][row+(u>>1)*8]=dot[u];
    __syncthreads();
    if(t<128){
        const int h=t/16,key=t%16;
        float s=0.f;
        #pragma unroll
        for(int j=0;j<8;j++)s+=sh.pieces[j][h][key];
        float z=s*p.sm_scale;
        bool valid=sh.valid[key]!=0;
        float peak=valid?z:-CUDART_INF_F;
        #pragma unroll
        for(int k=1;k<16;k*=2)peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,k,16));
        bool live=peak>-CUDART_INF_F;
        float old=sh.hi[h],now=fmaxf(peak,old);
        float w=valid?expf(z-now):0.f;
        sh.pieces[0][h][key]=w;
        sh.probability[h][key]=__float2bfloat16_rn(w);
        __syncwarp();
        if(key==0){
            float beta=live?expf(old-now):1.f;
            float sum=0.f;
            #pragma unroll
            for(int j=0;j<16;j++)sum+=sh.pieces[0][h][j];
            sh.hi[h]=now;
            sh.den[h]=sh.den[h]*beta+sum;
            sh.alpha[h]=beta;
        }
    }
    __syncthreads();
    unsigned b[2]={v41_load_bf16_pair(sh.probability[row]+tt),
                   v41_load_bf16_pair(sh.probability[row]+tt+8)};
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
    // Each row holds two adjacent columns after a warp transpose.
    const float z0=sh.den[tt],z1=sh.den[tt+1];
    const float factor0=sh.alpha[tt],factor1=sh.alpha[tt+1];
    unsigned* dst=reinterpret_cast<unsigned*>(p.partial_out+(dest+row)*512)+warp*32+tt/2;
    #pragma unroll
    for(int j=0;j<4;j++){
        #pragma unroll
        for(int k=0;k<4;k+=2){
            const float a=z0>0?v[j][k]*factor0/z0:0.f;
            const float b=z1>0?v[j][k+1]*factor1/z1:0.f;
            const unsigned c=pair25(a,b);
            dst[j*8+k*2]=transpose_pair25(c);
        }
    }
}
}
