// Eight genuine heads. Transpose both tensor-core products to avoid padded
// heads. Preserve the original eight 64-dimension QK partial sums, BF16
// probability conversion, split rows, sink handling and linear merge.
namespace reg25 {
struct __align__(16) Shared {
    bf16 kv[8][520];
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
    for(int i=0;i<4;i++)sh.pieces[warp][tt+(i&1)][row+8*(i>>1)]=d[i];
    __syncthreads();
    if(t<128){
        const int h=t>>4,k=t&15;
        const bool good=sh.valid[k]!=0;
        float s=0.f;
        #pragma unroll
        for(int i=0;i<8;i++)s+=sh.pieces[i][h][k];
        const float z=s*p.sm_scale;
        float peak=good?z:-CUDART_INF_F;
        #pragma unroll
        for(int i=1;i<16;i*=2)peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,i,16));
        const float w=good?expf(z-peak):0.f;
        sh.pieces[0][h][k]=w;
        sh.probability[h][k]=__float2bfloat16_rn(w);
        __syncwarp();
        if(k==0){
            float total=0.f;
            #pragma unroll
            for(int i=0;i<16;i++)total+=sh.pieces[0][h][i];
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
    unsigned b[2]={v41_load_bf16_pair(sh.probability[row]+tt),v41_load_bf16_pair(sh.probability[row]+tt+8)};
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
            sh.kv[tt][col]=__float2bfloat16_rn(value0);
            sh.kv[tt+1][col]=__float2bfloat16_rn(value1);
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

