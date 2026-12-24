// Eight genuine heads. Transpose both tensor-core products to avoid padded
// heads. Preserve the original eight 64-dimension QK partial sums, BF16
// probability conversion, split rows, sink handling and linear merge.
namespace r13 {
struct __align__(16) Shared {
    bf16 kv[16][520];
    float pieces[8][8][16];
    bf16 probability[8][16];
    int valid[16];
    int64_t row[16];
    float hi[8],den[8],alpha[8];
};
__device__ __forceinline__ unsigned across(const bf16* x,int stride){
    return unsigned(__bfloat16_as_ushort(x[0])) | (unsigned(__bfloat16_as_ushort(x[stride]))<<16);
}
template<bool G,bool Skip>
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
    p102_experimental::deepseek_v41::load_v41_kv_tile<G>(
        G?p.global_cache:p.swa_cache,slots,width,token,begin,width,
        G?p.global_page_size:p.swa_page_size,
        G?p.global_page_stride:p.swa_page_stride,G?p.global_row_stride:p.swa_row_stride,
        G?p.global_nbytes:p.swa_nbytes,&sh.kv[0][0],&sh.pieces[0][0][0],sh.valid,sh.row);
    float dot[4]={};
    #pragma unroll
    for(int j=0;j<4;j++){
        const int base=warp*64+j*16;
        unsigned a[4];
        v41_load_mma_a(&sh.kv[0][0],520,base,16,a);
        v41_mma_bf16(dot,a,qr[j]);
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
        int col=warp*16+j*128+row;
        unsigned a[4]={across(sh.kv[tt]+col,520),across(sh.kv[tt]+col+8,520),
                       across(sh.kv[tt+8]+col,520),across(sh.kv[tt+8]+col+8,520)};
        float val[4]={};
        v41_mma_bf16(val,a,b);
        #pragma unroll
        for(int k=0;k<4;k++)v[j][k]=v[j][k]*alpha[k&1]+val[k];
    }
    __syncthreads();
}
template<int S,bool Skip>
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
        if(split<8)tile<false,Skip>(p,sh,split*16,qr,v);
        else tile<true,Skip>(p,sh,(split-8)*16,qr,v);
    }else{
        if(split<4){
            tile<false,Skip>(p,sh,split*32,qr,v);
            tile<false,Skip>(p,sh,split*32+16,qr,v);
        }
        tile<true,Skip>(p,sh,split*32,qr,v);
        tile<true,Skip>(p,sh,split*32+16,qr,v);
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
            const int col=warp*16+j*128+row+(k>>1)*8;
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
