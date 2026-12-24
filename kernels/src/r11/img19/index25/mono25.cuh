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
