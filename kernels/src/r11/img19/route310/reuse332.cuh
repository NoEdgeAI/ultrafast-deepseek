// Reuse the same eight exact integer keys for one or two nearby queries.
// The fallback kernel handles every nonrepresentable head or key. Keep the
// original BF16 dot, two weighted FMAs and shuffles for every output lane.
namespace gate317 {
template<int Q,int N,int Batch,int Code>
__global__ void several332(Bundle p,Record z,int first,int count,const U* masks){
    int warp=threadIdx.x/32, lane=threadIdx.x&31,t=lane&3,g=lane/4;
    int initial=blockIdx.x*Q*N;
    int rows[Q],begin[Q],end[Q];
    bool good[Q];
    U a[Q][2][4][4];
    float weight[Q][2][2];
    bool any=false;
    #pragma unroll
    for(int r=0;r<Q;r++){
        const int row=initial+((Code&1)?warp+r*N:warp*Q+r);
        rows[r]=row;
        good[r]=row<p.rows&&!z.qbad[row];
        any|=good[r];
        begin[r]=row<p.rows?max(0,p.start[row]):0;
        end[r]=row<p.rows?min(p.ends[row],p.width):0;
        if(good[r]){
            #pragma unroll
            for(int u=0;u<2;u++){
                int h0=u*16+g;
                #pragma unroll
                for(int j=0;j<2;j++){
                    weight[r][u][j]=__fmul_rn(p.w[row*p.sw+h0+j*8],z.qe[row*32+h0+j*8]);
                }
                #pragma unroll
                for(int j=0;j<4;j++){
                    const U*ptr=z.q+(row*32+h0)*32+j*8+t;
                    a[r][u][j][0]=ptr[0];a[r][u][j][1]=ptr[256];
                    a[r][u][j][2]=ptr[4];a[r][u][j][3]=ptr[260];
                }
            }
        }
    }
    if(!any)return;
    const int limit=min((blockIdx.y+1)*Batch,count/8);
    #pragma unroll 1
    for(int part=blockIdx.y*Batch;part<limit;part++){
        if(z.kbad[part])continue;
        uint2 k[4];
        #pragma unroll
        for(int j=0;j<4;j++)k[j]=z.k[(part*4+j)*32+lane];
        const int col=first+part*8;
        U valid=masks[part];
        auto key=*reinterpret_cast<const float2*>(z.ke+part*8+2*t);
        int acc[Q][2][4]={};
        #pragma unroll
        for(int j=0;j<4;j++){
            #pragma unroll
            for(int r=0;r<Q;r++){
                if(good[r]){
                    #pragma unroll
                    for(int u=0;u<2;u++)imul(acc[r][u],a[r][u][j],k[j]);
                }
            }
        }
        #pragma unroll
        for(int r=0;r<Q;r++){
            if(!good[r])continue;
            float value[2][2];
            #pragma unroll
            for(int u=0;u<2;u++){
                #pragma unroll
                for(int j=0;j<2;j++){
                    float hi=__int2float_rn(max(0,acc[r][u][j+2]));
                    float lo=__int2float_rn(max(0,acc[r][u][j]));
                    float x=__fmul_rn(hi,weight[r][u][1]);
                    float v=__fmaf_rn(lo,weight[r][u][0],x);
                    #pragma unroll
                    for(int d=16;d>=4;d/=2)v=__fadd_rn(v,__shfl_xor_sync(FULL,v,d));
                    value[u][j]=v;
                }
            }
            if(!g){
                float* output=p.dest+rows[r]*p.so;
                float v[2];
                #pragma unroll
                for(int j=0;j<2;j++){
                    int at=col+t*2+j;
                    bool yes=at>=begin[r]&&at<end[r]&&(valid&(U(1)<<(4*(t*2+j))));
                    float sum=__fadd_rn(value[0][j],value[1][j]);
                    float scaled=__fmul_rn(sum,j?key.y:key.x);
                    v[j]=yes?scaled:-CUDART_INF_F;
                }
                int idx=col+t*2;
                if((Code&2)&&idx+1<p.width&&!(uintptr_t(output)&7)){
                    *reinterpret_cast<float2*>(output+idx)=make_float2(v[0],v[1]);
                }else{
                    if(idx<p.width)output[idx]=v[0];
                    if(idx+1<p.width)output[idx+1]=v[1];
                }
            }
        }
    }
}
}
