// Keep the signed MMA products, FP32 pair weights and addition tree.
// A warp can service two independent queries with each cache-line load.
namespace gate317 {
template<int Style>
__device__ __forceinline__ float combine389(float first,float second,int toggle) {
    int t=threadIdx.x&3;
    bool low=(t&toggle)==0;
    float other=low?second:first;
    float own=low?first:second;
    float remote=__shfl_xor_sync(FULL,other,toggle);
    return __fadd_rn(own,remote);
}

template<int Style>
__device__ __forceinline__ float fold389(const int (&acc)[4][4],const float (&w)[4][2],
                                          int side,int t) {
    float terms[2][2];
    #pragma unroll
    for(int h=0;h<2;h++) {
        #pragma unroll
        for(int c=0;c<2;c++) {
            int index=2*side+c;
            float y=__int2float_rn(max(0,acc[h*2+1][index]));
            float x=__int2float_rn(max(0,acc[h*2][index]));
            float hi=__fmul_rn(y,w[h*2+1][c]);
            terms[h][c]=__fmaf_rn(x,w[h*2][c],hi);
        }
    }
    if constexpr(Style==0) {
        #pragma unroll
        for(int j=0;j<4;j++) {
            float v=terms[j/2][j%2];
            v=__fadd_rn(v,__shfl_xor_sync(FULL,v,2));
            terms[j/2][j%2]=__fadd_rn(v,__shfl_xor_sync(FULL,v,1));
        }
        return __fadd_rn(__fadd_rn(terms[0][0],terms[0][1]),__fadd_rn(terms[1][0],terms[1][1]));
    } else if constexpr(Style==1) {
        float p=combine389<1>(terms[0][0],terms[0][1],2);
        float q=combine389<1>(terms[1][0],terms[1][1],2);
        float r=combine389<1>(p,q,1);
        r=__fadd_rn(r,__shfl_xor_sync(FULL,r,2));
        return __fadd_rn(r,__shfl_xor_sync(FULL,r,1));
    } else {
        float p=combine389<2>(terms[0][0],terms[1][0],2);
        float q=combine389<2>(terms[0][1],terms[1][1],2);
        float r=combine389<2>(p,q,1);
        r=__fadd_rn(r,__shfl_xor_sync(FULL,r,1));
        return __fadd_rn(r,__shfl_xor_sync(FULL,r,2));
    }
}

template<int Warps,int Tile,int Rows,int Style>
__global__ void grouped389(Bundle p,Record z,int startKey,int count,const U* masks) {
    int lane=threadIdx.x&31, g=lane>>2, t=lane&3;
    int first=(blockIdx.x*Warps+threadIdx.x/32)*Rows;
    if(first>=p.rows)return;
    bool ok[Rows];
    int left[Rows],right[Rows];
    uint2 query[Rows][4][4];
    float coef[Rows][4][2];
    bool any=false;
    #pragma unroll
    for(int i=0;i<Rows;i++){
        int row=min(p.rows-1,first+i);
        ok[i]=first+i<p.rows && !z.qbad[row];
        any|=ok[i];
        left[i]=max(0,p.start[row]);
        right[i]=min(p.ends[row],p.width);
        #pragma unroll
        for(int h=0;h<4;h++){
            #pragma unroll
            for(int j=0;j<4;j++){
                const U* v=z.q+(row*32+h*8+g)*32+j*8+t;
                query[i][h][j]=make_uint2(v[0],v[4]);
            }
            #pragma unroll
            for(int c=0;c<2;c++){
                int o=h*8+t*2+c;
                coef[i][h][c]=__fmul_rn(p.w[row*p.sw+o],z.qe[row*32+o]);
            }
        }
    }
    if(!any)return;
    int stop=min(int(blockIdx.y+1)*Tile,(count+15)>>4);
    #pragma unroll 1
    for(int pair=blockIdx.y*Tile;pair<stop;pair++){
        const int a=pair*2;
        const int b=a+(a+1<count/8);
        bool goodA=!z.kbad[a];
        bool goodB=(a!=b)&&!z.kbad[b];
        if(!goodA&&!goodB)continue;
        int col=startKey+16*pair+g;
        U maskA=masks[a],maskB=masks[b];
        float scaleA=z.ke[a*8+g],scaleB=z.ke[b*8+g];
        int scores[Rows][4][4]={};
        #pragma unroll
        for(int j=0;j<4;j++) {
            auto x=z.k[(a*4+j)*32+lane];
            auto y=z.k[(b*4+j)*32+lane];
            U keys[4]={x.x,y.x,x.y,y.y};
            #pragma unroll
            for(int i=0;i<Rows;i++) {
                #pragma unroll
                for(int h=0;h<4;h++) imul(scores[i][h],keys,query[i][h][j]);
            }
        }
        #pragma unroll
        for(int i=0;i<Rows;i++){
            #pragma unroll
            for(int side=0;side<2;side++) {
                int pos=col+side*8;
                bool valid=pos>=left[i] && pos<right[i] && ((side?maskB:maskA)&(1u<<(4*g)));
                float v=fold389<Style>(scores[i],coef[i],side,t);
                float result=__fmul_rn(v,side?scaleB:scaleA);
                if(t==2*i+side && ok[i] && (side?goodB:goodA) && pos<p.width)
                    p.dest[(first+i)*p.so+pos]=valid?result:-CUDART_INF_F;
            }
        }
    }
}
}
