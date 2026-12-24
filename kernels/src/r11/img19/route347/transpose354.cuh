// Swap the roles of keys and heads in integer MMA. Use the exact
// power-of-two eligibility checks and original BF16 fallback for all other
// rows. Pair the head accumulations in the same order as the forward scorer.
namespace gate317 {
template<int Warps,int Tile,int Layout>
__global__ void reversed354(Bundle p,Record z,int startKey,int count,const U* masks) {
    const int lane=threadIdx.x&31;
    const int g=lane>>2;
    const int t=lane&3;
    const int row=blockIdx.x*Warps+threadIdx.x/32;
    if(row>=p.rows || z.qbad[row])return;
    const int left=max(0,p.start[row]);
    const int right=min(p.ends[row],p.width);
    auto out=p.dest+row*p.so;
    uint2 query[4][4];
    float coef[4][2];
    #pragma unroll
    for (int h=0;h<4;h++){
        const int first=h*8;
        #pragma unroll
        for (int j=0;j<4;j++){
            const U* v=z.q+(row*32+first+g)*32+j*8+t;
            query[h][j]=make_uint2(v[0],v[4]);
        }
        #pragma unroll
        for(int c=0;c<2;c++){
            const int idx=first+2*t+c;
            coef[h][c]=__fmul_rn(p.w[row*p.sw+idx],z.qe[row*32+idx]);
        }
    }
    const int stop=min(int(blockIdx.y+1)*Tile,(count+15)>>4);
    #pragma unroll 1
    for(int pair=blockIdx.y*Tile;pair<stop;pair++){
        const int a=pair*2;
        const int b=a+(a+1<count/8);
        const bool firstGood=!z.kbad[a];
        const bool secondGood=(a!=b)&&!z.kbad[b];
        if(!firstGood&&!secondGood)continue;
        const int col=startKey+16*pair+g;
        const U mask0=masks[a],mask1=masks[b];
        const float scale0=z.ke[a*8+g],scale1=z.ke[b*8+g];
        int scores[4][4]={};
        #pragma unroll
        for(int j=0;j<4;j++){
            auto x=z.k[(a*4+j)*32+lane];
            auto y=z.k[(b*4+j)*32+lane];
            U keys[4]={x.x,y.x,x.y,y.y};
            #pragma unroll
            for(int h=0;h<4;h++)imul(scores[h],keys,query[h][j]);
        }
        float folded[2][2];
        #pragma unroll
        for(int side=0;side<2;side++){
            #pragma unroll
            for(int h=0;h<2;h++){
                float val[2];
                #pragma unroll
                for(int c=0;c<2;c++){
                    const int j=2*side+c;
                    auto hi=__int2float_rn(max(0,scores[2*h+1][j]));
                    auto lo=__int2float_rn(max(0,scores[2*h][j]));
                    float weighted=__fmul_rn(hi,coef[2*h+1][c]);
                    float v=__fmaf_rn(lo,coef[2*h][c],weighted);
                    v=__fadd_rn(v,__shfl_xor_sync(FULL,v,2));
                    v=__fadd_rn(v,__shfl_xor_sync(FULL,v,1));
                    val[c]=v;
                }
                folded[side][h]=__fadd_rn(val[0],val[1]);
            }
        }
        #pragma unroll
        for(int side=0;side<2;side++){
            int pos=col+8*side;
            bool valid=(pos>=left && pos<right && ((side?mask1:mask0)&(U(1)<<(4*g))));
            float total=__fadd_rn(folded[side][0],folded[side][1]);
            float v=__fmul_rn(total,side?scale1:scale0);
            if((Layout ? t==side : t==0) && (side?secondGood:firstGood) && pos<p.width)
                out[pos]=valid?v:-CUDART_INF_F;
        }
    }
}
}
