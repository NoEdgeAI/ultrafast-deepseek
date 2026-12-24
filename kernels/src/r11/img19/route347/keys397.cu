// SM89 per-warp 32-head × 8-key indexer. No compression of logits.
// Four warp subrows are independent columns. Duplicate queries across
// warp tiles deliberately to avoid inter-warp synchronization.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <climits>
#include <math_constants.h>
using U=uint32_t;using C=uint8_t;
static constexpr U FULL=0xffffffffu;
__device__ __forceinline__ U bf(const U n,const U e){
    U v=n&7;
    U d=(v==0?0u:v==1?126u<<23:(126u<<23)+(v<<22))|((n&8u)<<28);
    float x=__fmul_rn(__uint_as_float(d),__uint_as_float(e<<23));
    return (U)__bfloat16_as_ushort(__float2bfloat16_rn(x));
}
template<int Mode>
__device__ __forceinline__ U expand(U b,U e){
    if constexpr(Mode==0)return bf(b&15,e)|(bf(b>>4,e)<<16);
    if(e<2||e>252) return bf(b&15,e)|(bf(b>>4,e)<<16);
    const U z=(b&15u)|((b&0xf0u)<<12);
    const U v=z&0x70007u;
    const U sign=(z&0x80008u)<<12;
    const U nonzero=(((v+0x70007u)&0x80008u)>>3)*65535u;
    const U high=(((v+0x60006u)&0x80008u)>>3)*65535u;
    return sign|((high&(v<<6))+(((e-1)*0x800080u)&nonzero));
}
struct Bundle{
    const U*q; const C*k; const float*w;
    const int*pages; const int*ends; const int*start; const int*cu;
    float*dest;
    int rows,width,sz,npage,blocks,sk,sw,so,sc;
};
__device__ __forceinline__ void dot(float *p,const U*a,U l,U r){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+f"(p[0]),"+f"(p[1]),"+f"(p[2]),"+f"(p[3])
        :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(l),"r"(r));
}

// One conversion per request and key, in tensor-core operand order.
// The workspace can be reused on the same stream after each window.
__global__ void keys270(Bundle p,int first,int count,uint4* packed,U* masks){
    const int at=blockIdx.x*blockDim.x+threadIdx.x;
    const int token_local=at/4;
    if(token_local>=count)return;
    const int t=threadIdx.x&3;
    const int col=first+token_local;
    const int ref=p.cu[0];
    const int64_t token=int64_t(col)-ref;
    int ix=token<0?-1:int(token/p.sz);
    const int page=col<p.width&&ix>=0&&ix<p.npage?p.pages[ix]:-1;
    const bool ok=unsigned(page)<unsigned(p.blocks);
    const int loc=ok?int(token%p.sz):0;
    const C*chunk=p.k+int64_t(ok?page:0)*int64_t(p.sk);
    const auto *pairs=(const uint16_t*)(chunk+loc*64);
    const U scales=ok?((const U*)(chunk+p.sz*64))[loc]:0;
    const U mask=__ballot_sync(FULL,ok);
    if((at&31)==0)masks[at/32]=mask;
    #pragma unroll
    for(int j=0;j<4;j++){
        U e=(scales>>(8*j))&255;
        U a=ok?pairs[j*8+t]:0,b=ok?pairs[j*8+t+4]:0;
        uint4 v=make_uint4(expand<1>(a&255,e),expand<1>(b&255,e),expand<1>(a>>8,e),expand<1>(b>>8,e));
        packed[(at/32*4+j)*32+(at&31)]=v;
    }
}
// Input tensors read as BF16. Use signed 8-bit operands only after exact
// scaling, range, and round-trip checks. Ineligible rows use scan270.
// One 128-element dot is bounded by 128*127^2 < 2^21 after this scaling.
// All intermediate sums share the same power-of-two unit.
namespace gate317{
struct Record {
    U* q; float* qe; U* qbad;
    uint2* k; float* ke; U* kbad;
    U* guard;U* stats;
};
__device__ __forceinline__ U magnitude(U v){
    return max(v&0x7fffu,(v>>16)&0x7fffu);
}
__device__ __forceinline__ U combine(U a,U b,U shift,bool &bad){
    const float inv=__uint_as_float((254-shift)<<23);
    const float c=__uint_as_float(shift<<23);
    U result=0;
    #pragma unroll
    for(int i=0;i<4;i++){
        U bits=((i<2?a:b)>>((i&1)*16))&65535u;
        float x=__uint_as_float(bits<<16);
        float scaled=__fmul_rn(x,inv);
        int n=__float2int_rn(scaled);
        bool fit=(n>=-127&&n<=127&&__fmul_rn(__int2float_rn(n),c)==x);
        bad=bad||!fit;
        result|=(U(n)&255)<<(i*8);
    }
    return result;
}
template<bool query> __global__ void pack(Bundle p,Record z,int count,const uint4* expanded){
    int item=blockIdx.x*blockDim.x+threadIdx.x;
    int id=item/4;
    if(id>=count)return;
    int lane=item&31,t=item&3;
    U largest=0;uint4 data[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        uint4 v;
        if constexpr(query){
            const auto* q=p.q+id*64+j*16+t*2;
            v=make_uint4(q[0],q[8],q[1],q[9]);
        }else v=expanded[(item/32*4+j)*32+lane];
        data[j]=v;
        largest=max(largest,max(max(magnitude(v.x),magnitude(v.y)),max(magnitude(v.z),magnitude(v.w))));
    }
    largest=max(largest,__shfl_xor_sync(FULL,largest,1));
    largest=max(largest,__shfl_xor_sync(FULL,largest,2));
    U top=largest?largest>>7:127;
    bool bad=top<95||top>159;
    U shift=bad?127:top-6;
    if constexpr(query){
        const U w=__float_as_uint(p.w[blockIdx.x*p.sw+threadIdx.x/4])&0x7fffffffu;
        if(w!=0&&(w<(111u<<23)||w>=(144u<<23)))bad=true;
    }
    float norm=__uint_as_float(shift<<23);
    #pragma unroll
    for(int j=0;j<4;j++){
        auto x=data[j];
        U a=combine(x.x,x.z,shift,bad);
        U b=combine(x.y,x.w,shift,bad);
        if constexpr(query){
            U* q=z.q+id*32+j*8+t;q[0]=a;q[4]=b;
        }else z.k[(item/32*4+j)*32+lane]=make_uint2(a,b);
    }
    if(!t)(query?z.qe:z.ke)[id]=norm;
    if constexpr(query){
        bool any=__syncthreads_or(bad);
        if(!threadIdx.x){
            z.qbad[id/32]=any;
            if(any){atomicOr(z.guard,1);if(z.stats)atomicAdd(z.stats,1);}
        }
    }else{
        U mask=__ballot_sync(FULL,bad);
        if(lane==0){
            z.kbad[item/32]=mask;
            if(mask){atomicOr(z.guard,2);if(z.stats)atomicAdd(z.stats+1,1);}
        }
    }
}
template<int Style>
__global__ void both397(Bundle p,Record z,int first,int count,uint4* packed,U* masks){
    const int at=blockIdx.x*blockDim.x+threadIdx.x;
    int item=at;
    int id=at/4;
    int lane=at&31;
    const int token_local=at/4;
    if(token_local>=count)return;
    const int t=threadIdx.x&3;
    const int col=first+token_local;
    const int ref=p.cu[0];
    const int64_t token=int64_t(col)-ref;
    int ix=token<0?-1:int(token/p.sz);
    const int page=col<p.width&&ix>=0&&ix<p.npage?p.pages[ix]:-1;
    const bool ok=unsigned(page)<unsigned(p.blocks);
    const int loc=ok?int(token%p.sz):0;
    const C*chunk=p.k+int64_t(ok?page:0)*int64_t(p.sk);
    const auto *pairs=(const uint16_t*)(chunk+loc*64);
    const U scales=ok?((const U*)(chunk+p.sz*64))[loc]:0;
    const U mask=__ballot_sync(FULL,ok);
    if((at&31)==0)masks[at/32]=mask;
    constexpr bool query=false;
    U largest=0;
    uint4 data[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        U e=(scales>>(8*j))&255;
        U a=ok?pairs[j*8+t]:0,b=ok?pairs[j*8+t+4]:0;
        uint4 v=make_uint4(expand<1>(a&255,e),expand<1>(b&255,e),expand<1>(a>>8,e),expand<1>(b>>8,e));
        data[j]=v;
        if constexpr(Style!=1)packed[(at/32*4+j)*32+(at&31)]=v;
        largest=max(largest,max(max(magnitude(v.x),magnitude(v.y)),max(magnitude(v.z),magnitude(v.w))));
    }
    largest=max(largest,__shfl_xor_sync(FULL,largest,1));
    largest=max(largest,__shfl_xor_sync(FULL,largest,2));
    U top=largest?largest>>7:127;
    bool bad=top<95||top>159;
    U shift=bad?127:top-6;
    if constexpr(query){
        const U w=__float_as_uint(p.w[blockIdx.x*p.sw+threadIdx.x/4])&0x7fffffffu;
        if(w!=0&&(w<(111u<<23)||w>=(144u<<23)))bad=true;
    }
    float norm=__uint_as_float(shift<<23);
    #pragma unroll
    for(int j=0;j<4;j++){
        auto x=data[j];
        if constexpr(Style==1)packed[(at/32*4+j)*32+(at&31)]=x;
        U a=combine(x.x,x.z,shift,bad);
        U b=combine(x.y,x.w,shift,bad);
        if constexpr(query){
            U* q=z.q+id*32+j*8+t;q[0]=a;q[4]=b;
        }else z.k[(item/32*4+j)*32+lane]=make_uint2(a,b);
    }
    if(!t)(query?z.qe:z.ke)[id]=norm;
    if constexpr(query){
        bool any=__syncthreads_or(bad);
        if(!threadIdx.x){
            z.qbad[id/32]=any;
            if(any){atomicOr(z.guard,1);if(z.stats)atomicAdd(z.stats,1);}
        }
    }else{
        U mask=__ballot_sync(FULL,bad);
        if(lane==0){
            z.kbad[item/32]=mask;
            if(mask){atomicOr(z.guard,2);if(z.stats)atomicAdd(z.stats+1,1);}
        }
    }
}

__device__ __forceinline__ void imul(int*acc,const U*a,uint2 b){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+r"(acc[0]),"+r"(acc[1]),"+r"(acc[2]),"+r"(acc[3])
        :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b.x),"r"(b.y));
}
template<int NR,int Batch,int FastScale>
__global__ void scan(Bundle p,Record z,int first,int count,const U *masks){
    const int row=blockIdx.x*NR+threadIdx.x/32;
    const int lane=threadIdx.x%32,t=lane%4,g=lane/4;
    if(row>=p.rows||z.qbad[row])return;
    const int begin=max(0,p.start[row]),stop=min(p.ends[row],p.width);
    float*output=p.dest+row*p.so;
    U a[2][4][4];
    float weights[2][2],mult[2][2];
    #pragma unroll
    for(int u=0;u<2;u++){
        int h0=u*16+g;
        #pragma unroll
        for(int j=0;j<2;j++){
            weights[u][j]=p.w[row*p.sw+h0+8*j];
            mult[u][j]=z.qe[row*32+h0+8*j];
            if constexpr(FastScale) weights[u][j]=__fmul_rn(weights[u][j],mult[u][j]);
        }
        #pragma unroll
        for(int j=0;j<4;j++){
            const U*ptr=z.q+(row*32+h0)*32+j*8+t;
            a[u][j][0]=ptr[0];a[u][j][1]=ptr[256];
            a[u][j][2]=ptr[4];a[u][j][3]=ptr[260];
        }
    }
    const int limit=min((blockIdx.y+1)*Batch,count/8);
    #pragma unroll 1
    for(int part=blockIdx.y*Batch;part<limit;part++){
        if(z.kbad[part])continue;
        const int col=first+part*8;
        U valid=masks[part];
        uint2 k[4];
        #pragma unroll
        for(int j=0;j<4;j++)k[j]=z.k[(part*4+j)*32+lane];
        auto key=*reinterpret_cast<const float2*>(z.ke+part*8+2*t);
        int acc[2][4]={};float value[2][2];
        #pragma unroll
        for(int j=0;j<4;j++){
            #pragma unroll
            for(int u=0;u<2;u++)imul(acc[u],a[u][j],k[j]);
        }
        #pragma unroll
        for(int u=0;u<2;u++){
            #pragma unroll
            for(int j=0;j<2;j++){
                float sk=j?key.y:key.x;
                float high=__int2float_rn(max(0,acc[u][j+2]));
                float low=__int2float_rn(max(0,acc[u][j]));
                if constexpr(!FastScale){
                    high=__fmul_rn(high,__fmul_rn(sk,mult[u][1]));
                    low=__fmul_rn(low,__fmul_rn(sk,mult[u][0]));
                }
                float x=__fmul_rn(high,weights[u][1]);
                float v=__fmaf_rn(low,weights[u][0],x);
                #pragma unroll
                for(int d=16;d>=4;d/=2)v=__fadd_rn(v,__shfl_xor_sync(FULL,v,d));
                value[u][j]=v;
            }
        }
        if(!g){
            #pragma unroll
            for(int j=0;j<2;j++){
                int at=col+t*2+j;
                bool yes=at>=begin&&at<stop&&(valid&(U(1)<<(4*(t*2+j))));
                float v=__fadd_rn(value[0][j],value[1][j]);
                if constexpr(FastScale)v=__fmul_rn(v,j?key.y:key.x);
                if(at<p.width)output[at]=yes?v:-CUDART_INF_F;
            }
        }
    }
}
}

template<int Rows,int Batch>
__global__ void fallback317(Bundle p,gate317::Record z,int first,int count,const uint4*__restrict__ packed,const U*__restrict__ masks){
    const int row=blockIdx.x*Rows+(threadIdx.x/32);
    if(row>=p.rows)return;
    static_assert(Batch==32);
    const bool qslow=z.qbad[row]!=0;
    const int slot=blockIdx.y*32+(threadIdx.x%32);
    bool bad=slot<count/8 && (qslow||z.kbad[slot]);
    U left=__ballot_sync(FULL,bad);
    if(!left)return;
    const int lane=threadIdx.x%32,t=lane%4,g=lane/4;
    const int begin=max(0,p.start[row]),stop=min(p.ends[row],p.width);
    float*output=p.dest+row*p.so;
    U a[2][8][4];
    float weights[2][2];
    const U*qr=p.q+row*2048;
    #pragma unroll
    for(int m=0;m<2;m++){
        const int h0=g+m*16;
        weights[m][0]=p.w[row*p.sw+h0];
        weights[m][1]=p.w[row*p.sw+h0+8];
        #pragma unroll
        for(int j=0;j<8;j++){
            // KWidth=4 in the SM89 Triton reference. Its two MMA operations
            // consume the even 32-bit pairs first, then the odd ones.
            const U*ptr=qr+h0*64+(j/2)*16+(j&1)+2*t;
            a[m][j][0]=ptr[0];a[m][j][1]=ptr[512];
            a[m][j][2]=ptr[8];a[m][j][3]=ptr[520];
        }
    }

    #pragma unroll 1
    while(left){
        const int part=blockIdx.y*32+__ffs(left)-1;
        left&=left-1;
        const int col=first+part*8;
        U validKeys=masks[part];
        uint4 kv[4];
        #pragma unroll
        for(int j=0;j<4;j++)kv[j]=packed[(part*4+j)*32+lane];
        float acc[2][4]={{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
        #pragma unroll
        for(int j=0;j<4;j++){
            #pragma unroll
            for(int m=0;m<2;m++){
                dot(acc[m],a[m][2*j],kv[j].x,kv[j].y);
                dot(acc[m],a[m][2*j+1],kv[j].z,kv[j].w);
            }
        }
        float value[2][2];
        #pragma unroll
        for(int m=0;m<2;m++){
            #pragma unroll
            for(int j=0;j<2;j++){
                float x=__fmul_rn(fmaxf(acc[m][j+2],0.f),weights[m][1]);
                float v=__fmaf_rn(fmaxf(acc[m][j],0.f),weights[m][0],x);
                #pragma unroll
                for(int d=16;d>=4;d/=2)v=__fadd_rn(v,__shfl_xor_sync(FULL,v,d));
                value[m][j]=v;
            }
        }

        if(g==0){
            #pragma unroll
            for(int j=0;j<2;j++){
                const int at=col+t*2+j;
                const bool valid=at>=begin&&at<stop&&(validKeys & (U(1)<<(4*(t*2+j))));
                if(at<p.width)output[at]=valid?__fadd_rn(value[0][j],value[1][j]):-CUDART_INF_F;
            }
        }
    }
}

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

extern "C" int guarded397(const U*q,const C*k,const float*w,const int*pages,const int*ends,const int*start,const int*cu,
  float*out,uint4*scratch,U*stats,int rows,int width,int sz,int np,int blocks,int sk,int sw,int so,int window,int option,cudaStream_t st){
    if(!q||!k||!w||!pages||!ends||!out||!start||!cu||!scratch||window<256||window%256||window>524288||
       rows<1||rows>4096||width<1||width>1048576||np<1||blocks<1||(sz!=64&&sz!=128)||sk<68*sz||sw<32||so<width||sw>INT_MAX/rows||so>INT_MAX/rows||
       (sk&15)||(uintptr_t(k)&15)||(uintptr_t(scratch)&15)||int64_t(blocks)*sk>=(int64_t(1)<<35)||option<0||option>=24)return -1;
    Bundle p={q,k,w,pages,ends,start,cu,out,rows,width,sz,np,blocks,sk,sw,so,0};
    U* masks=(U*)(scratch+window*16);
    using namespace gate317;
    U* ptr=masks+window/8;
    Record z;
    z.k=reinterpret_cast<uint2*>(ptr);ptr+=window*32;
    z.ke=reinterpret_cast<float*>(ptr);ptr+=window;
    z.kbad=ptr;ptr+=window/8;
    z.q=ptr;ptr+=rows*1024;
    z.qe=reinterpret_cast<float*>(ptr);ptr+=rows*32;
    z.qbad=ptr;ptr+=rows;
    z.guard=ptr;z.stats=stats;
    if((uintptr_t(z.q)&15u)||(uintptr_t(z.k)&15u))return -7;
    auto err=cudaMemsetAsync(z.guard,0,4,st);if(err)return int(err);
    pack<true><<<rows,128,0,st>>>(p,z,rows*32,nullptr);
    for(int offset=0;offset<width;offset+=window){
        int count=(min(width-offset,window)+7)&~7;
        switch(option){
        case 0:
            both397<0><<<(count*4+63)/64,64,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<4,32,1,2><<<dim3((rows+3)/4,(count+511)/512),128,0,st>>>(p,z,offset,count,masks);
            break;
        case 1:
            both397<0><<<(count*4+127)/128,128,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<4,32,1,2><<<dim3((rows+3)/4,(count+511)/512),128,0,st>>>(p,z,offset,count,masks);
            break;
        case 2:
            both397<0><<<(count*4+255)/256,256,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<4,32,1,2><<<dim3((rows+3)/4,(count+511)/512),128,0,st>>>(p,z,offset,count,masks);
            break;
        case 3:
            both397<0><<<(count*4+511)/512,512,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<4,32,1,2><<<dim3((rows+3)/4,(count+511)/512),128,0,st>>>(p,z,offset,count,masks);
            break;
        case 4:
            both397<0><<<(count*4+63)/64,64,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<8,32,1,2><<<dim3((rows+7)/8,(count+511)/512),256,0,st>>>(p,z,offset,count,masks);
            break;
        case 5:
            both397<0><<<(count*4+127)/128,128,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<8,32,1,2><<<dim3((rows+7)/8,(count+511)/512),256,0,st>>>(p,z,offset,count,masks);
            break;
        case 6:
            both397<0><<<(count*4+255)/256,256,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<8,32,1,2><<<dim3((rows+7)/8,(count+511)/512),256,0,st>>>(p,z,offset,count,masks);
            break;
        case 7:
            both397<0><<<(count*4+511)/512,512,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<8,32,1,2><<<dim3((rows+7)/8,(count+511)/512),256,0,st>>>(p,z,offset,count,masks);
            break;
        case 8:
            both397<1><<<(count*4+63)/64,64,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<4,32,1,2><<<dim3((rows+3)/4,(count+511)/512),128,0,st>>>(p,z,offset,count,masks);
            break;
        case 9:
            both397<1><<<(count*4+127)/128,128,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<4,32,1,2><<<dim3((rows+3)/4,(count+511)/512),128,0,st>>>(p,z,offset,count,masks);
            break;
        case 10:
            both397<1><<<(count*4+255)/256,256,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<4,32,1,2><<<dim3((rows+3)/4,(count+511)/512),128,0,st>>>(p,z,offset,count,masks);
            break;
        case 11:
            both397<1><<<(count*4+511)/512,512,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<4,32,1,2><<<dim3((rows+3)/4,(count+511)/512),128,0,st>>>(p,z,offset,count,masks);
            break;
        case 12:
            both397<1><<<(count*4+63)/64,64,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<8,32,1,2><<<dim3((rows+7)/8,(count+511)/512),256,0,st>>>(p,z,offset,count,masks);
            break;
        case 13:
            both397<1><<<(count*4+127)/128,128,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<8,32,1,2><<<dim3((rows+7)/8,(count+511)/512),256,0,st>>>(p,z,offset,count,masks);
            break;
        case 14:
            both397<1><<<(count*4+255)/256,256,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<8,32,1,2><<<dim3((rows+7)/8,(count+511)/512),256,0,st>>>(p,z,offset,count,masks);
            break;
        case 15:
            both397<1><<<(count*4+511)/512,512,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<8,32,1,2><<<dim3((rows+7)/8,(count+511)/512),256,0,st>>>(p,z,offset,count,masks);
            break;
        case 16:
            both397<0><<<(count*4+63)/64,64,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<4,16,1,2><<<dim3((rows+3)/4,(count+255)/256),128,0,st>>>(p,z,offset,count,masks);
            break;
        case 17:
            both397<0><<<(count*4+127)/128,128,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<4,16,1,2><<<dim3((rows+3)/4,(count+255)/256),128,0,st>>>(p,z,offset,count,masks);
            break;
        case 18:
            both397<0><<<(count*4+255)/256,256,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<4,16,1,2><<<dim3((rows+3)/4,(count+255)/256),128,0,st>>>(p,z,offset,count,masks);
            break;
        case 19:
            both397<0><<<(count*4+511)/512,512,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<4,16,1,2><<<dim3((rows+3)/4,(count+255)/256),128,0,st>>>(p,z,offset,count,masks);
            break;
        case 20:
            both397<0><<<(count*4+63)/64,64,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<8,16,1,2><<<dim3((rows+7)/8,(count+255)/256),256,0,st>>>(p,z,offset,count,masks);
            break;
        case 21:
            both397<0><<<(count*4+127)/128,128,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<8,16,1,2><<<dim3((rows+7)/8,(count+255)/256),256,0,st>>>(p,z,offset,count,masks);
            break;
        case 22:
            both397<0><<<(count*4+255)/256,256,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<8,16,1,2><<<dim3((rows+7)/8,(count+255)/256),256,0,st>>>(p,z,offset,count,masks);
            break;
        case 23:
            both397<0><<<(count*4+511)/512,512,0,st>>>(p,z,offset,count,scratch,masks);
            gate317::grouped389<8,16,1,2><<<dim3((rows+7)/8,(count+255)/256),256,0,st>>>(p,z,offset,count,masks);
            break;
        }
        fallback317<4,32><<<dim3((rows+3)/4,(count+255)/256),128,0,st>>>(p,z,offset,count,scratch,masks);
    }
    return int(cudaPeekAtLastError());
}
