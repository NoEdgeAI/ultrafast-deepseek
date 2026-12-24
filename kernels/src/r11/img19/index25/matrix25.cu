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
template<int Mode> __global__ void codes(U*dst){
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    dst[j]=expand<Mode>(j&255,j>>8);
}
extern "C" int indexCodes25(U*dst,int mode,cudaStream_t st){
    if(!dst||mode<0||mode>1)return -1;
    if(mode==0)codes<0><<<256,256,0,st>>>(dst);
    else codes<1><<<256,256,0,st>>>(dst);
    return cudaPeekAtLastError();
}
struct Bundle{
    const U*q; const C*k; const float*w;
    const int*pages; const int*ends; const int*cand; const int*limit;
    float*dest;
    int rows,width,sz,npage,blocks,sk,sw,so,sc;
};
__device__ __forceinline__ void dot(float *p,const U*a,U l,U r){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+f"(p[0]),"+f"(p[1]),"+f"(p[2]),"+f"(p[3])
        :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(l),"r"(r));
}
template<int V>__device__ __forceinline__ U pack4(uint4 p,int c){
    if constexpr(V==1){
        return __byte_perm(c<2?p.x:p.y,c<2?p.z:p.w,0x5410+(c&1)*0x2222);
    }
    return 0;
}
template<bool Sparse,int Mode,int Vector>
__global__ void width25(Bundle p){
    const int row=blockIdx.y;
    int lane=threadIdx.x%32,t=lane%4,g=lane/4;
    const int unit=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const int total=(gridDim.x*blockDim.x)/32;
    const int end=p.ends[row];
    const int stop=min(max(0,Sparse?p.limit[row]:end),p.width);
    const int tail=(stop+7)&~7;
    float*output=p.dest+row*p.so;
    for(int col=tail+unit*32+lane;col<p.width;col+=total*32)output[col]=-CUDART_INF_F;
    if(unit*8>=stop)return;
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
    for(int col=unit*8;col<stop;col+=total*8){
        int base=col;
        if constexpr(Sparse){
            const int block=p.cand[row*p.sc+col/8];
            base=(unsigned(block)<131072u)?block*8:-16;
        }
        const int ix=base/p.sz;
        const int page=base>=0&&ix<p.npage?p.pages[ix]:-1;
        const bool allowed=unsigned(page)<unsigned(p.blocks);
        const int token=base+g;
        const int number=allowed?min(8,max(0,end-base)):0;
        const bool read_key=allowed && g<number && col+g<stop;
        const int local=read_key?token%p.sz:0;
        const C*chunk=p.k+(allowed?page:0)*p.sk;
        const C*packed=chunk+local*64;
        const U scales=read_key?((const U*)(chunk+p.sz*64))[local]:0;
        float acc[2][4]={{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
        U by[16];
        if constexpr(Vector==1){
            const uint4 self=read_key?((const uint4*)packed)[t]:make_uint4(0,0,0,0);
            U laneWords[4];
            #pragma unroll
            for(int i=0;i<4;i++)laneWords[i]=pack4<1>(self,i);
            // Transpose the 4x4 arrays of bytes in each four-lane team.
            #pragma unroll
            for(int bit=1;bit<=2;bit*=2){
                U tmp[4];
                #pragma unroll
                for(int i=0;i<4;i++){
                    U from=__shfl_xor_sync(FULL,laneWords[i^bit],bit);
                    tmp[i]=(((i^t)&bit)!=0)?from:laneWords[i];
                }
                #pragma unroll
                for(int i=0;i<4;i++)laneWords[i]=tmp[i];
            }
            #pragma unroll
            for(int i=0;i<4;i++){
                U val=laneWords[i];
                by[4*i]=val&255;by[4*i+1]=(val>>16)&255;
                by[4*i+2]=(val>>8)&255;by[4*i+3]=val>>24;
            }
        }else{
            #pragma unroll
            for(int j=0;j<4;j++){
                const auto* pairs=(const uint16_t*)packed;
                U lo=read_key?pairs[8*j+t]:0,hi=read_key?pairs[8*j+t+4]:0;
                by[j*4+0]=lo&255u;by[j*4+2]=lo>>8;
                by[j*4+1]=hi&255u;by[j*4+3]=hi>>8;
            }
        }
        #pragma unroll
        for(int j=0;j<8;j++){
            U e=(scales>>(8*(j/2)))&255;
            U l=expand<Mode>(by[2*j],e),r=expand<Mode>(by[2*j+1],e);
            #pragma unroll
            for(int m=0;m<2;m++)dot(acc[m],a[m][j],l,r);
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
                const bool valid=t*2+j<number&&at<stop;
                if(at<p.width)output[at]=valid?__fadd_rn(value[0][j],value[1][j]):-CUDART_INF_F;
            }
        }
    }
}
extern "C" int indexWarp25(const U*q,const C*k,const float*w,const int*pages,const int*ends,const int*cand,const int*limit,
              float*out,int rows,int width,int sz,int np,int blocks,int sk,int sw,int so,int sc,int mode,int nt,int nwarps,cudaStream_t st){
    if(!q||!k||!w||!pages||!ends||!out||bool(cand)!=bool(limit)||(cand&&(sc<2048||width!=16384))||
       rows<1||rows>8||width<1||width>1048576||np<1||blocks<1||(sz!=64&&sz!=128)||sk<68*sz||sw<32||so<width||sw>INT_MAX/rows||so>INT_MAX/rows||sc>INT_MAX/rows||
       (sk&15)||(uintptr_t(k)&15)||blocks>INT_MAX/sk||nt<32||nt>512||nt%32||nwarps<64||nwarps>65536||mode<0||mode>2)return -1;
    const dim3 grid((nwarps+nt/32-1)/(nt/32),rows);
    Bundle p={q,k,w,pages,ends,cand,limit,out,rows,width,sz,np,blocks,sk,sw,so,sc};
    #define RUN25(C) if(mode==0)width25<C,0,0><<<grid,nt,0,st>>>(p);else if(mode==1)width25<C,1,0><<<grid,nt,0,st>>>(p);else width25<C,1,1><<<grid,nt,0,st>>>(p)
    if(cand){RUN25(true);}else{RUN25(false);}
    #undef RUN25
    return cudaPeekAtLastError();
}
