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
template<int Rows,int Batch>
__global__ void scan270(Bundle p,int first,int count,const uint4*__restrict__ packed,const U*__restrict__ masks){
    const int row=blockIdx.x*Rows+(threadIdx.x/32);
    if(row>=p.rows)return;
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

    const int limit=min((blockIdx.y+1)*Batch,count/8);
    #pragma unroll 1
    for(int part=blockIdx.y*Batch;part<limit;part++){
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
// Scratch requirement = window*(256 bytes plus 1 bitmask/8 columns).
extern "C" int scanPrefill287(const U*q,const C*k,const float*w,const int*pages,const int*ends,const int*start,const int*cu,
  float*out,uint4*scratch,int rows,int width,int sz,int np,int blocks,int sk,int sw,int so,int window,int option,cudaStream_t st){
    if(!q||!k||!w||!pages||!ends||!out||!start||!cu||!scratch||window<256||window%256||window>524288||
       rows<1||rows>4096||width<1||width>1048576||np<1||blocks<1||(sz!=64&&sz!=128)||sk<68*sz||sw<32||so<width||sw>INT_MAX/rows||so>INT_MAX/rows||
       (sk&15)||(uintptr_t(k)&15)||(uintptr_t(scratch)&15)||int64_t(blocks)*sk>=(int64_t(1)<<35)||option<0||option>=12)return -1;
    Bundle p={q,k,w,pages,ends,start,cu,out,rows,width,sz,np,blocks,sk,sw,so,0};
    U *masks=(U*)(scratch+window*16);
    for(int offset=0;offset<width;offset+=window){
        const int count=(min(width-offset,window)+7)&~7;
        keys270<<<(count*4+127)/128,128,0,st>>>(p,offset,count,scratch,masks);
        #define GO270(ID,R,B) case ID:scan270<R,B><<<dim3((rows+R-1)/R,(count+B*8-1)/(B*8)),R*32,0,st>>>(p,offset,count,scratch,masks);break
        switch(option){
             GO270(0,2,4);GO270(1,2,8);GO270(2,2,16);GO270(3,2,32);
             GO270(4,4,4);GO270(5,4,8);GO270(6,4,16);GO270(7,4,32);
             GO270(8,8,4);GO270(9,8,8);GO270(10,8,16);GO270(11,8,32);
        }
        #undef GO270
    }
    return int(cudaPeekAtLastError());
}
