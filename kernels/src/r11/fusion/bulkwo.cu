#include <cuda/atomic>
// Native SM89 FP8. Each lane computes 2 x 2 outputs, preserving the
// reference K32 scaling, split order and final BF16 conversion.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
__device__ __forceinline__ float4 outer(uint4 a,uint32_t b0,uint32_t b1) {
    float4 d;float z=0.f;
    asm volatile(
     "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
     : "=f"(d.x),"=f"(d.y),"=f"(d.z),"=f"(d.w)
     : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1),"f"(z));
    return d;
}
__device__ __forceinline__ float scale32(int a,int b){
    return exp2f(float(a+b-254));
}

// Construct the normal interval. The reference CUDA exp2f can differ
// at exponent -127, so always keep that routine outside normal range.
__device__ __forceinline__ float e8pow(int a,int b) {
    int e=a+b-127;
    unsigned normal=(unsigned)e<<23;
    if((unsigned)(e-1)<254u)return __uint_as_float(normal);
    return scale32(a,b);
}
template<int Mode>
__device__ __forceinline__ float scaleop(int a,int b) {
    if constexpr(Mode&1) return e8pow(a,b);
    return scale32(a,b);
}
template<int SPLITS,int KB,bool INLINEQ,bool PARALLEL,int Mode,int SEND>
__global__ __launch_bounds__(SPLITS*32,1)
void mx89(const uint8_t* __restrict__ x,const uint8_t* __restrict__ xs,
          const uint4* __restrict__ weight,const uint16_t* __restrict__ ws,
          __nv_bfloat16* __restrict__ output,int m,int n,__nv_bfloat16* __restrict__ outgoing,unsigned* done) {
    const int t=threadIdx.x,warp=t>>5,lane=t&31;
    const int group=lane>>2,tid=lane&3;
    const int tile=blockIdx.x;
    float4 acc=make_float4(0,0,0,0);
    const int col=tid*2;
    const int row=group;
    const uint4* w=weight+tile*KB*32+lane;
    const uint16_t* s=ws+tile*KB*8+group;
    #pragma unroll
    for(int i=0;i<(KB+SPLITS-1)/SPLITS;i++){
        int k=warp+i*SPLITS;
        if(k<KB){
            uint4 a=w[k*32];int scale_a=s[k*8];
            uint32_t b0,b1;int b2,b3;
            if(INLINEQ){
                const auto* src=(const uint2*)((const __nv_bfloat16*)x+row*KB*32+k*32)+tid;
                uint2 b[2]={make_uint2(0,0),make_uint2(0,0)};
                if(row<m){b[0]=src[0];b[1]=src[4];}
                unsigned maxmag=0;
                if constexpr(Mode&2) {
                    unsigned p=__vmaxu2(b[0].x&0x7fff7fffu,b[0].y&0x7fff7fffu);
                    unsigned q=__vmaxu2(b[1].x&0x7fff7fffu,b[1].y&0x7fff7fffu);
                    unsigned both=__vmaxu2(p,q);
                    maxmag=max(both&0x7fffu,both>>16);
                } else {
                    #pragma unroll
                    for(int j=0;j<8;j++)maxmag=max(maxmag,unsigned(reinterpret_cast<unsigned short*>(b)[j])&0x7fffu);
                }
                maxmag=max(maxmag,__shfl_xor_sync(0xffffffffu,maxmag,1));
                maxmag=max(maxmag,__shfl_xor_sync(0xffffffffu,maxmag,2));
                // For BF16, ceil(log2(amax/448)) is a comparison at 1.75.
                // ceil(log2(1e-4/448)) == -22.
                int se=max(105,int(maxmag>>7)-8+int((maxmag&127)>96));
                b2=__shfl_sync(0xffffffffu,se,tid*8);
                b3=__shfl_sync(0xffffffffu,se,tid*8+4);
                float inverse=__int_as_float((254-se)<<23);
                unsigned short v[4];
                #pragma unroll
                for(int j=0;j<4;j++){
                    float2 pair=__bfloat1622float2(reinterpret_cast<__nv_bfloat162*>(b)[j]);
                    pair.x*=inverse;pair.y*=inverse;
                    v[j]=__nv_cvt_float2_to_fp8x2(pair,__NV_SATFINITE,__NV_E4M3);
                }
                b0=unsigned(v[0])|(unsigned(v[1])<<16);
                b1=unsigned(v[2])|(unsigned(v[3])<<16);
            }else{
            const uint32_t* src=(const uint32_t*)(x+row*KB*32+k*32)+tid;
            b0=row<m?src[0]:0;b1=row<m?src[4]:0;
            b2=col<m?xs[col*KB+k]:127;
            b3=col+1<m?xs[(col+1)*KB+k]:127;
            }
            float4 dot=outer(a,b0,b1);
            int a0=scale_a&255, a1=scale_a>>8;
            acc.x+=dot.x*scaleop<Mode>(a0,b2);
            acc.y+=dot.y*scaleop<Mode>(a0,b3);
            acc.z+=dot.z*scaleop<Mode>(a1,b2);
            acc.w+=dot.w*scaleop<Mode>(a1,b3);
        }
    }
    __shared__ float tmp[SPLITS][128];
    if(PARALLEL){
        tmp[warp][lane]=acc.x;tmp[warp][lane+32]=acc.y;
        tmp[warp][lane+64]=acc.z;tmp[warp][lane+96]=acc.w;
        __syncthreads();
        if(t<128){
            int r=(Mode&4)?t/16:col+((t>>5)&1);
            int off=tile*16+((Mode&4)?(t%16):group+(t>>6)*8);
            int slot=(Mode&4)?((t%8)*4+(r>>1)+(r&1)*32+(t&8)*8):t;
            float sum=0.f;
            #pragma unroll
            for(int i=0;i<SPLITS;i++)sum+=tmp[i][slot];
            if(r<m){
                auto v=__float2bfloat16_rn(sum);
                output[r*n+off]=v;
                if constexpr(SEND>0 && SEND<=2){
                    if(SEND==1||off<2560)outgoing[r*n+off]=v;
                }
            }
        }
    }else{
        reinterpret_cast<float4*>(tmp[warp])[lane]=acc;
        __syncthreads();
        if(warp==0){
            float4 res=make_float4(0,0,0,0);
            #pragma unroll
            for(int i=0;i<SPLITS;i++){
                float4 a=reinterpret_cast<float4*>(tmp[i])[lane];
                res.x+=a.x;res.y+=a.y;res.z+=a.z;res.w+=a.w;
            }
            int off=tile*16+group;
            if(col<m){output[col*n+off]=__float2bfloat16_rn(res.x);output[col*n+off+8]=__float2bfloat16_rn(res.z);}
            if(col+1<m){output[(col+1)*n+off]=__float2bfloat16_rn(res.y);output[(col+1)*n+off+8]=__float2bfloat16_rn(res.w);}
        }
    }
    if constexpr(SEND>=4){
        constexpr int cols=SEND*16;
        // Every tile has written the complete BF16 row fragment. Only the last
        // arrival in a consecutive tile group publishes a 128- to 1024-byte run.
        // Monotonic per-group counters are stream-ordered across replays.
        __shared__ unsigned last;
        int bucket=tile/SEND;
        __syncthreads();
        if(t==0){
            cuda::atomic_ref<unsigned,cuda::thread_scope_device> ref(done[bucket]);
            unsigned prior=ref.fetch_add(1,cuda::memory_order_acq_rel);
            last=((prior & (SEND-1))==SEND-1);
        }
        __syncthreads();
        if(last){
            for(int j=t;j<m*(cols/8);j+=SPLITS*32){
                int i=j/(cols/8);
                int elem=i*(n/8)+bucket*(cols/8)+j%(cols/8);
                reinterpret_cast<uint4*>(outgoing)[elem]=reinterpret_cast<uint4*>(output)[elem];
            }
        }
    }

}


#include "pipeline8.cu"
namespace wo11 {
using staged::local_get;
using staged::local_signal;
template<int N,int Style,int SEND>
__global__ void recv_wo(const Vec* __restrict__ x,Vec* __restrict__ y,
                  Region* h,unsigned* sequence,int rank,int n,int ntile,int weight,
                  int tweak,U* times){
    int tx=threadIdx.x;
    int i=blockIdx.x;
    int t=blockDim.x;
    unsigned id=sequence[i]+1;
    U ticket=(U(id)<<32)|n;
    auto mark=[&](int j){if(times&&tx==0){U stamp;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(stamp));times[i*8+j]=stamp;}};
    int first=4*(n/4*i/ntile);
    int last=4*(n/4*(i+1)/ntile);
    int groups=(last-first)/4;
    int den=leg(N,weight,N);
    int lo=first+4*(groups*leg(rank,weight,N)/den);
    int hi=first+4*(groups*leg(rank+1,weight,N)/den);
    Vec *buf=(Vec*)h->inputs[rank];
    Vec *out=(Vec*)h->output;
    unsigned *ready=sequence+32;
    mark(0);
    __syncthreads();
    if(tx==0)sequence[i]=id;
    if constexpr(Style==1||Style==2){
        // The previous stripe opens this one once its stores have been issued.
        if(i>=tweak&&tx==0){
            auto start=clock64();
            while(local_get(ready+i-tweak)!=id){
                if(clock64()-start>3500000000ULL){announce(&h->fault[rank],ticket);break;}
                __nanosleep(48);
            }
        }
    }else if constexpr(Style==3){
        if(i>0)__nanosleep(tweak*i);
    }else if constexpr(Style==4){
        if(i>0&&tx==0){
            auto begin=clock64();
            while(clock64()-begin<U(tweak)*i){__nanosleep(48);}
        }
    }
    __syncthreads();
    mark(1);
    for(int j=first+tx;j<last-(hi-lo);j+=t){
        int pos=j<lo?j:j+hi-lo;
        if constexpr(SEND==2){if(pos%640>=320)buf[pos]=x[pos];}
    }
    __syncthreads();
    mark(2);
    if constexpr(Style==1){
        if(tx==0)local_signal(ready+i,id);
    }
    if(tx==0)announce(&h->enter[2*i][rank],ticket);
    if constexpr(Style==2){
        if(tx==0)local_signal(ready+i,id);
    }
    if(tx<N&&tx!=rank)arrive(&h->enter[2*i][tx],ticket,&h->fault[rank]);
    __syncthreads();
    mark(3);
    for(int j=lo+tx;j<hi;j+=t){
        auto val=reduce_all<N>(x,h,rank,j);
        out[j]=val;y[j]=val;
    }
    __syncthreads();
    mark(4);
    if(tx==0)announce(&h->enter[2*i+1][rank],ticket);
    if(tx<N&&tx!=rank)arrive(&h->enter[2*i+1][tx],ticket,&h->fault[rank]);
    __syncthreads();
    mark(5);
    for(int j=first+tx;j<last-(hi-lo);j+=t){
        int pos=j<lo?j:j+hi-lo;
        y[pos]=out[pos];
    }
    if(times){__syncthreads();mark(6);}
}
}

extern "C" int mx(const uint8_t*,const uint8_t*,const uint8_t*,const uint8_t*,void*,int,int,int,int,int,cudaStream_t);
extern "C" int project_reduce(int variant,const void*x,const void*w,const void*ws,void*o,void*y,void*sh,unsigned*seq,int rank,int bytes,cudaStream_t st,Plan p){
    int m=bytes/10240;
    if(m<4||m>8||(p.nr!=8&&p.nr!=2)||bytes!=10240*m)return -11;
    Region*h=(Region*)sh;
    auto outrow=(__nv_bfloat16*)h->inputs[rank];
    #define MAT(S,FLAG) mx89<8,32,true,true,FLAG,S><<<320,256,0,st>>>((const uint8_t*)x,nullptr,(const uint4*)w,(const uint16_t*)ws,(__nv_bfloat16*)o,m,5120,outrow,seq+64)
    if(variant==0){
        int e=mx((const uint8_t*)x,nullptr,(const uint8_t*)w,(const uint8_t*)ws,o,m,5120,1024,8,1,st);
        if(e)return e;
    }else if(variant==1){MAT(0,4);}
    else if(variant==2){MAT(1,4);}
    else if(variant==3){MAT(2,4);}
    else if(variant==4){MAT(1,5);}
    else if(variant==5){MAT(4,4);}
    else if(variant==6){MAT(8,4);}
    else if(variant==7){MAT(16,4);}
    else if(variant==8){MAT(32,4);}
    else if(variant==9){MAT(64,4);}
    else return -21;
    if(variant<2)return advance(o,y,sh,sh,seq,rank,bytes,st,p,nullptr);
    #define B(N,S) wo11::recv_wo<N,0,S><<<p.send,p.threads,0,st>>>((const Vec*)o,(Vec*)y,h,seq,rank,bytes/16,p.send,p.tuning,p.recv,nullptr)
    if(variant==3){if(p.nr==2){B(2,2);}else{B(8,2);}}
    else{if(p.nr==2){B(2,1);}else{B(8,1);}}
    return int(cudaPeekAtLastError());
}
