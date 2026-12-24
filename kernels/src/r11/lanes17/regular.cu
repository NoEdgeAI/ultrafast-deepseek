// Isolated communication experiment. Host pages are private to one fixed
// shape, plan and group. Do not mix different mailbox owners or packet modes.
// Each compact naturally-aligned uint64 carries all four BF16 bit patterns
// plus its generation in the common case. Exceptional values publish a side
// record first using release/acquire. Every producer refreshes every live slot.
#include "joint.cu"
namespace lanes17{
using b=__nv_bfloat16;
using u=unsigned;
static constexpr U low48=0xffffffffffffULL;
__device__ __forceinline__ void put(U*p,U v){
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;"::"l"(p),"l"(v):"memory");
}
__device__ __forceinline__ U peek(const U*p){
    U t;asm volatile("ld.relaxed.sys.global.u64 %0,[%1];":"=l"(t):"l"(p):"memory");return t;
}
__device__ __forceinline__ U acquire(const U*p){
    U t;asm volatile("ld.acquire.sys.global.u64 %0,[%1];":"=l"(t):"l"(p):"memory");return t;
}
__device__ __forceinline__ void publish(U*p,U v){
    asm volatile("st.release.sys.global.u64 [%0], %1;"::"l"(p),"l"(v):"memory");
}
__device__ __forceinline__ u compact(u t){return (t&0x7ffu)|((t>>4)&0x7ff800u)|((t>>8)&0x800000u);}
__device__ __forceinline__ u expand(u t,u cut){
    return lossless::back<false>((t&0xfffu)|((t<<4)&0x0fff0000u),0,cut);
}
__device__ __forceinline__ u envelope(uint2 x){
    u a=(x.x>>7)&0xff00ffu,b=(x.y>>7)&0xff00ffu;
    u top=__vmaxu2(a,b),bottom=__vminu2(a,b);
    u hi=max(top>>16,top&255),lo=min(bottom>>16,bottom&255);
    return hi-lo>15?255u:hi;
}
template<bool Full>
__device__ __forceinline__ void send(U*p,int n,int j,uint2 v,U tag){
    u e=envelope(v);
    if(e==255){
        ((u*)(p+n))[j]=v.y;
        publish(p+j,tag|(255ULL<<48)|v.x);
    }else{
        U wire=tag|(U(e)<<48)|U(compact(v.x))|(U(compact(v.y))<<24);
        if constexpr(Full)publish(p+j,wire);else put(p+j,wire);
    }
}
__device__ __forceinline__ uint2 restore(U value,const U*p,int n,int j,U tag){
    u e=(value>>48)&255;
    if(e==255){
        U stable=acquire(p+j);
        if(stable!=value)asm volatile("trap;");
        return make_uint2(u(stable),((const u*)(p+n))[j]);
    }
    u cut=(127+(e<<7))*0x10001u;
    return make_uint2(expand(u(value),cut),expand(u(value>>24),cut));
}
template<bool Full>
__device__ __forceinline__ U load64(const U*p){
    if constexpr(Full)return acquire(p);else return peek(p);
}
__device__ __forceinline__ uint2 to2(U t){return make_uint2(u(t),u(t>>32));}
template<int K>
__device__ __forceinline__ uint2 own(const uint2*x,const uint2*s,int i){
    if constexpr(!K)return x[i];else{
        const int row=i/1280,off=i%1280;
        uint2 vals[6];
        #pragma unroll
        for(int j=0;j<6;j++)vals[j]=x[(6*row+j)*1280+off];
        uint2 v{};
        #pragma unroll
        for(int c=0;c<4;c++){
            float a=0.f;
            #pragma unroll
            for(int j=0;j<6;j++)a=__fadd_rn(a,__bfloat162float(reinterpret_cast<b*>(&vals[j])[c]));
            reinterpret_cast<b*>(&v)[c]=__float2bfloat16_rn(a);
        }
        uint2 plus=s[i];
        #pragma unroll
        for(int j=0;j<2;j++)reinterpret_cast<__nv_bfloat162*>(&v)[j]=__hadd2(
            reinterpret_cast<__nv_bfloat162*>(&v)[j],reinterpret_cast<__nv_bfloat162*>(&plus)[j]);
        return v;
    }
}
template<int N,int K,bool In,bool Full>
__device__ __forceinline__ uint2 sum(const uint2*x,const uint2*s,Region*h,int rank,int n,int j,U tag){
    uint2 input[N];U tmp[N];u stale=0;
    #pragma unroll
    for(int i=0;i<N;i++){
        const U*p=(const U*)h->inputs[i];
        if(i==rank)tmp[i]=tag;else if constexpr(In)tmp[i]=load64<Full>(p+j);else tmp[i]=p[j];
    }
    if constexpr(In){
        #pragma unroll
        for(int i=0;i<N;i++)if((tmp[i]^tag)>>56)stale|=1u<<i;
        if(stale){
            U start=clock64();
            while(stale){
                if(clock64()-start>4300000000ULL){announce(h->fault+rank,tag|0x10000ULL|j);asm volatile("trap;");}
                __nanosleep(96);
                #pragma unroll
                for(int i=0;i<N;i++)if(stale&(1u<<i)){
                    tmp[i]=load64<Full>(((const U*)h->inputs[i])+j);
                    if(!((tmp[i]^tag)>>56))stale&=~(1u<<i);
                }
            }
        }
    }
    #pragma unroll
    for(int i=0;i<N;i++){
        if(i==rank)input[i]=own<K>(x,s,j);
        else if constexpr(In)input[i]=restore(tmp[i],(const U*)h->inputs[i],n,j,tag);
        else input[i]=to2(tmp[i]);
    }
    uint2 v;
    #pragma unroll
    for(int t=0;t<4;t++){
        float z=0;
        #pragma unroll
        for(int i=0;i<N;i++)z=__fadd_rn(z,__bfloat162float(((const b*)&input[i])[t]));
        ((b*)&v)[t]=__float2bfloat16_rn(z);
    }
    return v;
}
template<int N,int K,bool In,bool Out,bool Full>
__global__ void channel(const uint2*x,const uint2*s,uint2*y,Region*h,unsigned*q,int rank,int n,int pace,int weight,int style,int delay){
    int t=threadIdx.x,b=blockIdx.x,nt=gridDim.x;
    int first=8*(n/8*b/nt),last=8*(n/8*(b+1)/nt);
    int groups=(last-first)/8,den=leg(N,weight,N);
    int a=first+8*(groups*leg(rank,weight,N)/den),z=first+8*(groups*leg(rank+1,weight,N)/den);
    unsigned id=q[b]+1;
    U ticket=U(id)<<32|u(n);
    U tag=U(id)<<56;
    __syncthreads();
    if(t==0){
        q[b]=id;U start=clock64();
        if(style==41&&b>=pace){
            while(staged::local_get(q+32+b-pace)!=id){
                if(clock64()-start>4200000000ULL){announce(h->fault+rank,ticket);asm volatile("trap;");}
                __nanosleep(48);
            }
        }else if(style==44&&b>0){
            while(clock64()-start<U(pace)*b)__nanosleep(48);
        }
    }
    __syncthreads();
    U*buf=(U*)h->inputs[rank];U*output=(U*)h->output;
    for(int i=first+t;i<last-(z-a);i+=blockDim.x){
        int j=i<a?i:i+z-a;
        uint2 pack=own<K>(x,s,j);
        if constexpr(In)send<Full>(buf,n,j,pack,tag);else ((uint2*)buf)[j]=pack;
    }
    __syncthreads();
    if(t==0&&style==41)staged::local_signal(q+32+b,id);
    if constexpr(!In){
        if(!t)announce(&h->enter[2*b][rank],ticket);
        if(t<N&&t!=rank)arrive(&h->enter[2*b][t],ticket,h->fault+rank);
        __syncthreads();
    }else if(delay)__nanosleep(delay);
    for(int j=a+t;j<z;j+=blockDim.x){
        uint2 v=sum<N,K,In,Full>(x,s,h,rank,n,j,tag);
        if constexpr(Out)send<Full>(output,n,j,v,tag);else ((uint2*)output)[j]=v;
        y[j]=v;
    }
    __syncthreads();
    if constexpr(!Out){
        if(!t)announce(&h->enter[2*b+1][rank],ticket);
        if(t<N&&t!=rank)arrive(&h->enter[2*b+1][t],ticket,h->fault+rank);
        __syncthreads();
    }else if(delay)__nanosleep(delay);
    for(int i=first+t;i<last-(z-a);i+=blockDim.x){
        int j=i<a?i:i+z-a;
        if constexpr(Out){
            U msg=load64<Full>(output+j);U start=clock64();
            while((msg^tag)>>56){
                if(clock64()-start>4300000000ULL){announce(h->fault+rank,tag|0x20000ULL|j);asm volatile("trap;");}
                __nanosleep(96);msg=load64<Full>(output+j);
            }
            y[j]=restore(msg,output,n,j,tag);
        }else y[j]=((const uint2*)output)[j];
    }
}
template<int N,int K> int run(const uint2*x,const uint2*s,uint2*y,Region*h,u*q,int r,int bytes,cudaStream_t st,Plan p,int style){
    int d=style>=10?400:0;int mode=style%10;
    #define FIRE(IN,OUT,FULL) channel<N,K,IN,OUT,FULL><<<p.send,p.threads,0,st>>>(x,s,y,h,q,r,bytes/8,p.recv,p.tuning,p.algorithm,d)
    switch(mode){
        case 1:FIRE(1,0,0);break;
        case 2:FIRE(0,1,0);break;
        case 3:FIRE(1,1,0);break;
        case 4:FIRE(1,1,1);break;
        default:return -81;
    }
    #undef FIRE
    return int(cudaPeekAtLastError());
}
}
extern "C" int lanes17_test(const uint2*x,const uint2*s,uint2*y,Region*h,unsigned*q,int rank,int size,cudaStream_t stream,Plan p,int k,int format){
    if(p.nr!=2&&p.nr!=8)return -70;
    if(!x||!y||!h||!q||size<40960||size>81920||size%10240||size/8*12>WIDTH||p.nw!=0||rank<0||rank>=p.nr||
       p.send<2||p.send>16||p.threads<64||p.threads>1024||p.tuning<1||p.tuning>2||
       (p.algorithm!=41&&p.algorithm!=44)||p.recv<=0||p.recv>11000)return -71;
    #define ACT(N,K) lanes17::run<N,K>(x,s,y,h,q,rank,size,stream,p,format)
    if(k==0)return p.nr==2?ACT(2,0):ACT(8,0);
    if(k==6&&s)return p.nr==2?ACT(2,6):ACT(8,6);
    return -74;
}
