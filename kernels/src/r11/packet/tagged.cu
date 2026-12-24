// Isolated two-pass experiment. Each independent 64-bit release carries
// 16 bits of epoch and at most three BF16 scalars. No compression errors.
// A fixed-width channel is necessary so that every slot is refreshed on
// every generation. The baseline uses separate data and barrier messages.
#include "joint.cu"
namespace tagged {
constexpr U mask=0xffffffffffffULL;
__device__ __forceinline__ void send64(U* dst,U v){
    asm volatile("st.release.sys.global.u64 [%0], %1;"::"l"(dst),"l"(v):"memory");
}
__device__ __forceinline__ U get64(const U* src){
    U r;asm volatile("ld.acquire.sys.global.u64 %0, [%1];":"=l"(r):"l"(src):"memory");return r;
}
__device__ __forceinline__ void publish(Vec* dest,int j,int n,Vec v,U tag){
    auto* dst=(U*)dest+j;
    U lo=U(v.x)|(U(v.y)<<32),hi=U(v.z)|(U(v.w)<<32);
    send64(dst,tag|(lo&mask));
    send64(dst+n,tag|(lo>>48)|((hi&0xffffffffULL)<<16));
    send64(dst+n*2,tag|(hi>>32));
}
__device__ __forceinline__ Vec receive(const Vec* src,int j,int n,U tag,int rank,Region *h){
    auto* p=(const U*)src+j;
    U a=get64(p),b=get64(p+n),c=get64(p+2*n);
    U start=clock64();
    while(((a^tag)|(b^tag)|(c^tag))>>48){
        if(clock64()-start>4600000000ULL){announce(&h->fault[rank],tag|1ULL);asm volatile("trap;");}
        __nanosleep(96);
        if((a^tag)>>48)a=get64(p);
        if((b^tag)>>48)b=get64(p+n);
        if((c^tag)>>48)c=get64(p+2*n);
    }
    return make_uint4(unsigned(a),unsigned((a&mask)>>32)|unsigned(b<<16),unsigned(b>>16),unsigned(c));
}
template<int N,int K,bool IN,bool OUT>
__global__ void stride(const Vec*x,const Vec*shared,Vec*y,Region*h,unsigned*q,int r,int n,int pace,int weight){
    const int t=threadIdx.x,i=blockIdx.x,step=blockDim.x,nt=gridDim.x;
    const int first=4*(n/4*i/nt),last=4*(n/4*(i+1)/nt);
    const int groups=(last-first)/4,den=leg(N,weight,N);
    const int lo=first+4*(groups*leg(r,weight,N)/den),hi=first+4*(groups*leg(r+1,weight,N)/den);
    const unsigned id=q[i]+1;
    U goal=(U(id)<<32)|n;
    U tag=U(id)<<48;
    unsigned* ready=q+32;
    Vec* buf=(Vec*)h->inputs[r];
    Vec* out=(Vec*)h->output;
    __syncthreads();
    if(!t){
        q[i]=id;
        if(pace>16&&i>0){
            U start=clock64();
            while(clock64()-start<U(pace)*i)__nanosleep(48);
        }else if(pace>0&&pace<=16&&i>=pace){
            U start=clock64();
            while(staged::local_get(ready+i-pace)!=id){
                if(clock64()-start>4600000000ULL){announce(&h->fault[r],goal);asm volatile("trap;");}
                __nanosleep(48);
            }
        }
    }
    __syncthreads();
    for(int j=first+t;j<last-(hi-lo);j+=step){
        int k=j<lo?j:j+hi-lo;
        Vec v;
        if constexpr(K==6)v=joint::combine<6>(x,shared,k);
        else v=x[k];
        if constexpr(IN)publish(buf,k,n,v,tag);
        else buf[k]=v;
    }
    __syncthreads();
    if(!t&&pace>0&&pace<=16)staged::local_signal(ready+i,id);
    if constexpr(!IN){
        if(!t)announce(&h->enter[2*i][r],goal);
        if(t<N&&t!=r)arrive(&h->enter[2*i][t],goal,&h->fault[r]);
        __syncthreads();
    }
    for(int j=lo+t;j<hi;j+=step){
        Vec v;
        if constexpr(IN){
            Vec all[N];
            #pragma unroll
            for(int a=0;a<N;a++){
                if(a==r){
                    if constexpr(K==6)all[a]=joint::combine<6>(x,shared,j);
                    else all[a]=x[j];
                }else all[a]=receive((const Vec*)h->inputs[a],j,n,tag,r,h);
            }
            #pragma unroll
            for(int t2=0;t2<8;t2++){
                float sum=0;
                #pragma unroll
                for(int a=0;a<N;a++)sum=__fadd_rn(sum,__bfloat162float(reinterpret_cast<__nv_bfloat16*>(&all[a])[t2]));
                reinterpret_cast<__nv_bfloat16*>(&v)[t2]=__float2bfloat16_rn(sum);
            }
        }else{
            if constexpr(K==6)v=joint::reduce_local<N,6>(x,shared,h,r,j);
            else v=reduce_all<N>(x,h,r,j);
        }
        if constexpr(OUT)publish(out,j,n,v,tag);
        else out[j]=v;
        y[j]=v;
    }
    __syncthreads();
    if constexpr(!OUT){
        if(!t)announce(&h->enter[2*i+1][r],goal);
        if(t<N&&t!=r)arrive(&h->enter[2*i+1][t],goal,&h->fault[r]);
        __syncthreads();
    }
    for(int j=first+t;j<last-(hi-lo);j+=step){
        int k=j<lo?j:j+hi-lo;
        if constexpr(OUT)y[k]=receive(out,k,n,tag,r,h);
        else y[k]=out[k];
    }
}
template<int N,int K>
int issue(const Vec*x,const Vec*s,Vec*y,Region*h,unsigned*q,int r,int bytes,cudaStream_t st,Plan p){
    if(!x||!y||!h||!q||(K==6&&!s)||bytes%10240||bytes<40960||bytes>81920||3*bytes/2>WIDTH||
       r<0||r>=N||p.send<2||p.send>16||p.recv<0||p.recv>16000||p.tuning<1||p.tuning>2||
       p.threads<128||p.threads>512||p.threads%32)return -43;
    #define C(I,O) stride<N,K,I,O><<<p.send,p.threads,0,st>>>(x,s,y,h,q,r,bytes/16,p.recv,p.tuning)
    switch(p.algorithm){
        case 81:C(true,false);break;
        case 82:C(false,true);break;
        case 83:C(true,true);break;
        default:return -44;
    }
    #undef C
    return int(cudaPeekAtLastError());
}
}
extern "C" int pack_trial15(const Vec*x,const Vec*s,Vec*y,Region*h,unsigned*q,int r,int bytes,cudaStream_t st,Plan p,int k){
    if(p.nr==8){
        if(k==0)return tagged::issue<8,0>(x,s,y,h,q,r,bytes,st,p);
        if(k==6)return tagged::issue<8,6>(x,s,y,h,q,r,bytes,st,p);
    }
    if(p.nr==2){
        if(k==0)return tagged::issue<2,0>(x,s,y,h,q,r,bytes,st,p);
        if(k==6)return tagged::issue<2,6>(x,s,y,h,q,r,bytes,st,p);
    }
    return -46;
}
