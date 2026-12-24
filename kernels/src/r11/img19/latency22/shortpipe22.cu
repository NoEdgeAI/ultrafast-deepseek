// Single-CTA allgather of small, irregular packets. Each 64-bit aligned
// element has a 32-bit generation and all 32 original data bits. Two buffers
// suffice because a sender cannot reuse its slot until it has received the
// next message from every reader. No global peer mapping or peer atomics.
#include "../../../engine/xfer.cu"
namespace little22 {
using U=unsigned long long;
constexpr int ROW=4096, TOTAL=16*ROW;
struct Layout { U* addr[8];unsigned* episode;const unsigned* gate;int method;int cap;};
static_assert(sizeof(Layout)==88);
__device__ __forceinline__ void push(U*p,U pair){
    asm volatile("st.relaxed.sys.global.u64 [%0],%1;"::"l"(p),"l"(pair):"memory");
}
__device__ __forceinline__ unsigned receive(U*p,unsigned id,Flags*h){
    U start=clock64();
    for(;;){
        U x;asm volatile("ld.relaxed.sys.global.u64 %0,[%1];":"=l"(x):"l"(p):"memory");
        if(unsigned(x>>32)==id)return unsigned(x);
        if(clock64()-start>2500000000ULL){
            put(&h->error,U(id));asm volatile("trap;");
        }
        __nanosleep(48);
    }
}
__global__ void transfer(const uint4*__restrict__ src,uint4*__restrict__ out,
                         Flags*h,unsigned*seq,int rank,int nu,int stride,Layout d){
 const int t=threadIdx.x,T=blockDim.x;
 const unsigned policy=*d.gate;
 if(!(policy&16)||nu*16>d.cap){
    // The unchanged host transport keeps its independent sequence if a
    // control request or a large packet switches back to the regular route.
    unsigned gen=*seq+1;int parity=gen&1;
    uint4 *mem=(uint4*)((uint8_t*)h+HDR)+parity*8*stride;
    for(int j=t;j<nu;j+=T)mem[j+rank*stride]=src[j];
    __threadfence_system();__syncthreads();
    if(!t)put(h->fence[parity]+rank,gen);
    if(t<8&&t!=rank)await_flag(h,h->fence[parity]+t,gen);
    __syncthreads();
    for(int j=t;j<nu*8;j+=T){
        int who=j/nu,z=j%nu;
        out[j]=who==rank?src[z]:mem[who*stride+z];
    }
    if(!t)*seq=gen;
    return;
 }
 unsigned gen=*d.episode+1;
 if(!gen){if(!t)put(&h->error,~U(0));asm volatile("trap;");}
 const int slot=(gen&1)*8*ROW;
 U*own=d.addr[rank]+slot;
 int n=nu*4;
 auto x=(const unsigned*)src;
 auto y=(unsigned*)out;
 __syncthreads();
 if(!t)*d.episode=gen;
 if(d.method==0){
    // Same contiguous line sent to every peer.
    for(int i=t;i<n;i+=T){
        unsigned v=x[i];U raw=(U(gen)<<32)|v;
        y[n*rank+i]=v;
        #pragma unroll
        for(int r=0;r<8;r++)if(r!=rank)push(d.addr[r]+slot+rank*ROW+i,raw);
    }
 }else{
    // One warp group per sender. Coalesce the small first cache line.
    const int w=t>>5,who=w&7,b=w>>3,l=t&31;
    for(int i=b*32+l;i<n;i+=(T>>8)*32){
        unsigned v=x[i];
        if(who==rank)y[n*rank+i]=v;
        else push(d.addr[who]+slot+rank*ROW+i,(U(gen)<<32)|v);
    }
 }
 __syncthreads();
 if(d.method==2){
    int w=t>>5,who=w&7,b=w>>3,l=t&31;
    if(who!=rank)for(int i=b*32+l;i<n;i+=(T>>8)*32)y[who*n+i]=receive(own+who*ROW+i,gen,h);
 }else{
    for(int j=t;j<n*8;j+=T){
       int who=j/n;
       if(who!=rank)y[j]=receive(own+who*ROW+(j%n),gen,h);
    }
 }
}
}
extern "C" int shortpipe22(void* in,void* out,void* dev,void* host,void* seq,int rank,int bytes,int stride,int workers,cudaStream_t stream,const little22::Layout* map){
 if(!map||!map->gate||!map->episode||!seq||!dev||!in||!out||bytes%16||bytes>stride||stride%16||bytes<=0||rank<0||rank>=8)return -1;
 if(map->method<0||map->method>2||map->cap<16||map->cap%16||map->cap>16384)return -2;
 for(int i=0;i<8;i++)if(!map->addr[i]||((uintptr_t)map->addr[i]&127))return -3;
 const int nt=bytes<=512?256:bytes<=1024?512:1024;
 little22::transfer<<<1,nt,0,stream>>>((const uint4*)in,(uint4*)out,(Flags*)dev,(unsigned*)seq,rank,bytes/16,stride/16,*map);
 return cudaPeekAtLastError();
}
extern "C" int little_bytes22(){return little22::TOTAL*8;}

