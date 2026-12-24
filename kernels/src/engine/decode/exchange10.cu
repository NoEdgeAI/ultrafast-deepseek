// Private host-exchange trial on a closed group. Keep rank-ordered FP32
// accumulation and the original BF16 output rounding. Each tile has two
// generation tags. A warp may consume one peer's ready chunk independently;
// the page cannot be reused until all output owners' tags have been seen.
#include "pipeline8.cu"
namespace asynchronous {
template<int N>
__device__ __forceinline__ Vec partial_sum(Vec *base,int length,int idx) {
    Vec all[N];
    #pragma unroll
    for(int j=0;j<N;j++)all[j]=base[j*length+idx];
    Vec final;
    #pragma unroll
    for(int i=0;i<8;i++){
        float u=0;
        #pragma unroll
        for(int j=0;j<N;j++)u+=__bfloat162float(((__nv_bfloat16*)&all[j])[i]);
        ((__nv_bfloat16*)&final)[i]=__float2bfloat16_rn(u);
    }
    return final;
}
template<int N,int Variant>
__global__ void steps(const Vec* __restrict__ input,Vec* __restrict__ output,
        Region *h,unsigned *seq,int rank,int n,int tiles,int pacing,int weight) {
    int t=threadIdx.x,part=blockIdx.x,T=blockDim.x;
    int team=T/N,peer=t/team,lane=t%team;
    unsigned next=seq[part]+1;
    U mark=U(next)<<32|n;
    unsigned *ready=seq+32;
    constexpr int UNIT=Variant&4?8:4;
    int first=UNIT*((n/UNIT)*part/tiles);
    int stop=UNIT*((n/UNIT)*(part+1)/tiles);
    int groups=(stop-first)/UNIT;
    int count=leg(N,weight,N);
    auto begin=[&](int r){return first+UNIT*(groups*leg(r,weight,N)/count);};
    int lo=begin(rank),hi=begin(rank+1),length=hi-lo;
    Vec* mine=(Vec*)h->inputs[rank];
    Vec* result=(Vec*)h->output;
    extern __shared__ Vec packets[];
    __syncthreads();
    if(!t){
        seq[part]=next;
        if(pacing>0&&pacing<=3&&part>=pacing){
            U start=clock64();
            while(staged::local_get(ready+part-pacing)!=next){
                if(clock64()-start>3500000000ULL){announce(&h->fault[rank],mark);break;}
                __nanosleep(48);
            }
        }else if(pacing>=64&&part){
            U start=clock64();
            while(clock64()-start<U(part)*pacing)__nanosleep(40);
        }
    }
    __syncthreads();
    for(int j=first+t;j<stop-length;j+=T){
        int k=j<lo?j:j+length;
        mine[k]=input[k];
    }
    __syncthreads();
    Word *stage=h->enter[2*part];
    if(!t){
        if(pacing>0&&pacing<=3)staged::local_signal(ready+part,next);
        announce(stage+rank,mark);
    }
    if constexpr(Variant&1){
        if(!(lane&31)&&peer!=rank)arrive(stage+peer,mark,&h->fault[rank]);
        __syncwarp();
        Vec* remote=(Vec*)h->inputs[peer];
        for(int j=lane;j<length;j+=team){
            packets[peer*length+j]=peer==rank?input[lo+j]:remote[lo+j];
        }
    }else{
        if(t<N&&t!=rank)arrive(stage+t,mark,&h->fault[rank]);
    }
    __syncthreads();
    for(int j=t;j<length;j+=T){
        Vec v;
        if constexpr(Variant&1)v=partial_sum<N>(packets,length,j);
        else v=reduce_all<N>(input,h,rank,lo+j);
        result[lo+j]=v;
        output[lo+j]=v;
    }
    __syncthreads();
    stage=h->enter[2*part+1];
    if(!t)announce(stage+rank,mark);
    if constexpr(Variant&2){
        if(peer!=rank){
            if(!(lane&31))arrive(stage+peer,mark,&h->fault[rank]);
            __syncwarp();
            int a=begin(peer),b=begin(peer+1);
            for(int j=a+lane;j<b;j+=team)output[j]=result[j];
        }
    }else{
        if(t<N&&t!=rank)arrive(stage+t,mark,&h->fault[rank]);
        __syncthreads();
        for(int j=first+t;j<stop-length;j+=T){
            int k=j<lo?j:j+length;
            output[k]=result[k];
        }
    }
}
}
extern "C" int advance10(const void* source,void* dst,void* device,void* host,void* q,int rank,
              int bytes,cudaStream_t stream, Plan p,U* times){
    if(p.nr!=2&&p.nr!=8)return -1;
    if(!source||!dst||!device||!q||p.nw||bytes<40960||bytes>81920||bytes%10240||
       rank<0||rank>=p.nr||p.send<3||p.send>16||p.threads<256||p.threads>1024||p.threads%256||
       p.tuning<1||p.tuning>2||p.recv<0||p.recv>20000)return -2;
    int unit=p.algorithm>=54?128:64;
    int total=(bytes/unit+p.send-1)/p.send;
    int weight=p.nr==8?p.tuning:1;
    int div=p.nr==8?6+2*weight:2;
    int per=unit*((total*weight+div-1)/div);
    int size=(p.algorithm&1)?per*p.nr:0;
    if(size>48*1024)return -3;
    #define ISSUE(TN,SC) asynchronous::steps<TN,SC><<<p.send,p.threads,size,stream>>>((const Vec*)source,(Vec*)dst,(Region*)device,(unsigned*)q,rank,bytes/16,p.send,p.recv,p.tuning)
    #define DOIT(Z) case 50+Z: if(p.nr==2){ISSUE(2,Z);}else{ISSUE(8,Z);}break
    switch(p.algorithm){DOIT(0);DOIT(1);DOIT(2);DOIT(3);DOIT(4);DOIT(5);DOIT(6);DOIT(7);default:return -5;}
    return int(cudaPeekAtLastError());
}

