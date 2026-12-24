// Load the owner's unchanged BF16 embeddings and gather the known lookback
// into their original output buffers. No model arithmetic or RNG here.
#include <cuda_runtime.h>
#include <stdint.h>
namespace stage116 {
constexpr int width=5120;
constexpr int vocab=129280;
constexpr int tiles=width/8;
template<typename I,int Threads,bool Extra>
__global__ void joined(const I* __restrict__ ids,const uint4* __restrict__ source,
    const int* __restrict__ map,const uint4* __restrict__ local,uint4* __restrict__ output,
    const int64_t* __restrict__ slot,const int* __restrict__ done,const int* __restrict__ history,
    int* __restrict__ window,int count,int hot,int cap,int depth){
    int tid=threadIdx.x,block=blockIdx.x;
    constexpr int blocks=(tiles+Threads-1)/Threads;
    if(block==0){
        for(int i=tid;i<depth;i+=Threads){
            // This kernel is dispatched only for an unpadded single request.
            int raw=*done;bool ok=*slot==0 && raw>i && raw<=cap;
            window[i]=ok?history[raw-i-1]:-1;
        }
    }
    if constexpr(Extra){
        if(!block)return;
        --block;
    }
    int row=block/blocks,part=block%blocks;
    int tile=part*Threads+tid;
    if(tile>=tiles || row>=count)return;
    I id=ids[row];
    uint4 data={0,0,0,0};
    if(id>=0&&id<vocab){
        int v=int(id),ix=map[v];
        data=unsigned(ix)<unsigned(hot)?local[ix*tiles+tile]:source[v*tiles+tile];
    }
    output[row*tiles+tile]=data;
}
}
extern "C" int stage116_run(const void* ids,const uint4* source,const int* map,
     const uint4* local,uint4* output,const int64_t* slot,const int* done,const int* history,
     int* window,int count,int hot,int bytes,int cap,int depth,int plan,cudaStream_t stream){
    if(!ids||!source||!map||!local||!output||!slot||!done||!history||!window)return -1;
    if(count<2||count>8||hot!=8192||(bytes!=4&&bytes!=8)||cap<1||cap>(1<<21)||depth<1||depth>128)return -2;
    if(uintptr_t(ids)%bytes||(uintptr_t(source)|uintptr_t(local)|uintptr_t(output))%16||
       (uintptr_t(map)|uintptr_t(done)|uintptr_t(history)|uintptr_t(window))%4||uintptr_t(slot)%8)return -3;
    #define LAUNCH(T,B,E) stage116::joined<T,B,E><<<(((stage116::tiles+B-1)/B)*count+int(E)),B,0,stream>>>((const T*)ids,source,map,local,output,slot,done,history,window,count,hot,cap,depth)
    #define CALL(P,B,E) if(plan==P){if(bytes==4){LAUNCH(int,B,E);}else{LAUNCH(int64_t,B,E);}return int(cudaPeekAtLastError());}
    CALL(0,128,true) CALL(1,128,false) CALL(2,64,true) CALL(3,160,true)
    CALL(4,320,true) CALL(5,32,true)
    #undef CALL
    #undef LAUNCH
    return -4;
}
