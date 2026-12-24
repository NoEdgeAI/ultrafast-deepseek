// Transport arbitrary BF16 bit strings without changing any arithmetic.
// Four threads share an exponent origin for 32 values. On range overflow
// they store the missing four bits per value in a disjoint mapped plane.
namespace span384 {
constexpr unsigned sign = 0x80008000u;
constexpr unsigned field = 0x07ff07ffu;

__device__ __forceinline__ unsigned peak(unsigned pair) {
    return max(pair&0x7fffu,(pair>>16)&0x7fffu);
}
__device__ __forceinline__ unsigned delta(unsigned pair,unsigned offset) {
    unsigned lo=pair&0x7fff,hi=(pair>>16)&0x7fff;
    return (lo ? lo-offset : 0u) | ((hi ? hi-offset : 0u)<<16);
}
__device__ __forceinline__ bool escapes(unsigned pair,unsigned offset) {
    unsigned lo=pair&0x7fff,hi=(pair>>16)&0x7fff;
    return (lo && lo<=offset) || (hi && hi<=offset);
}
__device__ __forceinline__ unsigned trailer(unsigned pair) {
    return ((pair>>11)&15u)|((pair>>23)&240u);
}

__global__ void encode(const unsigned* __restrict__ in, unsigned* __restrict__ out,
                       unsigned* __restrict__ extra, int n) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=n) return;
    unsigned a=in[i],b=in[n+i],c=in[2*n+i],d=in[3*n+i];
    auto* header=reinterpret_cast<unsigned char*>(out+3*n);
    unsigned mx=max(max(peak(a),peak(b)),max(peak(c),peak(d)));
    unsigned mask=__activemask();
    mx=max(mx,__shfl_xor_sync(mask,mx,2,4));
    mx=max(mx,__shfl_xor_sync(mask,mx,1,4));
    unsigned base=unsigned(max(0,int(mx>>7)-15));
    unsigned offset=base<<7;
    bool fail=escapes(a,offset)||escapes(b,offset)||escapes(c,offset)||escapes(d,offset);
    unsigned flags=__ballot_sync(mask,fail);
    bool raw=(flags>>(i&28))&15u;
    if((i&3)==0) header[i/4]=raw?255:base;
    if(raw) {
        extra[i]=trailer(a)|(trailer(b)<<8)|(trailer(c)<<16)|(trailer(d)<<24);
        offset=0;
    }
    unsigned p=(a&sign)|(delta(a,offset)&field);
    unsigned q=(b&sign)|(delta(b,offset)&field);
    unsigned r=(c&sign)|(delta(c,offset)&field);
    unsigned s=((d&sign)>>4)|(delta(d,offset)&field);
    out[i]=p|((s<<11)&0x78007800u);
    out[n+i]=q|((s<<7)&0x78007800u);
    out[2*n+i]=r|((s<<3)&0x78007800u);
}

__device__ __forceinline__ unsigned restore(unsigned q,unsigned offset) {
    unsigned lo=q&2047u, hi=(q>>16)&2047u;
    return (q&sign)|(lo ? lo+offset : 0u)|((hi ? hi+offset : 0u)<<16);
}
__device__ __forceinline__ unsigned raw(unsigned q,unsigned tail) {
    return (q&(sign|field))|((tail&15u)<<11)|((tail&240u)<<23);
}

__global__ void decode(const unsigned* __restrict__ src,const unsigned* __restrict__ extension,
                       unsigned* __restrict__ output,int n) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    unsigned p=src[i],q=src[i+n],r=src[i+2*n];
    unsigned s=((p>>11)&0x000f000fu)|((q>>7)&0x00f000f0u)|
               ((r>>3)&0x07000700u)|((r<<1)&sign);
    unsigned code=reinterpret_cast<const unsigned char*>(src+3*n)[i/4];
    if(code==255) {
        unsigned tail=extension[i];
        p=raw(p,tail);
        q=raw(q,tail>>8);
        r=raw(r,tail>>16);
        s=raw(s,tail>>24);
    } else {
        unsigned offset=code<<7;
        p=restore(p,offset);
        q=restore(q,offset);
        r=restore(r,offset);
        s=restore(s,offset);
    }
    output[i]=p;
    output[n+i]=q;
    output[2*n+i]=r;
    output[3*n+i]=s;
}
}

// The extra plane lies after all the transmitted chunks, within the same
// pinned slot. The stream publishes a ready value only after the producing
// kernel and its D2H copy finish. The last H2D and decode both precede ACK.
extern "C" int exchange384(Context* v,const char* x,char* output,void* send,void* receive,
                           int bytes,int chunk,cudaStream_t stream) {
    if(!v||!x||!output||!send||!receive||chunk<65536||chunk%1024||
        (bytes!=2048*10240 && bytes!=2042*10240)||bytes*5/4>v->stride) return -1;
    int here=v->rank,there=here^1;
    U step=(++v->seq)*4096;
    auto* own=v->h+4096+here*v->stride;
    auto* remote=v->h+4096+there*v->stride;
    auto* mapped=reinterpret_cast<char*>(v->d)+4096;
    auto* tail=mapped+here*v->stride+bytes;
    auto* side=mapped+there*v->stride+bytes;
    CHECK(cudaEventRecord(v->tx,stream));
    CHECK(cudaStreamWaitEvent(v->rx,v->tx));
    for(int i=0;i<bytes;i+=chunk) {
        ++step;
        int num=min(chunk,bytes-i);
        int count=num/16;
        int encoded=num*3/4+count/4;
        auto* packed=reinterpret_cast<unsigned*>(static_cast<char*>(send)+i);
        auto* peer=reinterpret_cast<unsigned*>(static_cast<char*>(receive)+i);
        span384::encode<<<(count+255)/256,256,0,stream>>>(
            reinterpret_cast<const unsigned*>(x+i),packed,reinterpret_cast<unsigned*>(tail+i/4),count);
        CHECK(cudaPeekAtLastError());
        CHECK(cudaMemcpyAsync(own+i,packed,encoded,cudaMemcpyDeviceToHost,stream));
        signal384<<<1,32,0,stream>>>(&v->d->ready[here],step);
        wait384<<<1,32,0,v->rx>>>(&v->d->ready[there],step);
        CHECK(cudaMemcpyAsync(peer,remote+i,encoded,cudaMemcpyHostToDevice,v->rx));
        span384::decode<<<(count+255)/256,256,0,v->rx>>>(
            peer,reinterpret_cast<const unsigned*>(side+i/4),reinterpret_cast<unsigned*>(output+i),count);
        CHECK(cudaPeekAtLastError());
    }
    signal384<<<1,32,0,v->rx>>>(&v->d->done[here],step);
    CHECK(cudaEventRecord(v->rec,v->rx));
    CHECK(cudaStreamWaitEvent(stream,v->rec));
    wait384<<<1,32,0,stream>>>(&v->d->done[there],step);
    return int(cudaPeekAtLastError());
}
