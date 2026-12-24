// Five BF16 values in a single 64-bit publication. The high nibble
// contains a 1..7 generation and a wide-range flag. Outliers carry every
// original bit through a separate full-generation extension.
namespace wire360 {
using sweep22::delay;
using sweep22::load;
using sweep22::put;
constexpr U payload = (U(1)<<60)-1;
constexpr U extended = U(1)<<63;
constexpr int perRow = 1024;
constexpr int pitch = WIDTH / 8;

struct Five {
    U low;
    unsigned last;
};

__device__ __forceinline__ Five get(const U* row, int col) {
    auto end = reinterpret_cast<const unsigned short*>(row+perRow);
    return {row[col], end[col]};
}

__device__ __forceinline__ void set(U* row, int col, Five z) {
    row[col]=z.low;
    reinterpret_cast<unsigned short*>(row+perRow)[col] = z.last;
}

__device__ __forceinline__ unsigned field(Five z, int j) {
    return j==4 ? z.last : unsigned(z.low >> (j*16)) & 65535u;
}

__device__ __forceinline__ U pack(Five z, unsigned base, U tag, U step, U* spill) {
    U data=0;
    unsigned invalid=0;
    #pragma unroll
    for (int j=0; j<5; ++j) {
        unsigned v = field(z,j);
        unsigned lane = (v & 0x7fff) - (base << 7);
        invalid |= lane;
        lane |= (v & 0x8000) >> 4;
        data |= U(lane) << (j*12);
    }
    if (invalid > 2047u) {
        put(spill,(step<<20) | (U(z.last)<<4) | (z.low>>60));
        return tag | extended | (z.low & payload);
    }
    return tag | data;
}

__device__ __forceinline__ Five unpack(U code, unsigned base, U step, const U* spill, Word* fault) {
    if (code & extended) {
        U t=clock64();
        for (;;) {
            U x=load(spill);
            if ((x>>20)==step)
                return {(code & payload) | (x<<60), unsigned(x>>4) & 65535u};
            if (clock64()-t>1500000000ULL) {
                announce(fault,step);
                return {};
            }
            __nanosleep(60);
        }
    }
    Five r{};
    #pragma unroll
    for (int j=0; j<5; ++j) {
        unsigned lane = unsigned(code>>(j*12));
        unsigned v = ((lane & 2047u) + (base<<7)) | ((lane & 2048u)<<4);
        if (j<4) r.low |= U(v)<<(16*j);
        else r.last=v;
    }
    return r;
}

__device__ __forceinline__ bool current(U word, U tag) {
    return (word & (U(7)<<60))==tag;
}

__device__ __forceinline__ Five fold(const Five (&x)[8]) {
    Five y{};
    #pragma unroll
    for (int j=0; j<5; ++j) {
        float total=0.0f;
        #pragma unroll
        for (int r=0; r<8; ++r)
            total=__fadd_rn(total,__uint_as_float(field(x[r],j)<<16));
        U value=__bfloat16_as_ushort(__float2bfloat16_rn(total));
        if (j<4) y.low |= value<<(16*j);
        else y.last=unsigned(value);
    }
    return y;
}

template<int N>
__device__ __forceinline__ void poll(U (&values)[N], const int (&offset)[N], const U* source,
                                     U tag, Word* fault) {
    unsigned missing=0;
    #pragma unroll
    for(int r=0;r<N;r++) {
        values[r] = offset[r]<0 ? tag : load(source+offset[r]);
    }
    #pragma unroll
    for(int r=0;r<N;r++) missing |= unsigned(!current(values[r],tag))<<r;
    U t=clock64();
    while (missing) {
        if (clock64()-t>1500000000ULL) {
            announce(fault,tag);
            return;
        }
        __nanosleep(65);
        #pragma unroll
        for(int r=0;r<N;r++)
            if (missing & (1u<<r)) values[r]=load(source+offset[r]);
        #pragma unroll
        for(int r=0;r<N;r++)
            if (current(values[r],tag)) missing &= ~(1u<<r);
    }
}

__device__ __forceinline__ void issue(int row, const U* x, U* y, Region* h, U* epoch, int rank,
                                       int skew, int warm, int late, int bias, int weight) {
    const int t=threadIdx.x;
    const int n=perRow;
    const int offset=row*perRow;
    const int length=64;
    const int den=leg(8,weight,8);
    const int begin=16*(length*leg(rank,weight,8)/den);
    const int end=16*(length*leg(rank+1,weight,8)/den);
    const int count=n+begin-end;
    const U step=epoch[row]+1;
    if (step>=(1ULL<<44)) {
        if (!t) announce(h->fault+rank,step);
        return;
    }
    U tag=U((step-1)%7+1)<<60;
    const U* src=x+row*1280;
    U* dst=y+row*1280;
    U* msg=reinterpret_cast<U*>(h->inputs[0])+offset;
    U* overflow=reinterpret_cast<U*>(h[1].inputs[0])+offset;
    U* total=reinterpret_cast<U*>(h->output)+offset;
    U* expanded=reinterpret_cast<U*>(h[1].output)+offset;
    Word* fault=h->fault+rank;
    __syncthreads();
    if (!t) {
        epoch[row]=step;
        delay(row*skew);
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<4;j++) {
        const int i=t+j*256;
        if (i<count) {
            const int col=i<begin?i:i+end-begin;
            int index=col+rank*pitch;
            U encoded=pack(get(src,col),bias,tag,step,overflow+index);
            put(msg+index,encoded);
        }
    }
    __syncthreads();
    if(!t) delay(warm);
    __syncthreads();
    for(int col=begin+t;col<end;col+=256) {
        int loc[7];
        U word[7];
        #pragma unroll
        for(int r=0;r<7;r++) loc[r]=col+(r+(r>=rank))*pitch;
        poll(word,loc,msg,tag,fault);
        Five inputs[8], other[7];
        #pragma unroll
        for(int r=0;r<7;r++) other[r]=unpack(word[r],bias,step,overflow+loc[r],fault);
        auto local=get(src,col);
        #pragma unroll
        for(int r=0;r<8;r++) {
            if(r==0) inputs[r]=rank==0 ? local : other[0];
            else if(r==7) inputs[r]=rank==7 ? local : other[6];
            else inputs[r]=rank==r ? local : (rank<r ? other[r-1] : other[r]);
        }
        Five sum=fold(inputs);
        set(dst,col,sum);
        put(total+col,pack(sum,bias+1,tag,step,expanded+col));
    }
    __syncthreads();
    if(!t) delay(late);
    __syncthreads();
    int loc[4];
    U words[4];
    #pragma unroll
    for (int j=0;j<4;j++) {
        int i=(3-j)*256+t;
        loc[j]=i>=count?-1:(i<begin?i:i+end-begin);
    }
    poll(words,loc,total,tag,fault);
    #pragma unroll
    for(int j=0;j<4;j++) {
        int col=loc[j];
        if(col>=0) set(dst,col,unpack(words[j],bias+1,step,expanded+col,fault));
    }
}
}
