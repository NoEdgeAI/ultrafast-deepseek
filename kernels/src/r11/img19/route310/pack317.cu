// Input tensors read as BF16. Use signed 8-bit operands only after exact
// scaling, range, and round-trip checks. Ineligible rows use scan270.
// One 128-element dot is bounded by 128*127^2 < 2^21 after this scaling.
// All intermediate sums share the same power-of-two unit.
namespace gate317{
struct Record {
    U* q; float* qe; U* qbad;
    uint2* k; float* ke; U* kbad;
    U* guard;U* stats;
};
__device__ __forceinline__ U magnitude(U v){
    return max(v&0x7fffu,(v>>16)&0x7fffu);
}
__device__ __forceinline__ U combine(U a,U b,U shift,bool &bad){
    const float inv=__uint_as_float((254-shift)<<23);
    const float c=__uint_as_float(shift<<23);
    U result=0;
    #pragma unroll
    for(int i=0;i<4;i++){
        U bits=((i<2?a:b)>>((i&1)*16))&65535u;
        float x=__uint_as_float(bits<<16);
        float scaled=__fmul_rn(x,inv);
        int n=__float2int_rn(scaled);
        bool fit=(n>=-127&&n<=127&&__fmul_rn(__int2float_rn(n),c)==x);
        bad=bad||!fit;
        result|=(U(n)&255)<<(i*8);
    }
    return result;
}
template<bool query> __global__ void pack(Bundle p,Record z,int count,const uint4* expanded){
    int item=blockIdx.x*blockDim.x+threadIdx.x;
    int id=item/4;
    if(id>=count)return;
    int lane=item&31,t=item&3;
    U largest=0;uint4 data[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        uint4 v;
        if constexpr(query){
            const auto* q=p.q+id*64+j*16+t*2;
            v=make_uint4(q[0],q[8],q[1],q[9]);
        }else v=expanded[(item/32*4+j)*32+lane];
        data[j]=v;
        largest=max(largest,max(max(magnitude(v.x),magnitude(v.y)),max(magnitude(v.z),magnitude(v.w))));
    }
    largest=max(largest,__shfl_xor_sync(FULL,largest,1));
    largest=max(largest,__shfl_xor_sync(FULL,largest,2));
    U top=largest?largest>>7:127;
    bool bad=top<95||top>159;
    U shift=bad?127:top-6;
    if constexpr(query){
        const U w=__float_as_uint(p.w[blockIdx.x*p.sw+threadIdx.x/4])&0x7fffffffu;
        if(w!=0&&(w<(111u<<23)||w>=(144u<<23)))bad=true;
    }
    float norm=__uint_as_float(shift<<23);
    #pragma unroll
    for(int j=0;j<4;j++){
        auto x=data[j];
        U a=combine(x.x,x.z,shift,bad);
        U b=combine(x.y,x.w,shift,bad);
        if constexpr(query){
            U* q=z.q+id*32+j*8+t;q[0]=a;q[4]=b;
        }else z.k[(item/32*4+j)*32+lane]=make_uint2(a,b);
    }
    if(!t)(query?z.qe:z.ke)[id]=norm;
    if constexpr(query){
        bool any=__syncthreads_or(bad);
        if(!threadIdx.x){
            z.qbad[id/32]=any;
            if(any){atomicOr(z.guard,1);if(z.stats)atomicAdd(z.stats,1);}
        }
    }else{
        U mask=__ballot_sync(FULL,bad);
        if(lane==0){
            z.kbad[item/32]=mask;
            if(mask){atomicOr(z.guard,2);if(z.stats)atomicAdd(z.stats+1,1);}
        }
    }
}
__device__ __forceinline__ void imul(int*acc,const U*a,uint2 b){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+r"(acc[0]),"+r"(acc[1]),"+r"(acc[2]),"+r"(acc[3])
        :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b.x),"r"(b.y));
}
template<int NR,int Batch,int FastScale>
__global__ void scan(Bundle p,Record z,int first,int count,const U *masks){
    const int row=blockIdx.x*NR+threadIdx.x/32;
    const int lane=threadIdx.x%32,t=lane%4,g=lane/4;
    if(row>=p.rows||z.qbad[row])return;
    const int begin=max(0,p.start[row]),stop=min(p.ends[row],p.width);
    float*output=p.dest+row*p.so;
    U a[2][4][4];
    float weights[2][2],mult[2][2];
    #pragma unroll
    for(int u=0;u<2;u++){
        int h0=u*16+g;
        #pragma unroll
        for(int j=0;j<2;j++){
            weights[u][j]=p.w[row*p.sw+h0+8*j];
            mult[u][j]=z.qe[row*32+h0+8*j];
            if constexpr(FastScale) weights[u][j]=__fmul_rn(weights[u][j],mult[u][j]);
        }
        #pragma unroll
        for(int j=0;j<4;j++){
            const U*ptr=z.q+(row*32+h0)*32+j*8+t;
            a[u][j][0]=ptr[0];a[u][j][1]=ptr[256];
            a[u][j][2]=ptr[4];a[u][j][3]=ptr[260];
        }
    }
    const int limit=min((blockIdx.y+1)*Batch,count/8);
    #pragma unroll 1
    for(int part=blockIdx.y*Batch;part<limit;part++){
        if(z.kbad[part])continue;
        const int col=first+part*8;
        U valid=masks[part];
        uint2 k[4];
        #pragma unroll
        for(int j=0;j<4;j++)k[j]=z.k[(part*4+j)*32+lane];
        auto key=*reinterpret_cast<const float2*>(z.ke+part*8+2*t);
        int acc[2][4]={};float value[2][2];
        #pragma unroll
        for(int j=0;j<4;j++){
            #pragma unroll
            for(int u=0;u<2;u++)imul(acc[u],a[u][j],k[j]);
        }
        #pragma unroll
        for(int u=0;u<2;u++){
            #pragma unroll
            for(int j=0;j<2;j++){
                float sk=j?key.y:key.x;
                float high=__int2float_rn(max(0,acc[u][j+2]));
                float low=__int2float_rn(max(0,acc[u][j]));
                if constexpr(!FastScale){
                    high=__fmul_rn(high,__fmul_rn(sk,mult[u][1]));
                    low=__fmul_rn(low,__fmul_rn(sk,mult[u][0]));
                }
                float x=__fmul_rn(high,weights[u][1]);
                float v=__fmaf_rn(low,weights[u][0],x);
                #pragma unroll
                for(int d=16;d>=4;d/=2)v=__fadd_rn(v,__shfl_xor_sync(FULL,v,d));
                value[u][j]=v;
            }
        }
        if(!g){
            #pragma unroll
            for(int j=0;j<2;j++){
                int at=col+t*2+j;
                bool yes=at>=begin&&at<stop&&(valid&(U(1)<<(4*(t*2+j))));
                float v=__fadd_rn(value[0][j],value[1][j]);
                if constexpr(FastScale)v=__fmul_rn(v,j?key.y:key.x);
                if(at<p.width)output[at]=yes?v:-CUDART_INF_F;
            }
        }
    }
}
}
