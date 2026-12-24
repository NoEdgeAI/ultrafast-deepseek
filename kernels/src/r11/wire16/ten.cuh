#pragma once
// Ten arbitrary BF16 patterns per lane, one 128-bit main transfer. Common case
// stores sign, mantissa, low exponent nibbles and the largest exponent. Large
// exponent spans and non-finite values use a raw side record. Never truncate.
#include "joint.cu"
namespace ten {
using bf=__nv_bfloat16;
using u=unsigned;
struct Pair {Vec first;u last;};
__device__ __forceinline__ u exponent(u a){return (a>>7)&0xff00ffu;}
__device__ __forceinline__ u cap(Pair t) {
    u a=exponent(t.first.x),b=exponent(t.first.y),c=exponent(t.first.z),d=exponent(t.first.w),e=exponent(t.last);
    u mn=__vminu2(__vminu2(__vminu2(a,b),__vminu2(c,d)),e);
    u mx=__vmaxu2(__vmaxu2(__vmaxu2(a,b),__vmaxu2(c,d)),e);
    u low=min(mn&255u,mn>>16), high=max(mx&255u,mx>>16);
    return high-low>15?255u:high;
}
__device__ __forceinline__ Vec pack(Pair t,uint2*extra,int pos){
    u e=cap(t);
    if(e==255){
        extra[pos]=make_uint2(t.first.w,t.last);
        t.first.w=0xff000000u;return t.first;
    }
    uint2 lo;u hi;
    lossless::small(t.first,lo,hi);
    u v=t.last;
    u tag=(v&0x7ffu)|((v>>4)&0x7ff800u)|((v>>8)&0x800000u);
    return make_uint4(lo.x,lo.y,hi,tag|(e<<24));
}
__device__ __forceinline__ Pair unpack(Vec z,const uint2*extra,int pos){
    u e=z.w>>24;
    if(e==255){
        uint2 f=extra[pos];z.w=f.x;return {z,f.y};
    }
    Vec v=lossless::expand<false>(make_uint2(z.x,z.y),z.z,0,e);
    u tail=(z.w&0xfffu)|((z.w<<4)&0x0fff0000u);
    u out=lossless::back<false>(tail,0,(127u+(e<<7))*0x10001u);
    return {v,out};
}
template<bool Shrink>
__device__ __forceinline__ void ship(unsigned char*h,int j,int total,Pair x){
    Vec*data=(Vec*)h;
    if constexpr(Shrink)data[j]=pack(x,(uint2*)(data+total),j);
    else{data[j]=x.first;((u*)(data+total))[j]=x.last;}
}
template<bool Shrink>
__device__ __forceinline__ Pair get(const unsigned char*h,int j,int total){
    const Vec*data=(const Vec*)h;
    if constexpr(Shrink)return unpack(data[j],(const uint2*)(data+total),j);
    else return {data[j],((const u*)(data+total))[j]};
}
__device__ __forceinline__ u add6(const u*x,const u*s,int j){
    int r=j/2560,c=j%2560;
    float a=0,b=0;
    #pragma unroll
    for(int k=0;k<6;k++){
        u z=x[(r*6+k)*2560+c];
        float2 v=__bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&z));
        a=__fadd_rn(a,v.x);b=__fadd_rn(b,v.y);
    }
    auto sum=__floats2bfloat162_rn(a,b);
    auto f=__hadd2(sum,*reinterpret_cast<const __nv_bfloat162*>(s+j));
    return *reinterpret_cast<u*>(&f);
}
template<int K>
__device__ __forceinline__ Pair take(const Vec*x,const Vec*s,int j){
    // Consecutive groups are contiguous in each of the two planes.
    int row=j>>9,idx=j&511;
    int pos=row*640+idx,tail=row*2560+2048+idx;
    if constexpr(K==0)return {x[pos],((const u*)x)[tail]};
    else return {joint::combine<6>(x,s,pos),add6((const u*)x,(const u*)s,tail)};
}
__device__ __forceinline__ void scatter(Vec*y,int j,Pair x){
    int row=j>>9,idx=j&511;
    y[row*640+idx]=x.first;
    ((u*)y)[row*2560+2048+idx]=x.last;
}
template<int N,int K,bool In>
__device__ __forceinline__ Pair sum(const Vec*x,const Vec*s,Region*h,int rank,int j,int packets){
    Pair values[N];
    #pragma unroll
    for(int r=0;r<N;r++){
        if(r==rank)values[r]=take<K>(x,s,j);
        else values[r]=get<In>(h->inputs[r],j,packets);
    }
    Pair result;
    #pragma unroll
    for(int m=0;m<10;m++){
        float total=0.f;
        #pragma unroll
        for(int r=0;r<N;r++){
            const bf *u=m<8?(const bf*)&values[r].first:(const bf*)&values[r].last;
            total=__fadd_rn(total,__bfloat162float(u[m<8?m:m-8]));
        }
        bf*o=m<8?(bf*)&result.first:(bf*)&result.last;
        o[m<8?m:m-8]=__float2bfloat16_rn(total);
    }
    return result;
}
template<int N,int K,bool In,bool Out>
__global__ void exchange(const Vec* __restrict__ x,const Vec* __restrict__ s,Vec* __restrict__ y,
           Region*h,unsigned*q,int rank,int bytes,int weight,int gap,int algorithm) {
    int nt=gridDim.x,t=threadIdx.x,b=blockIdx.x;
    int count=bytes/20;
    int first=4*(count/4*b/nt),last=4*(count/4*(b+1)/nt);
    int g=(last-first)/4,den=leg(N,weight,N);
    int l=first+4*(g*leg(rank,weight,N)/den),r=first+4*(g*leg(rank+1,weight,N)/den);
    unsigned id=q[b]+1;
    U ticket=U(id)<<32|unsigned(bytes/16);
    __syncthreads();
    if(!t){
        q[b]=id;
        auto start=clock64();
        if(algorithm==41&&b>=gap){
            while(staged::local_get(q+32+b-gap)!=id){
                if(clock64()-start>3500000000ULL){announce(&h->fault[rank],ticket);break;}
                __nanosleep(48);
            }
        }else if(algorithm==44&&b>0){
            while(clock64()-start<U(gap)*b)__nanosleep(48);
        }
    }
    __syncthreads();
    for(int i=first+t;i<last-(r-l);i+=blockDim.x){
        int j=i<l?i:i+r-l;
        ship<In>(h->inputs[rank],j,count,take<K>(x,s,j));
    }
    __syncthreads();
    if(!t){
        if(algorithm==41)staged::local_signal(q+32+b,id);
        announce(&h->enter[2*b][rank],ticket);
    }
    if(t<N&&t!=rank)arrive(&h->enter[2*b][t],ticket,&h->fault[rank]);
    __syncthreads();
    for(int j=l+t;j<r;j+=blockDim.x){
        auto value=sum<N,K,In>(x,s,h,rank,j,count);
        ship<Out>(h->output,j,count,value);
        scatter(y,j,value);
    }
    __syncthreads();
    if(!t)announce(&h->enter[2*b+1][rank],ticket);
    if(t<N&&t!=rank)arrive(&h->enter[2*b+1][t],ticket,&h->fault[rank]);
    __syncthreads();
    for(int i=first+t;i<last-(r-l);i+=blockDim.x){
        int j=i<l?i:i+r-l;
        scatter(y,j,get<Out>(h->output,j,count));
    }
}
}
