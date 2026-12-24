// Per-SM pipelining of the exact sum. Weight fragments from iteration j+1
// are issued before consuming j. The existing split boundaries are retained.
template<int Kind>
__device__ __forceinline__ uint4 weight353(const uint4* p) {
    uint4 v;
    if constexpr(Kind==0) return *p;
    if constexpr(Kind==1)
        asm("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" :
            "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));
    if constexpr(Kind==2)
        asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" :
            "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));
    return v;
}
struct Inputs353 {
    uint4 lo,hi;
    unsigned packed;
    uint2 head,tail;
};
template<int Kind>
__device__ __forceinline__ Inputs353 take353(const uint4* w,const U* meta,const U* a,
                                             int k, int physical, int col, int lane) {
    Inputs353 s;
    s.lo=weight353<Kind>(w+(k*2)*320+physical*32+lane);
    s.hi=weight353<Kind>(w+(k*2+1)*320+physical*32+lane);
    s.packed=meta[k*80+col*8+(lane>>2)];
    s.head=make_uint2(a[k*16],a[k*16+4]);
    s.tail=make_uint2(a[k*16+8],a[k*16+12]);
    return s;
}
template<bool Transpose>
__device__ __forceinline__ void accumulate353(float4 (&acc)[4],Inputs353 v,int col) {
    if(col==9) {
        v.lo=make_uint4(v.lo.z,v.lo.w,0,0);
        v.hi=make_uint4(v.hi.z,v.hi.w,0,0);
    }
    uint4 a[4],b[4];
    #pragma unroll
    for(int r=0;r<4;r++){
        int shift=(r&1)*8+(r/2)*4;
        U low=scale((v.packed>>shift)&15u),high=scale((v.packed>>(shift+16))&15u);
        a[r]=decode<1>(reinterpret_cast<U*>(&v.lo)[r],low,high);
        b[r]=decode<1>(reinterpret_cast<U*>(&v.hi)[r],low,high);
        if constexpr(!Transpose) {
            acc[r]=mma(a[r],v.head,acc[r]);
            acc[r]=mma(b[r],v.tail,acc[r]);
        }
    }
    if constexpr(Transpose){
        #pragma unroll
        for(int r=0;r<4;r++) acc[r]=mma(a[r],v.head,acc[r]);
        #pragma unroll
        for(int r=0;r<4;r++) acc[r]=mma(b[r],v.tail,acc[r]);
    }
}
template<int Kind,int Pipeline,int Style>
__device__ __forceinline__ void body353(const U* a, const uint4* w,const U* meta,
                                         float4 (&acc)[4],int col,int start,int stop) {
    const int lane=threadIdx.x&31,warp=(threadIdx.x>>5)&1;
    int physical=col==9?4:col;
    if constexpr(Pipeline==0) {
        #pragma unroll 2
        for(int i=start;i<stop;i++){
            auto v=take353<Kind>(w,meta,a,i*2+warp,physical,col,lane);
            accumulate353<(Style&1)>(acc,v,col);
        }
    }else if constexpr(Pipeline==1){
        Inputs353 current=take353<Kind>(w,meta,a,start*2+warp,physical,col,lane);
        #pragma unroll 2
        for(int i=start+1;i<stop;i++){
            auto next=take353<Kind>(w,meta,a,i*2+warp,physical,col,lane);
            accumulate353<(Style&1)>(acc,current,col);
            current=next;
        }
        accumulate353<(Style&1)>(acc,current,col);
    } else {
        int i=start;
        #pragma unroll 1
        for(;i+2<stop;i+=3){
            auto x0=take353<Kind>(w,meta,a,i*2+warp,physical,col,lane);
            auto x1=take353<Kind>(w,meta,a,i*2+2+warp,physical,col,lane);
            auto x2=take353<Kind>(w,meta,a,i*2+4+warp,physical,col,lane);
            accumulate353<(Style&1)>(acc,x0,col);
            accumulate353<(Style&1)>(acc,x1,col);
            accumulate353<(Style&1)>(acc,x2,col);
        }
        #pragma unroll 1
        for(;i<stop;i++){
            auto v=take353<Kind>(w,meta,a,i*2+warp,physical,col,lane);
            accumulate353<(Style&1)>(acc,v,col);
        }
    }
}
