template<int Mode>
cudaError_t run328(V41AttentionParams p,cudaStream_t stream){
    dim3 grid(p.num_tokens,(p.num_heads+15)/16);
    if constexpr(Mode<0){
        deepseek_v41_prefill_kernel<int32_t,int32_t,true,true>
            <<<grid,kV41PrefillThreads,sizeof(V41PrefillSmem),stream>>>(p);
    } else {
        mixed328<int32_t,int32_t,true,true,Mode>
            <<<grid,kV41PrefillThreads,sizeof(Stage328),stream>>>(p);
    }
    return cudaPeekAtLastError();
}
} // namespace
extern "C" int global328(const void* q,const void* swa,const void* glob,const int* si,const int* gi,
    const float* sink,float* lse,const int64_t* pos,const float* cs,void* group,
    int64_t qs,int64_t qh,int64_t sis,int64_t gis,int64_t sn,int64_t gn,
    int64_t sp,int64_t sr,int64_t gp,int64_t gr,int64_t slots,int64_t ntok,
    int page,int tokens,int heads,int offset,int mode,float scale,cudaStream_t stream){
    using namespace flashinfer::deepseek_v41;
    if(!q||!swa||!glob||!si||!gi||!sink||!lse||!pos||!cs||!group||
       tokens<=32||tokens>4096||(heads!=8&&heads!=32)||offset<0||tokens+offset>ntok||
       qs<heads*qh||qh<512||sis<128||gis<512||sn<528||gn<288||
       sp<32*sr||gp<page*gr||sr<528||gr<288||
       sp>(1LL<<31)||gp>(1LL<<31)||(page!=64&&page!=128)||((gp|gr|sp|sr|uintptr_t(glob)|uintptr_t(swa))&15))return -1;
    V41EpilogueParams epilogue{pos,cs,(bf16*)group,64,slots,ntok,offset,8};
    V41AttentionParams p{(const bf16*)q,(const uint8_t*)swa,(const uint8_t*)glob,
        si,gi,sink,nullptr,lse,qs,qh,sis,gis,heads*512,heads*512,512,heads,heads,1,
        sn,gn,sp,sr,gp,gr,32,page,128,512,tokens,heads,1,scale,true,false,epilogue};
    switch(mode){
        %CASES%
        default:return -2;
    }
}
__global__ void codes328(uint32_t* x){
    using namespace flashinfer::deepseek_v41;
    int i=threadIdx.x+blockDim.x*blockIdx.x;
    int k=i&255,sc=i>>8;
    float a=decode_fp8_e4m3(sc);
    float u=decode_e2m1(k&15)*a,v=decode_e2m1(k>>4)*a;
    const __nv_bfloat162_raw pair=__floats2bfloat162_rn(u,v);
    x[i]=pair.x|(uint32_t(pair.y)<<16);
    uint2 z=p328_pairs(k|(k<<8),p328_factor(sc));
    x[65536+i]=z.x;
    x[131072+i]=z.y;
    x[196608+i]=p328_two(k,p328_factor(sc));
}
extern "C" int test328(uint32_t* x,cudaStream_t stream){
    if(!x)return -1;
    codes328<<<256,256,0,stream>>>(x);
    return cudaPeekAtLastError();
}
