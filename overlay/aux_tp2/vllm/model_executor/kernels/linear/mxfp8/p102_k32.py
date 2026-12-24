"""SM89 K32 tile search, preserving summation order for SPLIT=1."""
import triton
import triton.language as tl
@triton.jit
def project(X,W,SX,SW,OUT,M,N:tl.constexpr,K:tl.constexpr,
            BM:tl.constexpr,BN:tl.constexpr,WLAY:tl.constexpr,
            STAGE:tl.constexpr,GM:tl.constexpr,SPLIT:tl.constexpr):
    pn=tl.cdiv(N,BN)
    ix=tl.program_id(0)
    r=tl.program_id(1)
    if GM==1:
        m=ix//pn
        n=ix%pn
    else:
        gn=GM*pn
        start=ix//gn*GM
        actual=tl.minimum(tl.cdiv(M,BM)-start,GM)
        m=start+(ix%gn)%actual
        n=(ix%gn)//actual
    p=m*BM+tl.arange(0,BM)
    q=n*BN+tl.arange(0,BN)
    acc=tl.zeros((BM,BN),tl.float32)
    for b in tl.range(r,K//32,SPLIT,num_stages=STAGE):
        i=b*32+tl.arange(0,32)
        a=tl.load(X+p[:,None]*K+i[None,:],mask=p[:,None]<M,other=0.)
        if WLAY==4:
            z=tl.arange(0,BN*32)
            tile=n*(BN//16)+z//512
            address=tile*(K//32*512)+b*512+z%512
            wpack=tl.load(W+address,mask=tile<N//16,other=0.)
            w=tl.trans(tl.reshape(tl.permute(tl.reshape(wpack,(BN//16,8,4,2,2,4)),(0,4,1,3,2,5)),(BN,32)))
        elif WLAY>=2:
            w=tl.load(W+q[None,:]*K+i[:,None],mask=q[None,:]<N,other=0.)
        else:
            w=tl.load(W+i[:,None]*N+q[None,:],mask=q[None,:]<N,other=0.)
        if WLAY==3:
            ax=tl.load(SX+b*M+p,mask=p<M,other=0).to(tl.float32)
        else:
            ax=tl.load(SX+p*(K//32)+b,mask=p<M,other=0).to(tl.float32)
        if WLAY==4:
            bx=tl.load(SW+q//16*(K//32*16)+b*16+q%8*2+q%16//8,mask=q<N,other=0).to(tl.float32)
        elif WLAY==0:
            bx=tl.load(SW+q*(K//32)+b,mask=q<N,other=0).to(tl.float32)
        else:
            bx=tl.load(SW+N*b+q,mask=q<N,other=0).to(tl.float32)
        partial=tl.dot(a,w,out_dtype=tl.float32)
        acc+=partial*tl.exp2(ax[:,None]+bx[None,:]-254.)
    tl.store(OUT+r*M*N+p[:,None]*N+q[None,:],acc,mask=(p[:,None]<M)&(q[None,:]<N))

@triton.jit
def reduce(X,Y,L:tl.constexpr,SPLIT:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    a=tl.zeros((BLOCK,),tl.float32)
    for k in tl.static_range(SPLIT):
        a+=tl.load(X+k*L+i,mask=i<L,other=0.)
    tl.store(Y+i,a,mask=i<L)

def repack_pytorch(w,s):
    import torch
    k,n=w.shape
    wt=w.view(torch.uint8).view(n//16,k//32,8,4,2,2,4).permute(0,5,2,1,4,3,6).contiguous()
    st=s.view(n//16,k//32,8,2).permute(1,0,3,2).contiguous()
    return wt.view(w.dtype).view(n,k),st.view(k//32,n)

@triton.jit
def _unpack(X,Y,KB:tl.constexpr,G:tl.constexpr):
    tile=tl.program_id(0)
    start=tl.program_id(1)*G
    lane=tl.arange(0,G*128)
    g=start+lane//128
    sub=lane%2
    low=lane//2%2
    idx=lane//4%4
    q=lane//16%8
    t=tl.load(X+tile*(KB*128)+start*128+lane,mask=g<KB,other=0)
    tl.store(Y+(tile*16+sub*8+q)*(KB*8)+g*8+low*4+idx,t,mask=g<KB)

@triton.jit
def _unswizzle(X,Y,N:tl.constexpr,KB:tl.constexpr):
    r=tl.program_id(0)*256+tl.arange(0,256)
    k=r//N
    q=r%N
    x=tl.load(X+q//16*(KB*16)+k*16+q%8*2+q%16//8,mask=k<KB,other=0)
    tl.store(Y+r,x,mask=k<KB)

def repack(w,s):
    import torch
    k,n=w.shape
    wt=torch.empty((n,k),device=w.device,dtype=w.dtype)
    st=torch.empty((k//32,n),device=s.device,dtype=s.dtype)
    _unpack[(n//16,triton.cdiv(k//32,8))](w.view(torch.int32),wt.view(torch.int32),k//32,8,num_warps=4)
    _unswizzle[(triton.cdiv(n*(k//32),256),)](s,st,n,k//32,num_warps=2)
    return wt,st
_KNOWN={(5120,1792),(1280,4096),(1024,5120),(5120,576),(288,5120),
        (6144,3200),(1280,16384),(4096,5120),(5120,2304),(1152,5120),
        (6144,12800),(6144,25600)}
def run(xq,xs,layer,y,k,n,split):
    m=xq.shape[0]
    if (k,n)not in _KNOWN or m<640 or m>4096 or not xq.is_contiguous()or not xs.is_contiguous():return False
    bm,bn,warps,st,layout,gm=128,128,4,3,2,8
    if (k,n)==(5120,576):
        bn=64
        if m>=3072:st,gm=2,1
    elif (k,n)==(288,5120) and split:
        bm,layout,gm=64,4,1
    elif (k,n)==(5120,1792) and split and m>=3072:
        layout,st,gm=4,2,1
    elif (k,n)==(1280,4096) and split and m<=2400:
        bn,layout,gm=64,4,1
    elif (k,n) in ((1280,16384),(4096,5120)):
        gm=4
    elif (k,n)==(1152,5120):
        st,gm=4,1
    if layout==4:
        w,sw=layer.weight,layer.weight_scale
    elif split:
        w,sw=repack(layer.weight,layer.weight_scale)
    else:
        w,sw=layer.weight.t().contiguous(),layer.weight_scale.t().contiguous()
    project[(triton.cdiv(m,bm)*triton.cdiv(n,bn),1)](xq,w,xs,sw,y,m,n,k,bm,bn,layout,st,gm,1,num_warps=warps)
    return True
