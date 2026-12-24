"""P102 TP=8 singleton stochastic DSpark verifier.
Keep vLLM's 8192-wide FP32 sector boundaries, seed stream, untruncated
target vocabulary, and full block rejection correction. The 224 columns
of per-rank skew are repaired by a bounded exchange. Inputs are raw
head logits, never processed scores. Forcing/logprobs use vLLM upstream.
"""
import torch
from vllm.triton_utils import triton, tl, tldevice
from vllm.v1.worker.gpu.sample.gumbel import tl_rand32, gumbel_noised_argmax

@triton.jit
def _realign(X,H,Q,D,T,Z,W,M,R,B:tl.constexpr):
    col=tl.program_id(0)*B+tl.arange(0,B)
    i=tl.program_id(1)
    r=tl.program_id(2)
    owner=r+R
    k=owner*16384+col
    v=col+owner*224
    t=tl.load(T).to(tl.float32)
    idx=(r*M+i)*16160
    hi=((owner+1)*M+i)*1568
    src=tl.load(X+idx+v,mask=v<16160,other=-float('inf'))
    add=tl.load(H+hi+v-16160,mask=(v>=16160)&(owner<7),other=-float('inf'))
    y=tl.where(v<16160,src,add).to(tl.float32)/t
    valid=tl.load(D+i+1,mask=i+1<M,other=-1)>=0
    q=tl.load(Q+i*129280+k,mask=(k<129280)&valid,other=-float('inf')).to(tl.float32)/t
    base=(r*M+i)*16384+col
    tl.store(Z+base,y)
    tl.store(W+base,q)

@triton.jit
def _stats(Z,W,D,A,M,R):
    j=tl.program_id(0)
    i=tl.program_id(1)
    r=tl.program_id(2)
    k=tl.arange(0,8192)
    offset=(r*M+i)*16384+j*8192
    out=(r*M+i)*12+j
    d=tl.load(D+i+1,mask=i+1<M,other=-1).to(tl.int32)
    u=d-((r+R)*16384+j*8192)
    owns=(u>=0)&(u<8192)
    z=tl.load(Z+offset+k)
    p=tl.max(z,axis=0)
    tl.store(A+out,p)
    tl.store(A+out+2,tl.where(p>float('-inf'),tl.sum(tl.exp(z-p),axis=0),0.))
    w=tl.load(W+offset+k)
    b=tl.max(w,axis=0)
    tl.store(A+out+4,b)
    tl.store(A+out+6,tl.where(b>float('-inf'),tl.sum(tl.exp(w-b),axis=0),0.))
    tl.store(A+out+8,tl.load(Z+offset+u,mask=owns,other=0.))
    tl.store(A+out+10,tl.load(W+offset+u,mask=owns,other=0.))

@triton.jit
def _norm(A,D,L,M):
    i=tl.program_id(0)
    j=tl.arange(0,16)
    idx=((j//2)*M+i)*12+j%2
    p=tl.load(A+idx)
    s=tl.load(A+idx+2)
    q=tl.load(A+idx+4)
    u=tl.load(A+idx+6)
    pm=tl.max(p,0)
    qm=tl.max(q,0)
    lp=pm+tl.log(tl.sum(s*tl.exp(p-pm),0))
    lq=qm+tl.log(tl.sum(u*tl.exp(q-qm),0))
    pd=tl.sum(tl.load(A+idx+8),0)
    qd=tl.sum(tl.load(A+idx+10),0)
    ok=tl.load(D+i+1,mask=i+1<M,other=-1)>=0
    tl.store(L+i,lp)
    tl.store(L+i+8,tl.where(ok,lq,0.))
    tl.store(L+i+16,tl.where(ok,(pd-lp)-(qd-lq),0.))

@triton.jit
def _prefix(L,M):
    v=tl.zeros((),tl.float32)
    for i in tl.static_range(0,7):
        a=tl.load(L+16+i,mask=i<M,other=0.)
        tl.store(L+24+i,v)
        v=tl.minimum(v+a,0.)
    tl.store(L+31,v)

@triton.jit
def _mass(Z,W,L,F,M):
    j=tl.program_id(0)
    i=tl.program_id(1)
    r=tl.program_id(2)
    base=(r*M+i)*16384+j*8192
    col=tl.arange(0,8192)
    x=tl.load(Z+base+col)-tl.load(L+i)
    y=tl.load(W+base+col)-tl.load(L+i+8)
    w=tl.exp(tl.load(L+i+24))
    part=tl.sum(tl.maximum(w*tl.exp(x)-tl.exp(y),0.),axis=0)
    tl.store(F+(r*M+i)*4+j,part)

@triton.jit
def _winners(Z,W,L,Pos,D,T,S,Best,M,R,B:tl.constexpr):
    j=tl.program_id(0)
    i=tl.program_id(1)
    r=tl.program_id(2)
    k=j*B+tl.arange(0,B)
    key=(r+R)*16384+k
    idx=(r*M+i)*16384+k
    raw=tl.load(Z+idx)
    x=raw-tl.load(L+i)+tl.load(L+i+24)
    y=tl.load(W+idx)-tl.load(L+i+8)
    ratio=tl.exp(y-x)
    corr=tl.where(ratio<1.,x+tldevice.log1p(-ratio),float('-inf')).to(tl.float32)
    valid=tl.load(D+i+1,mask=i+1<M,other=-1)>=0
    logits=tl.where(valid,corr,raw)
    pos=tl.load(Pos+i)
    seed=tl.load(S)
    temp=tl.load(T)
    value,arg=gumbel_noised_argmax(logits,key,key<129280,seed,pos,temp,
                                  IS_DRAFTING=False,USE_FP64=False,APPLY_TEMPERATURE=False)
    n:tl.constexpr=16384//B
    out=(r*M+i)*(2*n)+j
    tl.store(Best+out,value)
    tl.store(Best+out+n,(r+R)*16384+j*B+arg)

@triton.jit
def _best(Best,F,N:tl.constexpr):
    row=tl.program_id(0)
    b=tl.arange(0,N)
    z=tl.load(Best+row*(2*N)+b)
    val,id=tl.max(tl.where(z==z,z,float('-inf')),0,return_indices=True)
    tl.store(F+row*4+2,val)
    tl.store(F+row*4+3,tl.load(Best+row*(2*N)+N+id))

@triton.jit
def _finish(F,L,D,Pos,S,Out,Count,Rejected,M,N,Seq,Pre):
    i=tl.arange(0,8)
    n=tl.load(N+1)-tl.load(N)
    drafts=tl.load(D+i+1,mask=i+1<n,other=-1).to(tl.int64)
    length=tl.min(tl.where(drafts<0,i,7),0)
    # Each mass is the sum of the same sixteen consecutive sectors as vLLM.
    j=tl.arange(0,16)
    loc=((j[None,:]//2)*M+i[:,None]+1)*4+j[None,:]%2
    a=tl.load(F+loc,mask=i[:,None]+1<M,other=0.)
    mass=tl.sum(a,axis=1)
    w=tl.exp(tl.load(L+25+i,mask=i<7,other=0.))
    denom=mass+1.-w
    h=tl.where(i+1<length,tl.where(denom>0.,mass/denom,1.),w)
    pos=tl.load(Pos+i,mask=i<M,other=0)
    u=tl_rand32(tl.load(S),pos,includes_zero=False)
    tau=tl.max(tl.where((i<length)&(u<=h),i+1,0),0)
    score=tl.load(F+(i*M+tau)*4+2)
    winner=tl.argmax(score,axis=0)
    res=tl.load(F+(winner*M+tau)*4+3).to(tl.int64)
    complete=tl.load(Seq)>=tl.load(Pre)
    count=tl.where(complete,tau+1,0)
    tl.store(Out+i,tl.where(i<tau,drafts,tl.where(i==tau,res,-1)))
    tl.store(Count,count)
    tl.store(Rejected,tl.where(complete,n-count,0))

def run(x,q,d,pos,temp,seed,cu,seq,pre,group=None,rank=0,*,bench_local=False,debug=False,round_key=None,carry=None):
    # x dimensions [P,M,16160]. P=1 for TP ranks, P=8 in the offline oracle.
    parts,m,width=x.shape
    assert width in (16160,16384) and 1<m<=8 and x.is_contiguous()
    assert q.is_contiguous() and q.numel()>=7*129280
    assert d.is_contiguous() and pos.is_contiguous()
    assert (parts==1 and (group is not None or bench_local)) or (parts==8 and group is None)
    def gather(v):
        if group is not None:return group.all_gather(v,dim=0)
        if bench_local:return v.expand((8,)+v.shape[1:]).contiguous()
        return v
    def alloc(*shape,dtype=torch.float32):
        return torch.empty(shape,dtype=dtype,device=x.device)
    if (width==16384 and parts==1 and 4<=m<=8 and not bench_local and not debug and carry is None
        and group is not None and type(rank)is int and 0<=rank<8 and round_key is not None
        and x.is_cuda and x.dtype==torch.bfloat16 and q.dtype in (torch.bfloat16,torch.float32)
        and d.dtype==torch.int64 and pos.dtype==torch.int64 and d.shape==pos.shape==(m,)
        and temp.dtype==torch.float32 and seed.dtype==torch.int64 and temp.numel()==seed.numel()==1
        and all(t.device==x.device for t in (q,d,pos,temp,seed,cu,seq,pre,round_key))
        and round_key.numel()==1 and round_key.dtype==torch.int32):
        if m not in _seen244 and torch.cuda.is_current_stream_capturing():
            _seen244.add(m)
            from vllm.logger import init_logger
            init_logger('vllm.verify244').info('p102 verify244 captured m=%d all=129280',m)
        return picked244(x,q,d,pos,temp,seed,cu,seq,pre,group,rank,round_key=round_key)
    if width==16160:halo=gather(x[:,:,:1568].contiguous())
    z=alloc(parts,m,16384)
    w=torch.empty_like(z)
    stats=alloc(parts,m,12)
    if width==16384:
        assert carry is None
        from .p102_aligned import realign
        realign(x,q,d,temp,z,w,m,rank,parts)
    else:_realign[(32,m,parts)](x,halo,q,d,temp,z,w,m,rank,512)
    _stats[(2,m,parts)](z,w,d,stats,m,rank)
    stats=gather(stats)
    lse=alloc(32)
    _norm[(m,)](stats,d,lse,m,num_warps=1)
    _prefix[(1,)](lse,m,num_warps=1)
    final=alloc(parts,m,4)
    _mass[(2,m,parts)](z,w,lse,final,m)
    tmp=alloc(parts,m,32)
    _winners[(16,m,parts)](z,w,lse,pos,d,temp,seed,tmp,m,rank,1024)
    _best[(parts*m,)](tmp,final,16,num_warps=1)
    final=gather(final)
    values=alloc(1,8,dtype=torch.int64)
    counts=alloc(1,dtype=torch.int32)
    rejected=torch.empty_like(counts)
    if round_key is not None:
        from .p102_key import keys
        acceptance=keys(pos,round_key,False)
    else:acceptance=pos
    _finish[(1,)](final,lse,d,acceptance,seed,values,counts,rejected,m,cu,seq,pre,num_warps=1)
    if carry is not None:
        carry.emit(x,q,lse,d,pos,counts,temp,m,rank)
    if debug:return values,counts,rejected,lse,final
    return values,counts,rejected

_seen244=set()
@triton.jit
def _from243(X,Q,D,T,Z,W,A,M,R,Split:tl.constexpr):
    j = tl.program_id(0)
    i = tl.program_id(1)
    r = tl.program_id(2)
    row = i+r*M
    block = j%2
    k = tl.max_contiguous(tl.arange(0,8192),4)
    offset = row*16384+block*8192
    out = row*12+block
    start = (r+R)*16384+block*8192
    d = tl.load(D+i+1,mask=i+1<M,other=-1).to(tl.int32)
    u = d-start
    owns = (u>=0)&(u<8192)
    t = tl.load(T).to(tl.float32)
    if Split:
        # One independent CTA per (sector, distribution). Equal
        # arithmetic order to the two 8192-element source reductions.
        bias = 4*(j//2)
        if j<2:
            src = X+offset
            z = tl.load(src+k,mask=start+k<129280,other=-float('inf')).to(tl.float32)/t
            hit = tl.load(src+u,mask=owns,other=0.).to(tl.float32)/t
            tl.store(Z+offset+k,z)
        else:
            other = Q+i*129280+start
            z = tl.load(other+k,mask=(start+k<129280)&(d>=0),other=-float('inf')).to(tl.float32)/t
            hit = tl.load(other+u,mask=owns,other=0.).to(tl.float32)/t
            tl.store(W+offset+k,z)
        p = tl.max(z,axis=0)
        tl.store(A+out+bias,p)
        tl.store(A+out+bias+2,tl.where(p>float('-inf'),tl.sum(tl.exp(z-p),axis=0),0.))
        tl.store(A+out+8+bias//2,hit)
    else:
        z=tl.load(X+offset+k,mask=start+k<129280,other=-float('inf')).to(tl.float32)/t
        w=tl.load(Q+i*129280+start+k,mask=(start+k<129280)&(d>=0),other=-float('inf')).to(tl.float32)/t
        tl.store(Z+offset+k,z)
        tl.store(W+offset+k,w)
        p=tl.max(z,axis=0)
        tl.store(A+out,p)
        tl.store(A+out+2,tl.where(p>float('-inf'),tl.sum(tl.exp(z-p),axis=0),0.))
        b=tl.max(w,axis=0)
        tl.store(A+out+4,b)
        tl.store(A+out+6,tl.where(b>float('-inf'),tl.sum(tl.exp(w-b),axis=0),0.))
        tl.store(A+out+8,tl.load(X+offset+u,mask=owns,other=0.).to(tl.float32)/t)
        tl.store(A+out+10,tl.load(Q+i*129280+start+u,mask=owns,other=0.).to(tl.float32)/t)
@triton.jit
def _mass243(Z,W,L,F,M,Best,N:tl.constexpr):
    j=tl.program_id(0)
    i=tl.program_id(1)
    r=tl.program_id(2)
    base=(r*M+i)*16384+j*8192
    col=tl.arange(0,8192)
    x=tl.load(Z+base+col)-tl.load(L+i)
    y=tl.load(W+base+col)-tl.load(L+i+8)
    w=tl.exp(tl.load(L+i+24))
    part=tl.sum(tl.maximum(w*tl.exp(x)-tl.exp(y),0.),axis=0)
    tl.store(F+(r*M+i)*4+j,part)


    if j==0:
        row=r*M+i
        b=tl.arange(0,N)
        z=tl.load(Best+row*(2*N)+b)
        val,p=tl.max(tl.where(z==z,z,float('-inf')),0,return_indices=True)
        tl.store(F+row*4+2,val)
        tl.store(F+row*4+3,tl.load(Best+row*(2*N)+N+p))

@triton.jit
def _finish243(F,L,D,Pos,S,Out,Count,Rejected,M,N,Seq,Pre,Gate):
    i=tl.arange(0,8)
    n=tl.load(N+1)-tl.load(N)
    drafts=tl.load(D+i+1,mask=i+1<n,other=-1).to(tl.int64)
    length=tl.min(tl.where(drafts<0,i,7),0)
    # Each mass is the sum of the same sixteen consecutive sectors as vLLM.
    j=tl.arange(0,16)
    loc=((j[None,:]//2)*M+i[:,None]+1)*4+j[None,:]%2
    a=tl.load(F+loc,mask=i[:,None]+1<M,other=0.)
    mass=tl.sum(a,axis=1)
    w=tl.exp(tl.load(L+25+i,mask=i<7,other=0.))
    denom=mass+1.-w
    h=tl.where(i+1<length,tl.where(denom>0.,mass/denom,1.),w)
    pos=tl.load(Pos+i,mask=i<M,other=0)
    if Gate is not None:
        alt=tl.load(Pos).to(tl.int64)*8+i+(1<<26)
        pos=tl.where((tl.load(Gate)!=0)&(i<M),alt.to(pos.dtype),pos)
    u=tl_rand32(tl.load(S),pos,includes_zero=False)
    tau=tl.max(tl.where((i<length)&(u<=h),i+1,0),0)
    score=tl.load(F+(i*M+tau)*4+2)
    winner=tl.argmax(score,axis=0)
    res=tl.load(F+(winner*M+tau)*4+3).to(tl.int64)
    complete=tl.load(Seq)>=tl.load(Pre)
    count=tl.where(complete,tau+1,0)
    tl.store(Out+i,tl.where(i<tau,drafts,tl.where(i==tau,res,-1)))
    tl.store(Count,count)
    tl.store(Rejected,tl.where(complete,n-count,0))




def picked244(x,q,d,pos,temp,seed,cu,seq,pre,group=None,rank=0,*,bench_local=False,debug=False,round_key=None,carry=None):
    parts,m,width=x.shape
    assert width==16384 and carry is None and 2<=m<=8 and x.is_contiguous() and q.is_contiguous() and q.numel()>=7*129280
    assert d.is_contiguous() and pos.is_contiguous() and 0<=rank<8
    assert (parts==1 and (group is not None or bench_local))or(parts==8 and group is None and rank==0)
    mix,k,b=2,1,256
    def gather(v):
        if group is not None:return group.all_gather(v,dim=0)
        if bench_local:return v.expand((8,)+v.shape[1:]).contiguous()
        return v
    def alloc(*shape,dtype=torch.float32):return torch.empty(shape,dtype=dtype,device=x.device)
    z=alloc(parts,m,16384);w=torch.empty_like(z);a=alloc(parts,m,12)
    if mix==0:
        from vllm.v1.worker.gpu.spec_decode.p102_aligned import realign
        realign(x,q,d,temp,z,w,m,rank,parts)
        _stats[(2,m,parts)](z,w,d,a,m,rank)
    else:
        _from243[(4 if mix==2 else 2,m,parts)](x,q,d,temp,z,w,a,m,rank,mix==2,num_warps=4)
    stats=gather(a)
    lse=alloc(32)
    _norm[(m,)](stats,d,lse,m,num_warps=1)
    _prefix[(1,)](lse,m,num_warps=1)
    final=alloc(parts,m,4)
    count=16384//b
    tmp=alloc(parts,m,2*count)
    if not k:_mass[(2,m,parts)](z,w,lse,final,m)
    _winners[(count,m,parts)](z,w,lse,pos,d,temp,seed,tmp,m,rank,b)
    if k:_mass243[(2,m,parts)](z,w,lse,final,m,tmp,count,num_warps=4)
    else:_best[(parts*m,)](tmp,final,count,num_warps=1)
    final=gather(final)
    values=alloc(1,8,dtype=torch.int64)
    counts=alloc(1,dtype=torch.int32)
    rejected=torch.empty_like(counts)
    _finish243[(1,)](final,lse,d,pos,seed,values,counts,rejected,m,cu,seq,pre,round_key,num_warps=1)
    if debug:return values,counts,rejected,lse,final,z,w,a
    return values,counts,rejected
