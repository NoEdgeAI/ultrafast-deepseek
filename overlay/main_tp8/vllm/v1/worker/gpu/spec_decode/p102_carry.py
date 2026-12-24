"""Causal draft-only log-ratio experiment. A token at a physical position is
eligible only if the previous (already completed) target pass also evaluated
that position AND used the same preceding token. A new request always clears
all tags. The same adjusted BF16 logits must feed drawing and correction.
"""
import torch
from vllm.triton_utils import triton,tl

@triton.jit
def _cache(X,Q,L,D,P,C,T,Enabled,Tags,Data,M,R):
    if tl.load(Enabled)==0:return
    i=tl.program_id(1)
    k=tl.program_id(0)
    col=k*512+tl.arange(0,512)
    n=tl.load(C)
    old=i+n
    valid=(i>0)&(n>=1)&(old<M-1)&(old<7)
    token=tl.load(D+old,mask=valid,other=-1).to(tl.int64)
    pos=tl.load(P+old,mask=valid,other=-1).to(tl.int64)
    active=valid&(token>=0)&(pos>=0)
    if k==0:
        tl.store(Tags+i,tl.where(active,pos*1048576+token,-1))
    if active:
        t=tl.load(T).to(tl.float32)
        x=tl.load(X+old*16160+col,mask=col<16160,other=-float('inf')).to(tl.float32)
        q=tl.load(Q+old*129280+16160*R+col,mask=col<16160,other=-float('inf')).to(tl.float32)
        lp=tl.load(L+old)
        lq=tl.load(L+8+old)
        a=tl.log(tl.exp(x/t-lp)+1.e-5)
        b=tl.log(tl.exp(q/t-lq)+1.e-5)
        value=tl.maximum(-4.,tl.minimum(a-b,4.))*.65*t
        tl.store(Data+i*16160+col,value,mask=col<16160)

class Carry:
    def __init__(self,device):
        self.enabled=torch.zeros(1,device=device,dtype=torch.int32)
        self.tags=torch.full((7,),-1,device=device,dtype=torch.int64)
        self.values=torch.zeros((7,16160),device=device,dtype=torch.bfloat16)
    def clear(self,enabled=False):
        self.tags.fill_(-1)
        self.enabled.fill_(int(enabled))
    def emit(self,x,q,l,d,p,c,t,m,rank):
        assert x.is_contiguous() and x.shape==(1,m,16160)
        _cache[(32,7)](x,q,l,d,p,c,t,self.enabled,self.tags,self.values,m,rank,num_warps=4)

