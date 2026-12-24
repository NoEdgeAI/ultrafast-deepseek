"""Restrict only masked queries in a single DSpark draft.

No token ids or stochastic draws enter this function. Prefix slots see their
original context and first K mask/anchor slots together. All trailing queries
keep the original seven slots. Causal target rows never call this hook.
"""
import torch
from vllm.triton_utils import triton,tl
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
logger=init_logger(__name__)
seen=set()

@triton.jit
def _clip(Cu,Indices,Lens,STRIDE:tl.constexpr,K:tl.constexpr):
    i=tl.program_id(0)
    a=tl.load(Cu)
    b=tl.load(Cu+1)
    n=tl.load(Lens+i)
    begin=n-7+K
    active=(a==0)&(b==7)&(n>=7)&(n<=135)
    c=tl.arange(0,4)
    tl.store(Indices+i*STRIDE+begin+c,-1,mask=active&(c<7-K))
    tl.store(Lens+i,begin,mask=active)

def clip(cu,indices,lens,n,window,k):
    if not (k in (4,5,6) and window==128 and 7<=n<=8 and cu.numel()==2
        and indices.shape[-1]==192 and indices.stride(-1)==1 and indices.stride(0)>=192
        and indices.dtype==torch.int32 and lens.dtype==torch.int32 and lens.is_contiguous()):return False
    _clip[(k,)](cu,indices,lens,indices.stride(0),k,num_warps=1)
    return True

def mask(cu,indices,lens,n,window):
    from vllm import p102_observe as lab
    k=lab.horizon7
    if k not in (4,5,6) or lab.current is not None:return
    once=k not in seen
    audit=lab.decode_path=='audit' and not torch.cuda.is_current_stream_capturing()
    check=audit and lab.audit_counts.get('horizon',0)<40
    if check:before=indices[:n].clone();length=lens[:n].clone()
    ok=clip(cu,indices,lens,n,window,k)
    if once:
        seen.add(k)
        logger.info("p102: draft mask prefix=%d shape=%s n=%d window=%d applied=%d",k,tuple(indices.shape),n,window,ok)
    if check:
        if not ok:raise RuntimeError('unexpected mask shape')
        row=torch.arange(n,device=lens.device)
        col=torch.arange(indices.size(-1),device=lens.device)
        goal=torch.where((row<k)&(length>=7),length-7+k,length)
        expected=torch.where(col[None,None,:]<goal[:,None,None],before,-1)
        good=(cu[0]==0)&(cu[1]==7)&(lens[:n]==goal).all()&(indices[:n]==expected).all()
        with gpu_sync_allowed():
            if not good.item():logger.error('p102 audit discrepancy mask7')
        lab.audit_counts['horizon']=1+lab.audit_counts.get('horizon',0)

