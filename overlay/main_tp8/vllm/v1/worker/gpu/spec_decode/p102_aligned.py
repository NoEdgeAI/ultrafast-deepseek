"""R11 overlap of the original sharded LM head with the verifier's 8192-column groups.
The draft and target share this storage. Retain the original 16160-wide view for fallback.
"""
import torch,json,os
from pathlib import Path
from vllm.triton_utils import triton,tl
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax
from vllm.distributed import get_tp_group
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.logger import init_logger
from .p102_full import _resolve
log=init_logger(__name__)
V=129280
OLD=16160
WIDTH=16384
def bounds(rank):
    assert 0<=rank<8
    left=rank*WIDTH
    return left,min(left+WIDTH,V)
def install(model,root):
    from safetensors import safe_open
    group=get_tp_group()
    r=group.rank_in_group
    h=model.lm_head
    w=h.weight
    assert group.world_size==8 and w.shape==(OLD,5120) and w.dtype==torch.bfloat16 and w.is_contiguous()
    assert h.tp_size==8 and h.shard_indices.org_vocab_start_index==r*OLD
    assert model.logits_processor.scale==1 and model.logits_processor.soft_cap is None
    assert not hasattr(h,'_align11')
    start,end=bounds(r)
    delta=start-r*OLD
    storage=w.new_zeros((delta+WIDTH,5120))
    storage[:OLD].copy_(w)
    src=Path(root).resolve()
    index=json.loads((src/'model.safetensors.index.json').read_text())['weight_map']
    file=(src/index['head.weight']).resolve()
    assert file.parent==src
    with safe_open(str(file),framework='pt',device='cpu')as fp:
        view=fp.get_slice('head.weight')
        assert tuple(view.get_shape())==(V,5120)
        base=r*OLD
        with gpu_sync_allowed():
            # Validate current shard identity before creating the overlapping view.
            ref=torch.cat([view[base:base+1],view[base+OLD-1:base+OLD]])
            cur=torch.cat([w[:1],w[-1:]]).cpu()
            assert ref.dtype==w.dtype and torch.equal(ref,cur)
        if end>base+OLD:
            storage[OLD:end-base].copy_(view[base+OLD:end])
    w.data=storage[:OLD]
    h._align11=storage[delta:delta+WIDTH]
    assert h._align11.is_contiguous() and h._align11.data_ptr()==w.data_ptr()+delta*5120*2
    log.info('p102 R11 LM shared overlap rank=%d valid=%d extra=%d',r,end-start,(storage.shape[0]-OLD)*10240)
    if os.getenv('P102_VOCAB15')=='1':
        from . import p102_head15
        p102_head15.apply_storage(h,storage,delta,end-start,group)
def linear(h,hidden):
    if getattr(h,'_p102_vocab15_valid',None)is not None:
        from . import p102_head15
        return p102_head15.aligned(hidden,h)
    y=torch.nn.functional.linear(hidden,h._align11)
    assert y.dtype==torch.bfloat16 and y.shape[-1]==WIDTH and y.is_contiguous()
    return y
@triton.jit
def _noise11(Logits,Slot,Temps,Seeds,Pos,Best,R,B:tl.constexpr):
    rr=tl.program_id(1)
    block=tl.program_id(0)
    col=block*B+tl.arange(0,B)
    k=(R+rr)*16384+col
    v=tl.load(Logits+rr*16384+col,mask=k<129280,other=-float('inf')).to(tl.float32)
    slot=tl.load(Slot)
    seed=tl.load(Seeds+slot,mask=slot>=0,other=0)
    temp=tl.load(Temps+slot,mask=slot>=0,other=0.)
    step=tl.load(Pos)-1
    z,i=gumbel_noised_argmax(v,k,k<129280,seed,step,temp,IS_DRAFTING=True,USE_FP64=False,APPLY_TEMPERATURE=True)
    N:tl.constexpr=16384//B
    tl.store(Best+rr*2*N+block,z)
    tl.store(Best+rr*2*N+N+block,(R+rr)*16384+block*B+i)
def draw(logits,ids,temperature,seeds,pos,out,group=None,rank=0):
    parts=logits.numel()//WIDTH
    assert parts==1 if group is not None else parts==8
    tmp=logits.new_empty((parts,2,32),dtype=torch.float32)
    _noise11[(32,parts)](logits,ids,temperature,seeds,pos,tmp,rank,512,num_warps=4)
    if group is not None:
        from . import p102_ballot
        if p102_ballot.draw(group,tmp,ids,out):
            return out
        tmp=group.all_gather(tmp,dim=0)
    _resolve[(1,)](tmp,out,ids,32,num_warps=2)
    return out
@triton.jit
def _already(X,Q,D,T,Z,W,M,R,B:tl.constexpr):
    col=tl.program_id(0)*B+tl.arange(0,B)
    i=tl.program_id(1)
    r=tl.program_id(2)
    k=(r+R)*16384+col
    t=tl.load(T).to(tl.float32)
    base=(r*M+i)*16384+col
    src=tl.load(X+base,mask=k<129280,other=-float('inf'))
    valid=tl.load(D+i+1,mask=i+1<M,other=-1)>=0
    q=tl.load(Q+i*129280+k,mask=(k<129280)&valid,other=-float('inf')).to(tl.float32)/t
    tl.store(Z+base,src.to(tl.float32)/t)
    tl.store(W+base,q)
def realign(x,q,d,temp,z,w,m,rank,parts):
    _already[(32,m,parts)](x,q,d,temp,z,w,m,rank,512)
