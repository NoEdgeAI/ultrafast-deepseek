"""Separate proposal and block-test draws by round and slot.

This never changes model positions, KV addresses, penalties or correction
draws. An anchor monotonically advances by >=1 after each sampled batch.
8 * anchor + slot is injective for a seven-slot proposal and its bonus.
The largest request has 2^20 positions. Reserve 2^25 and 2^26 for this map;
the installed draft Gumbel transform additionally applies its 2^30 salt.
"""
from vllm.triton_utils import tl,triton
import torch

@triton.jit
def _address(Pos,Out,Gate,N,SHIFT:tl.constexpr,BIAS:tl.constexpr):
    j=tl.arange(0,8)
    a=tl.load(Pos).to(tl.int64)-SHIFT
    p=tl.load(Pos+j,mask=j<N,other=0).to(tl.int64)
    key=a*8+j+BIAS+SHIFT
    if Gate is not None:
        key=tl.where(tl.load(Gate)!=0,key,p)
    tl.store(Out+j,key,mask=j<N)

def keys(pos,gate,draft):
    assert pos.is_contiguous()and 0<pos.numel()<=8 and pos.dtype in (torch.int64,torch.int32)
    out=torch.empty_like(pos)
    _address[(1,)](pos,out,gate,pos.numel(),int(draft),(1<<25)if draft else (1<<26),num_warps=1)
    return out
def for_reference(pos,n,block):
    if not block or n!=1 or not 1<pos.numel()<=8:return pos
    from vllm import p102_observe as obs
    if not obs.independent:return pos
    return keys(pos.contiguous(),None,False)

