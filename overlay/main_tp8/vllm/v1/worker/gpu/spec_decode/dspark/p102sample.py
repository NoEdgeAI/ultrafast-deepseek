# SPDX-License-Identifier: Apache-2.0
# A sparse, single-stream specialization of vLLM's Gumbel-max draft sampler.
# Other vocab positions in this exact DSpark path are -inf. Preserve the token
# IDs as RNG offsets, the original draft salt, and the full pre-temperature cache.
import torch
from vllm.triton_utils import tl, triton, tldevice
from vllm.v1.worker.gpu.sample.gumbel import tl_rand32, tl_rand64, _DRAFT_NOISE_SALT

@triton.jit
def _choose(dense,inds,slot,temps,seeds,positions,output,fp64:tl.constexpr):
    ix=tl.arange(0,1024)
    ids=tl.load(inds+ix).to(tl.int32)
    q=tl.load(dense+ids).to(tl.float32)
    row=tl.load(slot).to(tl.int64)
    temp=tl.load(temps+row,mask=row>=0,other=0.).to(tl.float32)
    if temp!=0.:
        q=q/temp
    if fp64:
        q=q.to(tl.float64)
    if temp!=0.:
        seed=tl.load(seeds+row,mask=row>=0,other=0)
        where=tl.load(positions)-1+_DRAFT_NOISE_SALT
        key=tl.randint(seed,where)
        if fp64:
            u=tl_rand64(key,ids,includes_zero=False)
            g=-tl.log(-tl.log(u))
        else:
            u=tl_rand32(key,ids,includes_zero=False)
            g=-tl.log(-tldevice.log1p(-u))
        q=q+g
    peak=tl.max(q,0)
    # Vocab-sharded candidate order isn't sorted. Ties must choose the smaller ID.
    winner=tl.min(tl.where(q==peak,ids,2147483647),0)
    tl.store(output,tl.where((peak==float("-inf")) | (winner==2147483647),0,winner))

@triton.jit
def _publish(src,slot,dst,ds0,ds1,step:tl.constexpr,V:tl.constexpr):
    j=tl.program_id(0)*1024+tl.arange(0,1024)
    k=tl.load(slot).to(tl.int64)
    valid=(k>=0)&(j<V)
    x=tl.load(src+j,mask=valid,other=-float('inf'))
    tl.store(dst+k*ds0+step*ds1+j,x,mask=valid)

def sparse(dense,inds,idx,temp,seeds,pos,cache,step,fp64,out):
    if not (dense.shape==(1,129280) and inds.shape==(1,1024) and inds.dtype==torch.long
        and idx.numel()==pos.numel()==out.numel()==1 and cache is not None
        and cache.shape[-1]==129280 and cache.stride(-1)==1 and dense.is_contiguous() and inds.is_contiguous()):
        return None
    _choose[(1,)](dense,inds,idx,temp,seeds,pos,out,fp64,num_warps=8)
    _publish[(127,)](dense,idx,cache,cache.stride(0),cache.stride(1),step,129280,num_warps=4)
    return out
