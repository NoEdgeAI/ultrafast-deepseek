"""Greedy exact verification for a single native-vocabulary request.

The target model has already selected the global argmax after checking for
padding and logit processors. No candidate is accepted on confidence alone.
"""
import torch
from vllm.triton_utils import tl,triton
from vllm.v1.worker.gpu.sample.output import SamplerOutput

@triton.jit
def _verify_single(best,token_ids,loc,cu,seqlen,mapping,prefill,out,count,rejected,CAP:tl.constexpr):
    i=tl.arange(0,16)
    n=tl.load(cu+1)-tl.load(cu)
    limit=n-1
    truth=tl.load(best+i,mask=i<n,other=-1).to(tl.int64)
    at=tl.load(loc+i+1,mask=i<limit,other=0).to(tl.int64)
    proposal=tl.load(token_ids+at,mask=i<limit,other=-1).to(tl.int64)
    mismatch=tl.min(tl.where((i<limit)&((truth!=proposal)|(proposal<0)),i,limit),0)
    incomplete=tl.load(seqlen)<tl.load(prefill+tl.load(mapping))
    size=tl.where(incomplete,0,mismatch+1)
    tl.store(out+i,tl.where(i<size,truth,-1),mask=i<CAP)
    tl.store(count,size)
    tl.store(rejected,tl.where(incomplete,0,n-size))

def verify(best,ib,sampler,steps):
    assert best.is_contiguous() and 1<=steps<=15
    values=torch.empty((1,steps+1),device=best.device,dtype=torch.int64)
    counts=torch.empty((1,),device=best.device,dtype=torch.int32)
    rejected=torch.empty_like(counts)
    _verify_single[(1,)](best,ib.input_ids,ib.logits_indices,ib.cu_num_logits,ib.seq_lens,
                         ib.idx_mapping,sampler.req_states.prefill_len.gpu,
                         values,counts,rejected,steps+1,num_warps=1)
    return SamplerOutput(sampled_token_ids=values,logprobs_tensors=None,num_nans=None,
                         num_sampled=counts,num_rejected=rejected)
