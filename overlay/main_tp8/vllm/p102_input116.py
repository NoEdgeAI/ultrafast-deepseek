"""Reuse only the unmodified views of persistent one-slot input buffers.
Every call still has new host-side lengths, mappings, and request metadata.
"""
from vllm.v1.worker.gpu.input_batch import InputBatch
import torch
from vllm import p102_native219 as _sig219
import numpy as np

class Fixed:
    def __init__(self,owners,m):
        zero,local,seq,length,word,pos,pad,cu=owners
        self.values=(zero[:1],zero[:m],local[:m],length[:1],word[:m],pos[:m],pad[:m],seq[:m],cu[:2])
        self.sources=owners
        self.pin=_sig219.layout(*owners)
        self.data=None if self.pin is not None else tuple(t.data_ptr()for t in owners)
    def same(self,owners):
        if not all(left is right for left,right in zip(self.sources,owners)):return False
        if self.pin is not None:return self.pin==_sig219.layout(*owners)
        return self.data==tuple(t.data_ptr()for t in owners)

def batch(idx,r,b,m):
    a=r.adaptive_verification;t=r.input_buffers;s=r.req_states
    owners=(idx.zero,idx.local,idx.seq,t.seq_lens,t.input_ids,t.positions,t.is_padding,a._cu_num_logits)
    table=getattr(idx,'_views116',None)
    if table is None:table=idx._views116={}
    slot=table.get(m)
    if slot is None or not slot.same(owners):
        slot=table[m]=Fixed(owners,m)
    mapping,expanded,local,length,ids,positions,padding,logits,cu=slot.values
    bound=b.num_scheduled_tokens
    done=s.num_computed_tokens_np[b.idx_mapping_np]
    ceiling=torch.from_numpy(np.add(done,bound,dtype=np.int32))
    a._batch_budget=None
    return InputBatch(req_ids=b.req_ids,num_reqs=1,num_reqs_after_padding=1,idx_mapping=mapping,
        idx_mapping_np=b.idx_mapping_np,expanded_idx_mapping=expanded,expanded_local_pos=local,
        num_scheduled_tokens=bound,num_tokens=m,num_tokens_after_padding=m,num_draft_tokens=m-1,
        num_draft_tokens_per_req=np.array([7],dtype=np.int32),query_start_loc=a.query_start_loc,
        query_start_loc_np=np.array([0,m],dtype=np.int32),seq_lens=length,seq_lens_cpu_upper_bound=ceiling,
        dcp_local_seq_lens=None,num_computed_tokens_np=done,prefill_len_np=b.prefill_len_np,
        num_computed_prefill_tokens_np=b.num_computed_prefill_tokens_np,is_prefilling_np=b.is_prefilling_np,
        has_prefill=False,input_ids=ids,positions=positions,is_padding=padding,logits_indices=logits,
        cu_num_logits=cu,cu_num_logits_np=np.array([0,8],dtype=np.int32),
        has_structured_output_reqs=False,prompt_lens=None,max_query_len=8)

