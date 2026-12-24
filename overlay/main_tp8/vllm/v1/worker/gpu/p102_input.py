"""One fused input preparation launch for the one-slot TP8 engine.
Keeps the full CPU upper bounds even when the verifier takes a prefix.
"""
import torch,numpy as np
from vllm.triton_utils import triton,tl
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.logger import init_logger
from vllm.config.compilation import CUDAGraphMode
log=init_logger(__name__)
@triton.jit
def _once(Cu,Q,Caps,Non,Tokens,Pos,Lengths,Padding,Step,Last,Pre,Draft,M):
    j=tl.arange(0,8)
    start=tl.load(Step)
    end=start+M
    pre=tl.load(Pre)
    last=tl.load(Last)
    drafts=tl.load(Draft+j-1,mask=(j>0)&(j<M),other=0)
    active=(end>pre)&((j>0)|(start>=pre))
    tl.store(Tokens+j,tl.where(j==0,last,drafts),mask=(j<M)&active)
    tl.store(Pos+j,start+j,mask=j<M)
    tl.store(Padding+j,0,mask=j<M)
    tl.store(Lengths,end)
    tl.store(Cu,0);tl.store(Cu+1,M)
    tl.store(Q,0);tl.store(Q+1,M)
    tl.store(Caps,M-1);tl.store(Non,1)
class Indices:
    def __init__(self,dev):
        self.seq=torch.arange(8,dtype=torch.int64,device=dev)
        self.local=self.seq.int()
        self.zero=torch.zeros(8,dtype=torch.int64,device=dev)
        self.n=[0]*9
        self.blocked=False
        self.checked136=[0]*9
    def fast(self,r,o,b,m):
        a=r.adaptive_verification
        t=r.input_buffers
        s=r.req_states
        def dispatch():
            _once[(1,)](a._cu_num_logits,a.query_start_loc,a._batch_draft_capacity,a._num_non_draft_tokens,
                       t.input_ids,t.positions,t.seq_lens,t.is_padding,s.num_computed_tokens.gpu,
                       s.last_sampled_tokens,s.prefill_len.gpu,s.draft_tokens,m,num_warps=1)
        from . import p102_bundle
        p102_bundle.drive(r,self,m,dispatch)
        if 4<=m<=8 and getattr(r,"_p102_stage116",None)==b.req_ids[0]and b.req_ids[0]is not None:
            from vllm.p102_input116 import batch
            return batch(self,r,b,m)
        bound=b.num_scheduled_tokens
        done=s.num_computed_tokens_np[b.idx_mapping_np]
        top=torch.from_numpy(np.add(done,bound,dtype=np.int32))
        a._batch_budget=None
        return InputBatch(req_ids=b.req_ids,num_reqs=1,num_reqs_after_padding=1,idx_mapping=self.zero[:1],
               idx_mapping_np=b.idx_mapping_np,expanded_idx_mapping=self.zero[:m],expanded_local_pos=self.local[:m],
               num_scheduled_tokens=bound,num_tokens=m,num_tokens_after_padding=m,num_draft_tokens=m-1,
               num_draft_tokens_per_req=np.array([7],dtype=np.int32),query_start_loc=a.query_start_loc,
               query_start_loc_np=np.array([0,m],dtype=np.int32),seq_lens=t.seq_lens[:1],seq_lens_cpu_upper_bound=top,
               dcp_local_seq_lens=None,num_computed_tokens_np=done,prefill_len_np=b.prefill_len_np,
               num_computed_prefill_tokens_np=b.num_computed_prefill_tokens_np,is_prefilling_np=b.is_prefilling_np,
               has_prefill=False,input_ids=t.input_ids[:m],positions=t.positions[:m],is_padding=t.is_padding[:m],
               logits_indices=self.seq[:m],cu_num_logits=a._cu_num_logits[:2],cu_num_logits_np=np.array([0,8],dtype=np.int32),
               has_structured_output_reqs=False,prompt_lens=None,max_query_len=8)
def copy(b):
    return {k:(v.clone() if isinstance(v,torch.Tensor) else v)for k,v in vars(b).items()}
def equal(a,ref):
    compare=[]
    for k,v in vars(ref).items():
        orig=a[k]
        if isinstance(v,torch.Tensor):
            if v.dtype!=orig.dtype or v.shape!=orig.shape:return False
            if v.is_cuda:compare.append((orig==v).all())
            elif not torch.equal(v,orig):return False
        elif isinstance(v,np.ndarray):
            if v.dtype!=orig.dtype or not np.array_equal(orig,v):return False
        elif orig!=v:return False
    with gpu_sync_allowed():
        return bool(torch.stack(compare).all().item())
def prepare(r,o,b,d):
    from vllm import p102_observe as obs
    style=obs.prelude
    from vllm.p102_admit50 import matches136
    scoped136=o.has_structured_output_requests and matches136(r,b.req_ids,2)
    a=r.adaptive_verification
    m=b.num_tokens
    if (style not in ('fast','check') or obs.current is not None or b.has_prefill or d.cg_mode!=CUDAGraphMode.FULL
       or r.max_num_reqs!=1 or a is None or not 2<=m<=8 or m!=d.num_tokens or d.num_reqs not in (1,None)
       or r.use_dcp or r.pcp_manager is not None or r.lora_config is not None or r.model_config.rswa_window is not None
       or r.model_state.num_new_sampled_tokens_per_step!=1 or a._batch_budget is None or a.num_bonus_tokens!=1
       or b.idx_mapping_np[0]!=0 or int(b.num_scheduled_tokens[0])!=8 or r.dp_size!=1
       or r.req_states.draft_tokens.shape!=(1,7)or a.query_start_loc.numel()!=2 or a._cu_num_logits.numel()!=2
       or r.input_buffers.seq_lens.numel()!=1 or (o.has_structured_output_requests and not scoped136)):
        return r.prepare_inputs(o,b,d)
    prev=a._batch_budget
    req=b.req_ids[0]
    if (prev[0].get(req)!=7 or prev[1].get(req)!=1 or prev[2]!=m-1 or
        len(o.scheduled_spec_decode_tokens.get(req,()))!=7 or b.idx_mapping_np.dtype!=np.int64):
        return r.prepare_inputs(o,b,d)
    idx=getattr(r,'_p102_indices',None)
    if idx is None:r._p102_indices=idx=Indices(r.device)
    if idx.blocked:return r.prepare_inputs(o,b,d)
    result=idx.fast(r,o,b,m)
    if scoped136:result.has_structured_output_reqs=o.has_structured_output_requests
    if style=='check'or idx.n[m]<6 or (scoped136 and idx.checked136[m]<6):
        data=copy(result)
        a._batch_budget=prev
        ref=r.prepare_inputs(o,b,d)
        if not equal(data,ref):
            idx.blocked=True
            log.error('p102: decode input mismatch m=%d',m)
        else:
            idx.n[m]+=1
            if scoped136:
                idx.checked136[m]+=1
                if idx.checked136[m]in(1,6):log.info("p102 tool136 inputs m=%d count=%d",m,idx.checked136[m])
            if idx.n[m]in (1,6,16,128):log.info('p102: matching decode inputs m=%d count=%d',m,idx.n[m])
        return ref
    return result
