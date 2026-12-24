"""Validated CUDA graph replays of singleton decode attention metadata.
The primary forward graph, per-request sampling state and KV writes stay in
their normal locations. An eager run gets the last word on every audit.
"""
from __future__ import annotations
import collections,dataclasses,itertools,json,time,os
import torch
from vllm import p102_native219 as _sig219
from vllm.config.compilation import CUDAGraphMode
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.logger import init_logger
logger=init_logger(__name__)

def tensors(obj,n):
    # Dynamic device-backed fields used by the attention layer. Audit full
    # block tables and all live rows. Deduplicate tied layers and aliases.
    seen=set();found={};aliases=set()
    def inspect(v,prefix):
        if v is None or id(v)in seen:return
        seen.add(id(v))
        if isinstance(v,torch.Tensor):
            if not v.is_cuda or not v.numel():return
            if v.ndim and v.size(0)>=4096 and v.size(0)>n and v.size(-1)<=4096:
                v=v[:n]
            key=signature(v)
            if key in aliases:return
            aliases.add(key)
            found[prefix]=v
        elif isinstance(v,dict):
            for k,t in v.items():inspect(t,prefix+'/'+str(k))
        elif isinstance(v,(list,tuple)):
            for j,t in enumerate(v):inspect(t,prefix+'/'+str(j))
        elif dataclasses.is_dataclass(v):
            for a in dataclasses.fields(v):inspect(getattr(v,a.name),prefix+'/'+a.name)
    inspect(obj,'')
    return found
def signature(t):
    return (t.data_ptr(),t.shape,t.stride(),t.dtype,t.device)
def bytes_view(value):
    return value.contiguous().view(-1).view(torch.uint8)
def eligible(r,b,mode,blocks,slots,groups,config,for_capture):
    if for_capture or mode!=CUDAGraphMode.FULL:return False
    if r.max_num_reqs!=1 or r.dp_size!=1 or r.pcp_manager is not None or r.use_dcp:return False
    if b.num_reqs!=1 or b.num_reqs_after_padding!=1 or b.has_prefill or (b.has_structured_output_reqs and not getattr(b,"_p102_tool136",0)&2):return False
    m=b.num_tokens
    if not 2<=m<=8 or b.num_tokens_after_padding!=m or b.num_draft_tokens!=m-1 or b.max_query_len!=8:return False
    if not (r.adaptive_verification is not None and r.speculator is not None and r.model_state.__class__.__name__=='DeepseekV41ModelState'):return False
    if b.idx_mapping_np[0]!=0 or b.query_start_loc.numel()!=2 or b.seq_lens.numel()!=1:return False
    if int(b.query_start_loc_np[-1])!=m or int(b.num_scheduled_tokens[0])!=8 or b.prompt_lens is not None:return False
    if int(b.seq_lens_cpu_upper_bound[0])>1048576 or b.dcp_local_seq_lens is not None:return False
    if not blocks or slots is None or r.lora_config is not None:return False
    if not b.positions.is_cuda or not b.positions.is_contiguous()or not b.seq_lens.is_contiguous():return False
    if torch.cuda.is_current_stream_capturing():return False
    return True
def state_id(b,blocks,slots,groups,conf):
    # Views of the persistent block and per-token arrays can be re-created
    # by the caller. The storage address, layout and object owners must match.
    info=_sig219.layout(b.query_start_loc,b.positions,b.seq_lens,slots,*blocks)
    if info is not None:return (id(groups),id(conf),info)
    return (id(groups),id(conf),*(signature(x)for x in (b.query_start_loc,b.positions,b.seq_lens,slots,*blocks)))
class Program:
    def __init__(self,m,key):
        self.m=m
        self.key=key
        self.cg=None
        self.graph_result=None
        self.ready=False
        self.checked=0
        self.hits=0
        self.unusable=False
        self.mismatched=False
        self.attempts=0
        self.upper=None
    def build(self,fn,side,pool):
        g=torch.cuda.CUDAGraph()
        current=torch.cuda.current_stream()
        side.wait_stream(current)
        with torch.cuda.stream(side):
            g.capture_begin(pool=pool,capture_error_mode='thread_local')
            try:
                values=fn()
            finally:
                g.capture_end()
        current.wait_stream(side)
        assert isinstance(values,dict)and values
        self.cg=g;self.graph_result=values
        logger.info('p102: singleton attention setup captured m=%d',self.m)
    def compare(self,fn,maximum):
        self.cg.replay()
        old=tensors(self.graph_result,self.m)
        total=sum(v.numel()*v.element_size()for v in old.values())
        if not old or total>18*1024**2:
            self.unusable=True
            logger.warning('p102: unhandled attention setup m=%d tensors=%d bytes=%d',self.m,len(old),total)
            return fn()
        prior={k:bytes_view(v).clone()for k,v in old.items()}
        normal=fn()
        after=tensors(normal,self.m)
        if prior.keys()!=after.keys():
            self.unusable=True;self.mismatched=True
            logger.error('p102 attention check failed: different outputs m=%d',self.m)
            return normal
        # Compare as raw bytes. Both sides may contain NaNs in reserved areas.
        cmp=[]
        for k,v in after.items():
            b=bytes_view(v)
            if prior[k].numel()!=b.numel():
                self.unusable=True;self.mismatched=True
                logger.error('p102 attention check failed: shape m=%d',self.m)
                return normal
            cmp.append((prior[k]==b).all())
        with gpu_sync_allowed():
            agree=torch.stack(cmp).cpu().tolist()
        if not all(agree):
            self.unusable=True;self.mismatched=True
            logger.error('p102 attention check failed m=%d fields=%s',self.m,[k for k,z in zip(after,agree)if not z][:4])
            return normal
        self.checked+=1
        if self.upper is None:self.upper=maximum
        if self.checked>=8 and self.upper!=maximum:self.ready=True
        if self.checked in (1,8,24,64,128,256,512):
            logger.info('p102 attention check m=%d count=%d tensors=%d bytes=%d qualified=%d',self.m,self.checked,len(old),total,self.ready)
        return normal
    def apply(self,fn,side,pool,verify,maximum):
        if self.unusable:return fn()
        self.attempts+=1
        if self.cg is None:
            v=fn()
            if self.attempts<3:return v
            try:
                self.build(fn,side,pool)
            except Exception as error:
                self.unusable=True
                logger.warning('p102: setup graph unavailable at m=%d, kept normal path: %s',self.m,str(error)[:260])
            return v
        if verify or not self.ready:return self.compare(fn,maximum)
        self.cg.replay()
        self.hits+=1
        if self.hits in (1,1024,16384):logger.info('p102: singleton setup m=%d replays=%d',self.m,self.hits)
        return self.graph_result

class Setup:
    def __init__(self):
        self.work={}
        self.side=torch.cuda.Stream()
        self.pool=torch.cuda.graph_pool_handle()
    def run(self,fn,key,m,verify,maximum):
        if m not in self.work:self.work[m]=Program(m,key)
        prog=self.work[m]
        if key!=prog.key:
            if not prog.mismatched:
                prog.mismatched=True
                logger.warning('p102: unexpected input layout; keeping standard setup m=%d',m)
            return fn()
        return prog.apply(fn,self.side,self.pool,verify,maximum)

def build(r,b,mode,blocks,slots,groups,conf,for_capture=False):
    from vllm import p102_observe as obs
    def forward():
        return r.model_state.prepare_attn(b,mode,blocks,slots,groups,conf,for_capture=for_capture)
    style=obs.prelude
    if style not in ('check','fast')or obs.current is not None or not eligible(r,b,mode,blocks,slots,groups,conf,for_capture):
        return forward()
    cache=getattr(r,'_p102_setup',None)
    if cache is None:
        cache=r._p102_setup=Setup()
    return cache.run(forward,state_id(b,blocks,slots,groups,conf),b.num_tokens,
                     style=='check',int(b.seq_lens_cpu_upper_bound[0]))

