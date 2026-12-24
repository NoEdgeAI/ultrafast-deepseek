"""Short packed text batches. Preserve the owner's exact embedding table,
lookback depth and current history address. No content is sampled or stored.
"""
import ctypes as c
import hashlib
import os
from pathlib import Path
import torch
from vllm import p102_native219 as _sig219
from vllm import p102_exact_embedding29 as rows
from vllm import p102_observe as obs
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

log=init_logger("vllm.p102_stage116")
LIB="dc93fae8609b1de776d777580824c1715df7d9e3c550cb4819fd97be652d3b8b"
entry=None
def library():
    global entry
    if entry is None:
        p=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80/libstage116.so')
        st=p.lstat()
        if (p.resolve()!=p or not p.is_file() or st.st_uid!=os.getuid()
            or st.st_mode&0o022 or st.st_nlink!=1 or hashlib.sha256(p.read_bytes()).hexdigest()!=LIB):
            raise ValueError("unapproved lookup kernel")
        entry=c.CDLL(str(p)).stage116_run
        entry.argtypes=[c.c_void_p]*9+[c.c_int]*6+[c.c_void_p]
        entry.restype=c.c_int
    return entry

class Staging:
    def __init__(self,owner):
        self.owner=owner
        self.checked=[0]*9
        self.blocks=[False]*9
        self.fn=library()
        self.cache219={}
        self.seen=0
    def views(self,s,b,q,n):
        window=s.lookback_token_ids
        done=q.num_computed_tokens.gpu
        tokens=q.all_token_ids.gpu
        indices=b.idx_mapping
        ids=b.input_ids
        dest=s.encoder_runner.inputs_embeds
        if (window is None or dest is None or n!=ids.numel()or indices.numel()!=1
                or done.numel()!=1 or tokens.ndim!=2 or tokens.shape[0]!=1
                or not 1<=tokens.shape[1]<=1048576 or window.ndim!=2 or
                window.shape[0]!=1 or not 1<=window.shape[1]<=128 or
                ids.ndim!=1 or ids.dtype not in (torch.int,torch.long)
                or indices.dtype!=torch.long or tokens.dtype!=torch.int or
                done.dtype!=torch.int or window.dtype!=torch.int or
                dest.ndim!=2 or dest.shape[1]!=5120 or dest.shape[0]<n
                or dest.dtype!=torch.bfloat16):
            return
        tensors=(window,done,tokens,indices,ids,dest)
        if any(t.device!=self.owner.device or not t.is_contiguous()for t in tensors):return
        out=dest[:n]
        args=(ids.data_ptr(),*self.owner.arguments,out.data_ptr(),indices.data_ptr(),done.data_ptr(),
              tokens.data_ptr(),window.data_ptr(),n,8192,ids.element_size(),tokens.shape[1],window.shape[1],0)
        return out,window,args
    def current219(self,s,b,q,n):
        # The original views() builds and validates every cache entry. Reuse
        # only for an identical destination owner, window and embedding table.
        # Re-readable device state is compared every step, even on a hit.
        if self.checked[n]<12 or obs.prelude=="check"or obs.decode_path=="audit":
            return self.views(s,b,q,n)
        window=s.lookback_token_ids
        dest=s.encoder_runner.inputs_embeds
        pins=_sig219.layout(window,q.num_computed_tokens.gpu,q.all_token_ids.gpu,b.idx_mapping,b.input_ids,dest)
        if pins is None:return self.views(s,b,q,n)
        hit=self.cache219.get(n)
        if (hit is not None and hit[0]==pins and hit[1]is window and hit[2]is dest
            and hit[3]==tuple(self.owner.arguments) and hit[4]==self.owner.device
            and _sig219.layout(hit[5][0])==hit[6]):
            return hit[5]
        pack=self.views(s,b,q,n)
        if pack is not None:
            self.cache219[n]=(pins,window,dest,tuple(self.owner.arguments),self.owner.device,pack,_sig219.layout(pack[0]))
        return pack
    def stage(self,s,b,q,media=0):
        n=b.num_tokens
        if self.blocks[n]:return
        pack=self.current219(s,b,q,n)
        if pack is None:return
        out,window,args=pack
        rc=self.fn(*args,torch.cuda.current_stream(self.owner.device).cuda_stream)
        if rc:raise RuntimeError(("embedding/lookback launch",rc))
        if media==1 or (media==0 and self.checked[n]<12) or obs.decode_path=="audit"or obs.prelude=="check":
            before=out.clone();history=window.clone()
            baseline=s.prepare_inputs_embeds({},b,q)
            model_args=s.prepare_inputs(b,q)
            same=(set(model_args)=={"lookback_token_ids"} and model_args["lookback_token_ids"]is window
                and isinstance(baseline,torch.Tensor) and baseline.data_ptr()==out.data_ptr()
                and baseline.shape==before.shape)
            with gpu_sync_allowed():
                same=(same and torch.equal(before.view(torch.int16),baseline.view(torch.int16))
                      and torch.equal(window,history))
            if media:
                # Every shadow call returns the original tensors regardless
                # of the comparison. Never introduce a per-rank branch.
                name="image286_check" if same else "image286_mismatch"
                if not same:
                    log.error("p102 image286 mismatch width=%d",n)
                else:
                    self.checked[n]+=1
                    if self.checked[n] in (1,4,12):log.info("p102 image286 verified width=%d count=%d",n,self.checked[n])
                if obs.decode_path=="audit":obs.audit_counts[name]=obs.audit_counts.get(name,0)+1
                return baseline,model_args
            if not same:
                self.blocks[n]=True
                log.error("p102 audit discrepancy stage116 m=%d",n)
            else:
                self.checked[n]+=1
                if self.checked[n]in(1,12):log.info("p102 stage116 verified m=%d count=%d",n,self.checked[n])
                if obs.decode_path=="audit":
                    obs.audit_counts["stage116"]=obs.audit_counts.get("stage116",0)+1
            return baseline,model_args
        self.seen+=1
        if media:
            if self.seen in (1,32,1024):log.info("p102 image286 active count=%d",self.seen)
        elif self.seen in(1,1024,16384):log.info("p102 stage116 replay count=%d",self.seen)
        return out,{"lookback_token_ids":window}

def launch(r,b,scheduled):
    s=r.model_state
    obj=rows.instance
    mark=getattr(r,"_p102_stage116",None)
    allow=getattr(r,"_image286",None)
    media=0
    if allow is not None:
        if mark is not None or allow[1]not in (1,2):return
        mark,media=allow
    if (mark is None or obj is None or scheduled or obs.current is not None
        or obs.decode_path not in ("fast","audit","trace")or obs.prelude not in ("fast","check")
        or b.num_reqs!=1 or b.num_reqs_after_padding!=1 or b.has_prefill
        or b.req_ids[0]!=mark or b.num_tokens_after_padding!=b.num_tokens
        or not 4<=b.num_tokens<=8 or b.num_draft_tokens!=b.num_tokens-1
        or (b.has_structured_output_reqs and not getattr(b,"_p102_tool136",0)&2)or b.idx_mapping_np[0]!=0
        or b.num_computed_tokens_np[0]<b.prefill_len_np[0] or s.__class__.__name__!="DeepseekV41ModelState"
        or not s.supports_mm_inputs or s.prompt_embeds_state is not None
        or s.rope_state is not None or s.encoder_runner.is_realtime
        or getattr(s,"mm_pruner",None)is not None or r.lora_config is not None
        or r.max_num_reqs!=1 or r.dp_size!=1 or r.use_dcp or r.pcp_manager is not None
        or torch.cuda.is_current_stream_capturing()):return
    if media:
        # A separate cache from ordinary text avoids reusing its calibration.
        # Gatherer has no images when !realtime and the request is decoding.
        state=getattr(r,"_image_data286",None)
        if state is None or state.owner is not obj:
            state=r._image_data286=Staging(obj)
        return state.stage(s,b,r.req_states,media)
    state=getattr(r,"_stage116_data",None)
    if state is None or state.owner is not obj:
        state=r._stage116_data=Staging(obj)
    return state.stage(s,b,r.req_states)

