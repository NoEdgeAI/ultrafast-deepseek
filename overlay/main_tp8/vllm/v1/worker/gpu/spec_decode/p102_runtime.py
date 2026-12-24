"""Opt-in TP8 sampling graphs and exact DSpark context projection."""
import ctypes as ct
import os
from pathlib import Path
import torch
from vllm.triton_utils import tl,triton
from vllm.distributed import get_tp_group
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
import vllm.p102_observe as lab
from . import p102_prob as prob
from vllm.logger import init_logger
log=init_logger(__name__)

@triton.jit
def _stage(Tok,Pos,Loc,Cu,Seq,Pre,Seed,Temp,I,X,M):
    i=tl.arange(0,8)
    n=tl.load(Cu+1)-tl.load(Cu)
    valid=(i<M)&(i<n)
    j=tl.load(Loc+i,mask=valid,other=0).to(tl.int64)
    d=tl.load(Tok+j,mask=valid,other=-1).to(tl.int64)
    p=tl.load(Pos+j,mask=valid,other=0).to(tl.int64)
    tl.store(I+i,d)
    tl.store(I+i+8,p)
    tl.store(I+16,tl.load(Seed))
    tl.store(I+17,0)
    tl.store(I+18,n)
    tl.store(I+19,tl.load(Seq))
    tl.store(I+20,tl.load(Pre))
    tl.store(X,tl.load(Temp))

class Captures:
    def __init__(self,lm,q,group):
        self.lm,self.q,self.group=lm,q,group
        self.round_key=None
        self.carry=None
        self.rank=group.rank_in_group
        dev=q.device
        self.h=torch.zeros((8,5120),device=dev,dtype=torch.bfloat16)
        self.info=torch.full((21,),-1,dtype=torch.int64,device=dev)
        self.info[8:16].copy_(torch.arange(8,device=dev))
        self.info[16:].copy_(torch.tensor([123,0,8,8,1],device=dev))
        self.temp=torch.full((1,),.65,dtype=torch.float32,device=dev)
        self.handles={}
        self.warned=False

    def execute(self,m):
        i=self.info
        early=getattr(self,'prepared212',None)
        if early is not None:
            if not self.aligned or self.carry is not None:raise RuntimeError('unexpected context mixer')
            early.exchange.start(m)
        if getattr(self,'aligned',False):
            from .p102_aligned import linear
            x=linear(self.lm.lm_head,self.h[:m])
        else:
            x=self.lm.compute_logits_local(self.h[:m])
            assert x.shape==(m,16160) and x.dtype in (torch.bfloat16,torch.float32)
        if early is not None and early.exchange.style==2:early.exchange.prepare()
        channel=early.exchange if early is not None else self.group
        value=prob.run(x.contiguous().view(1,m,-1),self.q,i[:m],i[8:8+m],self.temp,
                        i[16:17],i[17:19],i[19:20],i[20:21],channel,self.rank,round_key=self.round_key,carry=self.carry)
        if early is not None:early.done(m)
        return value

    def capture(self):
        # Always ordered on one stream, with copied results on replay.
        # The graph pool is private to these seven mutually exclusive calls.
        dev=self.h.device
        s=torch.cuda.Stream(device=dev)
        main=torch.cuda.current_stream(dev)
        s.wait_stream(main)
        pool=torch.cuda.graph_pool_handle()
        with torch.cuda.stream(s):
            minimum=4 if getattr(self,'prepared212',None)is not None else 2
            for m in range(8,minimum-1,-1):
                self.info[18].fill_(m)
                self.execute(m)
                g=torch.cuda.CUDAGraph()
                g.capture_begin(pool=pool,capture_error_mode='thread_local')
                try:
                    result=self.execute(m)
                finally:
                    g.capture_end()
                self.handles[m]=(g,result)
                g.replay()
        main.wait_stream(s)
        self.stream=s
        self.pool=pool

    def apply(self,h,ib,sampler):
        m=h.shape[0]
        st=sampler.sampling_states
        self.h[:m].copy_(h)
        _stage[(1,)](ib.input_ids,ib.positions,ib.logits_indices,ib.cu_num_logits,
                      ib.seq_lens,sampler.req_states.prefill_len.gpu,st.seeds.gpu,
                      st.temperature.gpu,self.info,self.temp,m,num_warps=1)
        g,tensors=self.handles[m]
        g.replay()
        # vLLM schedules asynchronous D2H copies of the output. Never expose
        # graph-managed storage to the previous step's async consumer.
        a,b,c=(t.clone() for t in tensors)
        return SamplerOutput(sampled_token_ids=a,logprobs_tensors=None,num_nans=None,
                             num_sampled=b,num_rejected=c)

def setup(r):
    if not (r.speculator is not None and r.rejection_sampler is not None
            and r.sampler is not None and r.batch_sharder is None and r.vocab_size==129280
            and r.rejection_sampler.use_block_verification
            and r.rejection_sampler.num_speculative_steps==7
            and r.rejection_sampler.synthetic_conditional_rates is None
            and not r.sampler.use_fp64_gumbel and r.max_num_reqs==1
            and r.dtype==torch.bfloat16):
        log.info('p102: retaining default sampler for this runner')
        return
    lm=getattr(r.model,'language_model',r.model)
    q=r.speculator.draft_logits
    group=get_tp_group()
    if not (group.world_size==8 and hasattr(lm,'compute_logits_local')
            and getattr(lm,'lm_head',None) is not None and lm.lm_head.tp_size==8
            and (lm.lm_head.weight.shape==(16160,5120)
                 or (hasattr(lm.lm_head,'_p102_vocab15_valid') and lm.lm_head.weight.shape==(16160,8320)))
            and lm.logits_processor.scale==1 and lm.logits_processor.soft_cap is None
            and q is not None and q.shape==(1,7,129280) and q.is_contiguous()):
        log.info('p102: retaining default sampler for these head dimensions')
        return
    a=Captures(lm,q,group)
    full=getattr(r.speculator,'_p102_full',None)
    if full is not None:a.round_key=full.round_key;a.carry=full.carry
    a.capture()
    r._p102_prob=a
    if any(lane.aligned for lane,mg in getattr(r.speculator,'_r11_choices',{}).values()):
        assert r.speculator.model.lm_head.weight.data_ptr()==lm.lm_head.weight.data_ptr()
        b=Captures(lm,q,group)
        b.aligned=True
        b.round_key=full.round_key
        b.capture()
        r._r11_prob=b
        # An independent graph pool may be tested without changing the
        # reference lane or the timing of cache publication.
        from . import p102_phase212 as prepare
        net=r.speculator.model.model
        if prepare.checked_shapes(net) and len(getattr(r.speculator,'_layer_group_idx',None)or[])==3:
            joint=Captures(lm,q,group)
            joint.aligned=True
            joint.round_key=full.round_key
            joint.prepared212=prepare.Preparation(net,group,joint.h.device,1)
            joint.capture()
            joint.prepared212.qualify(joint)
            r._ctxcap212=joint
        else:
            log.warning('ctx212 not eligible for this draft layout')
    log.info('p102: TP8 full-vocabulary block verification captured, widths 2..8')

def eligible(r,ib,h,grammar):
    cap=getattr(r,'_p102_prob',None)
    if (cap is None or lab.decode_path not in ('vocab','fast','audit','trace')
        or grammar is not None or ib.num_reqs!=1 or ib.num_draft_tokens<1
        or not 2<=h.shape[0]<=8 or h.shape[1:]!=(5120,) or h.dtype!=torch.bfloat16
        or h.shape[0]!=ib.logits_indices.numel() or not ib.logits_indices.is_contiguous()
        or ib.idx_mapping_np[0]!=0 or not ib.positions.is_contiguous()
        or not ib.input_ids.is_contiguous() or lab.current is not None
        or r.speculator.draft_logits is not cap.q): return False
    s=r.sampler
    p=s.sampling_states
    return (s.trace_replay_state is None and not s.compute_nans and not s.use_fp64_gumbel
        and not s.return_sampling_mask and not s.logit_bias_state.use_logit_bias[0]
        and not s.penalties_state.use_penalty[0] and not s.bad_words_state.num_bad_words.np[0]
        and not (s.thinking_budget_state.enabled and s.thinking_budget_state.use_thinking_budget[0])
        and p.temperature.np[0]>0. and p.min_p.np[0]==0. and p.top_k.np[0]==129280
        and p.top_p.np[0]==1. and s.get_logprobs_dims(ib.idx_mapping_np) is None)

def sample(r,ib,h):
    lane=getattr(r.speculator,'_r11_active',None)
    cap=r._r11_prob if lane is not None and lane.aligned else r._p102_prob
    if lab.decode_path=='audit' and lane is not None and lane.aligned and lab.audit_counts.get('lm11',0)<30:
        from .p102_aligned import linear
        orig=cap.group.all_gather(cap.lm.compute_logits_local(h),dim=1)
        aligned=linear(cap.lm.lm_head,h)
        audit('lm11',(orig[:,lane.s:lane.e]==aligned[:,:lane.valid]).all(),h.shape[0])
    pair=getattr(r,'_ctxcap212',None)
    seed=getattr(ib,'_ctxseed212',None)
    if (pair is not None and seed is not None and cap is getattr(r,'_r11_prob',None)
        and pair.prepared212.can_use(ib,len(h),seed[0],seed[1])):
        pair.prepared212.stage(ib,len(h),seed[0])
        cap=pair
    out=cap.apply(h,ib,r.sampler)
    if not cap.warned:
        log.info('p102: first TP8 stochastic verification graph replayed')
        cap.warned=True
    if lab.decode_path=='audit':
        cache=r.speculator.complete_draft_logits() if hasattr(r.speculator,'complete_draft_logits') else cap.q
        ref=r.rejection_sampler(r.model.compute_logits(h),ib,cache)
        valid=torch.arange(8,device=h.device)<ref.num_sampled
        match=((ref.sampled_token_ids==out.sampled_token_ids)|~valid).all()
        match &= (ref.num_sampled==out.num_sampled).all() & (ref.num_rejected==out.num_rejected).all()
        audit('verify',match,h.shape[0])
        return ref
    return out

def audit(key,match,m):
    with gpu_sync_allowed():
        if not match.item():
            log.error('p102 audit discrepancy %s rows %d',key,m)
    x=lab.audit_counts
    x[key]=x.get(key,0)+1

def setup_projection(model):
    proj=model.model.main_proj
    if (getattr(proj,'_p102_split',-1)!=0 or proj.weight.shape!=(15360,5120)
        or proj.weight_scale.shape!=(5120,480) or proj.weight.dtype!=torch.float8_e4m3fn
        or proj.weight_scale.dtype!=torch.uint8 or get_tp_group().world_size!=8):
        log.info('p102: retaining conventional DSpark projection')
        return
    from vllm.model_executor.kernels.linear.mxfp8.mxruntime import store_layout
    r=get_tp_group().rank_in_group
    sl=slice(r*640,(r+1)*640)
    w=proj.weight.data[:,sl].t().contiguous()
    s=proj.weight_scale.data[sl].contiguous()
    proj._short_weight,proj._short_scale=store_layout(w,s)
    f=ct.CDLL(str(Path(__file__).with_name('libproj.so'))).project15360
    f.argtypes=[ct.c_void_p]*5+[ct.c_int]*3+[ct.c_void_p]
    f.restype=ct.c_int
    proj._short_fn=f
    log.info('p102: TP8 draft context projection prepared')

def combine(net,x):
    p=net.main_proj
    if (not hasattr(p,'_short_fn') or x.ndim!=2 or not 1<=x.size(0)<=8
        or x.size(1)!=15360 or x.dtype!=torch.bfloat16 or not x.is_contiguous()
        or lab.decode_path not in ('proj','fast','audit','trace') or lab.current is not None):
        return p(x)
    m=x.size(0)
    y=x.new_empty((m,640))
    rc=p._short_fn(x.data_ptr(),0,p._short_weight.data_ptr(),p._short_scale.data_ptr(),
                   y.data_ptr(),m,640,165,torch.cuda.current_stream(x.device).cuda_stream)
    if rc:raise RuntimeError(f'draft TP projection status {rc}')
    out=get_tp_group().all_gather(y,dim=1)
    if lab.decode_path=='audit':
        ref=p(x)
        audit('proj',(out==ref).all(),m)
        return ref
    return out

def context(attn,x):
    p=attn.fused_wqa_wkv
    if (not 1<=x.size(0)<=8 or x.ndim!=2 or x.size(1)!=5120
        or not x.is_contiguous() or x.dtype!=torch.bfloat16 or attn.q_lora_rank!=1280
        or lab.decode_path not in ('proj','fast','audit','trace') or lab.current is not None
        or getattr(p,'_p102_split',0)!=16 or p.weight.shape!=(5120,1792)):
        return p(x)[0][...,attn.q_lora_rank:]
    # Each group of sixteen consecutive output rows is independently packed.
    from vllm.model_executor.kernels.linear.mxfp8.mxruntime import kernel
    y=x.new_empty((x.shape[0],512))
    rc=kernel()(x.data_ptr(),0,p.weight.data_ptr()+1280*5120,
                p.weight_scale.data_ptr()+1280*160,y.data_ptr(),x.size(0),512,5120,16,1,
                torch.cuda.current_stream(x.device).cuda_stream)
    if rc:raise RuntimeError(f'draft context KV status {rc}')
    if lab.decode_path=='audit':
        ref=p(x)[0][...,1280:]
        audit('kv',(y==ref).all(),x.size(0))
        return ref
    return y
