"""Conditional DSpark tail for the singleton worker.

The ordinary CUDA graph still computes seven parallel hidden states and their
LM projections. Three draws are unconditional. Only the original guide can
schedule additional draws, at the normal host budget boundary. No additional
device-to-host read is introduced. All slots at or past the cap are invalid.
"""
import os,torch
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm import p102_observe as obs
from . import p102_aligned as ali,p102_full as base
from .p102_key import keys
log=init_logger(__name__)
class Lane:
    def __init__(self,sp,aligned,split):
        ref=sp._p102_full
        self.ref=ref
        self.group=ref.group
        self.rank=ref.rank
        self.split=split
        self.proposal21=None
        self.condition23=None
        if aligned and not split and os.getenv('P102_AFFINE23_SPEC'):
            from . import p102_conditional23
            self.condition23=p102_conditional23.attach(sp)
        self.bound15=None
        if aligned and not split and os.getenv('P102_LIMIT15')=='1':
            from .p102_capacity import Ceiling
            from .p102_ballot import transport
            if transport is not None:self.bound15=Ceiling(sp.device,ref.guide)
        self.aligned=aligned
        self.s,self.e=ali.bounds(self.rank)if aligned else (ref.s,ref.e)
        self.width=16384 if aligned else 16160
        self.valid=self.e-self.s
        self.q=ref.q.new_full((7,self.width),-torch.inf)
        self.pos=torch.empty_like(sp.sample_pos[:7])
        self.raw=torch.empty_like(self.q)
        self.h=ref.q.new_empty((7,5120))
        self.anchor=torch.empty_like(sp.input_buffers.input_ids[:1])
        self.tails={}
        self.pending=None
        self.first=3 if split else 7
        self.count=[0]*8
        self.stored_embeddings=ref.q.new_zeros((7,256))
        self.w=sp.model.model.markov_head.markov_w2.weight[self.s:self.e]
        assert self.w.shape==(self.valid,256)and self.w.dtype==torch.bfloat16
        if aligned:
            h=sp.model.lm_head
            cols=8320 if hasattr(h,'_p102_vocab15_valid')else 5120
            assert h._align11.shape==(16384,cols)
            if not split and self.condition23 is None and hasattr(h,'_p102_planes518_layout'):
                from .p102_planes518 import Proposal
                self.proposal21=Proposal(h._align11,self.valid,h._p102_planes518_layout)
    def draws(self,sp,scores,pos,lo,hi,first=None,restore=False,guide_first=None):
        prev=self.anchor if lo==0 else sp.draft_tokens[0,lo-1:lo]
        ix=sp.sample_idx_mapping[:7]
        sampler=ali.draw if self.aligned else base.draw
        emb=[]
        for i in range(lo,hi):
            if self.condition23 is not None and 0<i<=4:
                x,confidence23=self.condition23.embedding(sp.model.model.markov_head.markov_w1.weight,
                                                   self.anchor,sp.draft_tokens[0],i)
            else:
                x=first if i==0 else sp.model.markov_embed(prev)
                confidence23=guide_first if i==0 and guide_first is not None else x
            if self.bound15 is not None and i>=3 and not restore:
                from .p102_ballot import transport
                self.bound15.markov(self.w,x,scores[i,:self.valid],self.q[i],i)
                prev=self.bound15.draw(self.q[i],ix[i:i+1],sp.temperature,sp.seeds,pos[i:i+1],
                    sp.draft_tokens[0,i:i+1],transport,self.rank,i)
            else:
                base.score(self.w,x,scores[i,:self.valid],self.q[i,:self.valid])
                prev=sampler(self.q[i],ix[i:i+1],sp.temperature,sp.seeds,pos[i:i+1],
                             sp.draft_tokens[0,i:i+1],self.group,self.rank)
            emb.append(confidence23)
        return emb
    def publish(self,sp,lo,hi):
        if lo>=hi:return
        cache=sp.draft_logits[0]
        cache[lo:hi,self.s:self.e].copy_(self.q[lo:hi,:self.valid])
        if not self.aligned:
            edge=self.group.all_gather(self.q[lo:hi,:1568].contiguous(),dim=0).view(8,hi-lo,1568)
            if self.rank<7:cache[lo:hi,self.e:self.e+1568].copy_(edge[self.rank+1])
    def prefix(self,sp,head_hidden):
        hidden=head_hidden[sp.sample_indices[:7]]
        model=sp.model
        anchor=sp.input_buffers.input_ids[sp._anchor_idx[:1]]
        self.anchor.copy_(anchor)
        self.h.copy_(hidden)
        first=model.markov_embed(anchor)
        self.ref.guide.record(hidden,first,self.bound15)
        norm=model.model.norm(hidden)
        guide_first=first
        if self.condition23 is not None:
            norm,first=self.condition23.head(norm,first)
        if self.proposal21 is not None:
            scores=self.proposal21.project(norm)
        else:
            scores=ali.linear(model.lm_head,norm)if self.aligned else model.logits_processor(model.lm_head,norm,skip_gather=True)
        assert scores.shape==(7,self.width) and scores.dtype==torch.bfloat16
        pos=keys(sp.sample_pos[:7],self.ref.round_key,True)
        if self.split:
            self.raw[3:].copy_(scores[3:])
            self.pos.copy_(pos)
            self.q[3:,:self.valid].fill_(-torch.inf)
            sp.draft_tokens[0,3:].fill_(-1)
        if self.bound15 is not None:
            # Suffix keys stay identical to the full reference even if the
            # scheduler later requests more proposals than the accelerator.
            self.raw[3:].copy_(scores[3:])
            self.pos.copy_(pos)
        embeds=self.draws(sp,scores,pos,0,self.first,first,guide_first=guide_first)
        if self.aligned or not self.split:self.publish(sp,0,self.first)
        if sp.enable_adaptive_verification:
            # The pre-draw guide overrides legacy confidence ranking for cap >=3.
            # Keep the exact unconditional prefix for the small-cap fallback.
            if self.split:embeds.append(self.stored_embeddings[3:])
            conf=model.compute_confidence(hidden,torch.cat(embeds,dim=0))
            sp.draft_token_confidence_probs[0].copy_(conf.view(7))
    def tail(self,sp,k):
        assert 3<=k<=7
        if k>3:self.draws(sp,self.raw,self.pos,3,k)
        self.publish(sp,3 if self.aligned else 0,k)
    def capture(self,sp):
        if not self.split:return
        dev=sp.device
        stream=torch.cuda.Stream(device=dev)
        main=torch.cuda.current_stream(dev)
        stream.wait_stream(main)
        pool=torch.cuda.graph_pool_handle()
        with torch.cuda.stream(stream):
            for k in range(7,2,-1):
                if self.aligned and k==3:continue
                self.tail(sp,k)
                g=torch.cuda.CUDAGraph()
                g.capture_begin(pool=pool,capture_error_mode='thread_local')
                try:self.tail(sp,k)
                finally:g.capture_end()
                g.replay()
                self.tails[k]=g
        main.wait_stream(stream)
        self.stream=stream
        self.pool=pool
    def all_logits(self,sp):
        z=self.group.all_gather(self.q,dim=1)
        return z[:,:129280].contiguous().to(sp.draft_logits.dtype).view(1,7,129280)
    def finish(self,sp,state,req,k):
        if not self.split or self.pending is None:return
        if self.pending!=req:raise RuntimeError('R11 pending request mismatch')
        self.pending=None
        k=max(3,int(k))
        if k>7:raise RuntimeError('R11 unexpected budget')
        if obs.decode_path=='trace':obs.timing.mark('r11_tail')
        if k in self.tails:self.tails[k].replay()
        if k>3:state.draft_tokens[0,3:k].copy_(sp.draft_tokens[0,3:k])
        if obs.decode_path=='trace':obs.timing.mark('r11_tail_done')
        self.count[k]+=1
        if obs.decode_path=='audit':self.audit(sp,k)
    def audit(self,sp,k):
        if obs.audit_counts.get('proposal11',0)>=40:return
        h=self.h
        m=sp.model
        target=m.logits_processor(m.lm_head,m.model.norm(h),skip_gather=True)
        if self.aligned:
            aligned=ali.linear(m.lm_head,m.model.norm(h))
            t=self.group.all_gather(target,dim=1)
            same=(t[:,self.s:self.e]==aligned[:,:self.valid]).all()
        else:same=torch.ones((),device=h.device,dtype=torch.bool)
        if self.proposal21 is not None and self.proposal21.active:
            # Preserve the untouched full-vocabulary P comparison above.
            # Compare the proposal sampler to dense Q over the original shards.
            ref=self.proposal21.reference(m.model.norm(h))
            qfull=self.group.all_gather(ref,dim=1)
            target=qfull[:,self.ref.s:self.ref.e].contiguous()
        if self.condition23 is not None and self.condition23.active:
            if self.proposal21 is not None and self.proposal21.active:
                raise RuntimeError('incompatible draft heads')
            ref23=self.condition23.reference_head(m.model.norm(h))
            target=m.logits_processor(m.lm_head,ref23,skip_gather=True)
        w=m.model.markov_head.markov_w2.weight[self.ref.s:self.ref.e]
        pos=keys(sp.sample_pos[:7],self.ref.round_key,True)
        sample=sp.draft_tokens.new_empty((7,))
        q=self.ref.q.new_full((7,16160),-torch.inf)
        prev=self.anchor
        for i in range(k):
            emb=m.markov_embed(prev)
            if self.condition23 is not None and self.condition23.active:
                emb=self.condition23.reference_embedding(m,self.anchor,sample,i)
            base.score(w,emb,target[i],q[i])
            prev=base.draw(q[i],sp.sample_idx_mapping[i:i+1],sp.temperature,sp.seeds,
                           pos[i:i+1],sample[i:i+1],self.group,self.rank)
        qref=self.group.all_gather(q,dim=1)[:k]
        observed=self.all_logits(sp)[0,:k]
        same&=(qref==observed).all()&(sample[:k]==sp.draft_tokens[0,:k]).all()
        if k<7:
            inactive=0 if self.bound15 is not None else -1
            same&=(sp.draft_tokens[0,k:]==inactive).all()
            if self.bound15 is not None:same&=torch.isneginf(self.q[k:]).all()
        same&=(sp.draft_logits[0,:k,self.s:self.e]==observed[:,self.s:self.e]).all()
        from .p102_runtime import audit
        audit('proposal11',same,k+1)
def select(sp,params,opts,dense):
    sp._r11_active=None
    for v,mgr in sp._r11_choices.values():
        v.tool429=0
        v.pending=None
        v.count=[0]*8
    variant=opts.get('p102_r11',0)
    structural=getattr(params,'structured_outputs',None)is not None
    if structural:
        from vllm.p102_admit50 import enabled136
        if not enabled136(params,opts)&2 or variant!=2:return
    if not dense or variant not in sp._r11_choices:return
    if (not obs.independent or opts.get('p102_carry') or opts.get('p102_head_key')
        or not sp.enable_adaptive_verification
        or opts.get('p102_draft_budget') not in ('marginal','current','tight','k3','k4','k5','k6','k7')
        or obs.current is not None or obs.decode_path not in ('trace','fast','audit')
        or getattr(params,'logprobs',None)is not None or getattr(params,'prompt_logprobs',None)is not None):
        return
    lane,mg=sp._r11_choices[variant]
    if structural and (lane.split or not lane.aligned or lane.first!=7):return
    if lane.condition23 is not None and lane.condition23.active:
        if lane.proposal21 is not None and os.path.isfile(os.getenv('P102_PROPOSAL21','')):
            raise RuntimeError('multiple experimental projection paths')
        if not hasattr(lane,'announced23'):
            log.info('p102 matched optional conditional proposal lane')
            lane.announced23=True
    if lane.bound15 is not None:
        from vllm.p102_prefix429 import eligible as prefix429
        tool429=prefix429(sp,opts,structural)
        allow=(((not structural and opts.get('p102_limit15')==1) or tool429>0) and opts.get('p102_draft_budget')=='marginal' 
               and obs.price12==3 and obs.fast_host==1 and params.temperature>0 and params.top_p==1.
               and params.top_k in (-1,0,129280)and getattr(params,'min_p',0.)==0.
               and not getattr(params,'bad_words',None)and not getattr(params,'logit_bias',None)
               and getattr(params,'frequency_penalty',0.)==0. and getattr(params,'presence_penalty',0.)==0.
               and getattr(params,'repetition_penalty',1.)==1.)
        lane.tool429=tool429 if allow else 0
        if structural:
            allow=bool(allow and tool429==3)
            if tool429 and getattr(lane,'notice429',0)!=lane.tool429:
                log.info('p102 prefix429 selected=%d enabled=%d',lane.tool429,int(allow))
                lane.notice429=lane.tool429
        lane.bound15.in_use=allow
        lane.bound15.armed.fill_(int(allow))
        if allow and not hasattr(lane.bound15,'announced'):
            lane.bound15.announced=True
            log.info('p102 cap15 enabled for aligned marginal guide')
    if lane.proposal21 is not None:
        use21=(type(opts.get('_owner_planes518'))is int and opts['_owner_planes518']==1
               and not opts.get('p102_qhead21')and variant==2 and lane.aligned and not lane.split
               and lane.condition23 is None and not opts.get('_owner_tool_prefix429')
               and opts.get('p102_r12')==7 and opts.get('p102_draft_budget')=='marginal'
               and type(opts.get('p102_round_key'))is int and type(opts.get('p102_r11'))is int
               and params.temperature==1. and not opts.get('p102_carry')
               and opts.get('p102_proposal')=='full' and opts.get('p102_round_key')==1
               and params.temperature>0 and params.top_p==1.
               and params.top_k in (-1,0,129280) and getattr(params,'min_p',0.)==0.
               and not getattr(params,'bad_words',None)and not getattr(params,'logit_bias',None)
               and getattr(params,'frequency_penalty',0.)==0. and getattr(params,'presence_penalty',0.)==0.
               and getattr(params,'repetition_penalty',1.)==1.
               and not getattr(params,'allowed_token_ids',None)and not getattr(params,'thinking_token_budget',None))
        lane.proposal21.choose(use21)
        if lane.rank==0:
            log.info('p102 planes518 chosen=%d tool=%d',int(lane.proposal21.active),int(structural))
    if structural:
        if lane.bound15 is not None and lane.bound15.in_use and lane.tool429!=3:raise RuntimeError("incomplete tool drafts")
        if not hasattr(lane,"noted136"):
            lane.noted136=True
            log.info('p102 tool136 full-vocab aligned seven slots')
    sp._r11_active=lane
    sp.query_cudagraph_manager=mg
    if variant not in sp._r11_seen:
        sp._r11_seen.add(variant)
        log.info('p102 R11 selected mode=%d split=%d aligned=%d',variant,lane.split,lane.aligned)
def publish(sp,ib):
    lane=getattr(sp,'_r11_active',None)
    if lane is not None:
        if lane.split:
            if ib.has_structured_output_reqs or ib.num_reqs!=1:raise RuntimeError('R11 ineligible pending prefix')
            lane.pending=ib.req_ids[0]
        else:
            if lane.bound15 is not None:lane.ref.guide.checked15=None
            if obs.decode_path=='audit':
                keep=7
                if lane.bound15 is not None and lane.bound15.in_use:
                    with gpu_sync_allowed():keep=int(lane.bound15.limit.item())
                    assert 3<=keep<=7
                    obs.audit_counts['cap15']=obs.audit_counts.get('cap15',0)+1
                    obs.audit_counts['skip15']=obs.audit_counts.get('skip15',0)+7-keep
                lane.audit(sp,keep)
def complete(r,reqs,counts):
    sp=r.speculator
    lane=getattr(sp,'_r11_active',None)
    if lane is not None and lane.bound15 is not None and lane.bound15.in_use:
        # In every ordinary step the CPU guide has already synchronized at
        # its original budget boundary. Handle other routes conservatively.
        bound=lane.ref.guide.checked15
        if bound is None:
            with gpu_sync_allowed():bound=int(lane.bound15.limit.item())
        assert 3<=bound<=7
        plan=r.adaptive_verification._batch_budget
        want=7
        if len(reqs)==1 and plan is not None:
            cap,non,k=plan
            if non[reqs[0]]==1 and 0<=k<=cap[reqs[0]]<=7:want=int(k)
        if want>bound:
            # Recreate the unexecuted draws in their original order without
            # touching the preceding tokens or the target distribution.
            lane.draws(sp,lane.raw,lane.pos,bound,want,restore=True)
            lane.publish(sp,bound,want)
            r.req_states.draft_tokens[0,bound:want].copy_(sp.draft_tokens[0,bound:want])
            log.warning('p102 cap15 restored exact prefix %d to %d',bound,want)
        if getattr(lane,'tool429',0)==3:
            from vllm.p102_prefix429 import refresh
            refresh(r,reqs,lane,bound,want)
        return
    if lane is None or not lane.split or lane.pending is None:return
    b=r.adaptive_verification._batch_budget
    if len(reqs)!=1 or b is None:raise RuntimeError('R11 incomplete plan')
    req=reqs[0]
    cap,non,k=b
    if cap[req]>7 or k<0 or k>cap[req]:raise RuntimeError('R11 invalid plan')
    # The scheduler can still reduce this cap close to the context limit.
    lane.finish(sp,r.req_states,req,k if non[req]==1 else 7)
