"""A pre-proposal cost predictor for one sequence. Current predictions never
consume a sampled draft id or any target verification information. Rank zero
broadcasts its float vector inside the query graph. A CUDA external event
marks it ready before the draft LM head and seven sequential transitions.
"""
import json,time,os,ctypes as ct
import numpy as np
import torch
from pathlib import Path
from vllm.triton_utils import triton,tl
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.logger import init_logger
log=init_logger(__name__)

@triton.jit
def _confidence(H,E,W,V):
    i=tl.program_id(0)
    j=tl.arange(0,8192)
    x=tl.load(H+i*5120+j,mask=(j<5120)&(i<7),other=0.).to(tl.float32)
    a=tl.load(E+j,mask=(i==0)&(j<256),other=0.).to(tl.float32)
    w=tl.load(W+j,mask=j<5120,other=0.).to(tl.float32)
    b=tl.load(W+5120+j,mask=j<256,other=0.).to(tl.float32)
    # The anchor is known. Markov embeddings for future proposals are not.
    t=tl.sum(x*w+a*b,axis=0)
    tl.store(V+i,tl.sigmoid(t))

class Guide:
    def __init__(self,device,group,weights,source=None):
        f=Path(source)if source else Path(__file__).with_name('guide.json')
        params=json.loads(f.read_text())
        self.prices=np.asarray(params['price'],dtype=np.float64)
        self.coeff=np.asarray(params['coeff']['curr'],dtype=np.float64)
        self.history=np.asarray(params['coeff']['older'],dtype=np.float64)
        assert self.prices.shape==(5,)and self.coeff.shape==self.history.shape==(29,7)
        assert np.isfinite(self.coeff).all()and np.isfinite(self.history).all()
        speed=Path(__file__).with_name("guide8.json")
        fixed=json.loads(speed.read_text())
        self.marginal=np.asarray(fixed['coeff'],dtype='float64')
        self.tariff=np.asarray(fixed['cost'],dtype='float64')
        assert self.marginal.shape==(29,7) and np.isfinite(self.marginal).all()
        assert self.tariff.shape==(5,) and np.isfinite(self.tariff).all() and np.all(self.tariff>0.)
        self.group=group
        self.weight=weights.reshape(-1)
        assert self.weight.shape==(5376,)and self.weight.is_contiguous()
        self.work=torch.empty((1,8),device=device,dtype=torch.float32)
        self.host=torch.zeros((8,),device='cpu',dtype=torch.float32,pin_memory=True)
        self.hostarray=self.host.numpy()
        fast=ct.CDLL(str(Path(__file__).with_name('libchoose12.so'))).choose12
        fast.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_double,ct.c_int]
        fast.restype=ct.c_int
        self.direct12=fast
        self.fresh12=np.array([9.642,10.327,10.817,11.894,12.160],dtype=np.float64)
        assert self.marginal.flags.c_contiguous and self.hostarray.flags.c_contiguous
        self.arg12=(self.hostarray.ctypes.data,self.marginal.ctypes.data)
        self.addr12=(self.tariff.ctypes.data,self.fresh12.ctypes.data)
        from vllm.p102_policy418 import COST
        self.cost418=tuple((rate,np.ascontiguousarray(values,dtype=np.float64)) for rate,values in COST)
        assert all(x.shape==(5,)and (np.diff(x)>0).all()for _,x in self.cost418[1:])
        from vllm_sm80.distributed import p102_decision24 as _p24
        self.policy24=_p24.attach(self.work.device)
        self.event=torch.cuda.Event(external=True,blocking=True)
        self.hot=torch.cuda.Event(external=True,blocking=False)
        self.reset()
    def reset(self):
        self.checked15=None
        self.available=False
        self.marked=False
        self.count=0
        self.host_us=0.
        self.last=None
    def record(self,h,emb,bound15=None):
        assert h.shape==(7,5120) and h.is_contiguous() and emb.is_contiguous() and emb.numel()==256
        _confidence[(8,)](h,emb,self.weight,self.work,num_warps=4)
        shared=self.group.all_gather(self.work,dim=0)
        if bound15 is not None:bound15.compute(shared[0])
        if self.policy24 is not None:self.policy24.stage(shared[0],bound15)
        self.host.copy_(shared[0],non_blocking=True)
        self.event.record()
        self.hot.record()
    def predict(self,c,coeff):
        x=np.asarray(c,dtype='float64')
        raw=np.clip(x,.002,.998)
        values=np.concatenate(([1.],x,np.log(raw/(1.-raw)),x*x,np.cumprod(x)))
        return np.clip(values@coeff,0.,1.)
    def choose(self,style,cap,normal,old):
        regular=self._existing23(style,cap,normal,old)
        from vllm_sm80.distributed import p102_small23
        return p102_small23.choose(self,style,cap,regular)
    def _existing23(self,style,cap,normal,old):
        if cap<3 or cap>7:return normal
        if style=='prior':
            estimate=self.predict(old,self.history)
        elif style in ('fresh','freshwide','freshdirect','freshlite','current','marginal','tight')and self.available:
            start=time.perf_counter()
            from vllm import p102_observe as obs
            event=self.hot if obs.fast_host in (1,2) else self.event
            with gpu_sync_allowed():event.synchronize()
            self.checked15=int(self.hostarray[7])
            result12=0
            if obs.price12 and style=='marginal':
                version=int(obs.price12>=2)
                rate12=.35 if obs.price12==3 else .31
                price418=getattr(obs,"price418",0)
                addr=self.addr12[version]
                if price418:
                    rate12,table418=self.cost418[price418]
                    addr=table418.ctypes.data
                result12=self.direct12(*self.arg12,addr,rate12,cap)
                if result12 and obs.decode_path!='audit':
                    self.host_us+=(time.perf_counter()-start)*1.e6
                    self.count+=1
                    return result12
            now=self.hostarray[:7].astype('float64')
            self.host_us+=(time.perf_counter()-start)*1.e6
            self.count+=1
            if not np.isfinite(now).all():return normal
            if style in ('current','marginal','tight'):
                estimate=self.predict(now,self.marginal)
            else:
                estimate=np.cumprod(now) if style=='freshdirect' else self.predict(now,self.coeff)
        else:return normal
        prices=self.prices
        if style=='freshwide':prices=prices+1.8
        if style=='freshlite':prices=prices-.9
        gains=1.+np.cumsum(estimate)[2:cap]
        if style in ('marginal','tight'):
            if style=='marginal'and obs.price12:
                cost12=table418 if price418 else (self.fresh12 if version else self.tariff)
                benefit=gains-rate12*cost12[:cap-2]
                if obs.decode_path=='audit':
                    if result12 and result12!=3+int(np.argmax(benefit)):
                        log.error('p102 audit discrepancy guide12')
                    obs.audit_counts['guide12']=obs.audit_counts.get('guide12',0)+1
            else:benefit=gains-(.31 if style=='marginal' else .36)*self.tariff[:cap-2]
        elif style=='current':
            benefit=gains/self.tariff[:cap-2]
        else:
            benefit=gains/prices[:cap-2]
        best=3+int(np.argmax(benefit))
        if not self.marked:
            self.marked=True
            log.info("p102: pre-draw budget active %s",style)
        return best


@triton.jit
def _set_one(Cu,Query,Caps,Inputs,M):
    tl.store(Cu,0)
    tl.store(Cu+1,M)
    tl.store(Query,0)
    tl.store(Query+1,M)
    tl.store(Caps,M-1)
    tl.store(Inputs,1)

def single_request(obj,request_ids,cap,budget):
    if (obj.req_states.max_num_reqs!=1 or len(request_ids)!=1 or obj.num_bonus_tokens!=1
        or obj.query_start_loc.numel()!=2 or obj._cu_num_logits.numel()!=2):return None
    req=request_ids[0]
    total=cap[0][req]
    non=cap[1][req]
    if non!=1 or not 0<=budget<=total<=7:return None
    _set_one[(1,)](obj._cu_num_logits,obj.query_start_loc,obj._batch_draft_capacity,
                   obj._num_non_draft_tokens,budget+1,num_warps=1)
    return obj._cu_num_logits[:2],obj.query_start_loc,budget

def plan(obj,num_tokens_per_req,drafts):
    probe=getattr(obj,'_p102_guide',None)
    if not probe or len(num_tokens_per_req)!=1 or obj.req_states.max_num_reqs!=1:return None
    style=getattr(obj,'_p102_test_budget',None)
    if style not in ('fresh','freshdirect','freshlite','freshwide','current','marginal','tight')or not probe.available:return None
    req=next(iter(num_tokens_per_req))
    n=len(drafts.get(req,()))
    if n<3 or n>7 or num_tokens_per_req[req]!=n+1 or obj.num_bonus_tokens!=1 or obj._max_total_logits<n+1:return None
    selected=probe.choose(style,n,n,None)
    obj._batch_budget=({req:n},{req:1},selected)
    return selected+1

