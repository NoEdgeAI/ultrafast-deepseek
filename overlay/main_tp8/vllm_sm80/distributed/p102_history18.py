"""Single-sequence cache hints from previous expert activations. The numerical
router, operator arguments, normalization, matrix loads and acceptance stay native.
Only permanent, shape-checked read-only tensor bases are allowed. State is reset
on admission and isn't part of the user's prefix cache."""
import os as _os23
_MIN23=2 if _os23.getenv('P102_NARROW23')=='trial' else 4
from pathlib import Path
import ctypes as c,json,os,re,torch
from vllm import p102_clock as timing
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
log=init_logger(__name__)
state=None
ptr=c.c_void_p
ix=c.c_int
class Book(c.Structure):
    _fields_=[('counts',ptr),('order',ptr),('prior',ptr),('enabled',ptr),('decay',ix),('amount',ix)]
class Pre(c.Structure):
    _fields_=[('up',ptr),('dn',ptr),('order',ptr),('enabled',ptr),('want',ix),('down',ix)]
def matrix(owner,name,shape,device):
    target=getattr(getattr(owner,'routed_experts',owner),name,None)
    if target is None:
        candidates=[t for key,t in owner.named_parameters() if key.split('.')[-1]==name and tuple(t.shape)==shape]
        if len(candidates)!=1:raise ValueError(name)
        target=candidates[0]
    assert target.device==device and target.dtype==torch.int32 and tuple(target.shape)==shape
    assert target.is_contiguous() and target.data_ptr()%128==0 and not target.requires_grad
    return target
class Recorder:
    def __init__(self,model,device,base):
        from .p102_look16 import WarmList,Plan
        assert c.sizeof(Book)==c.sizeof(Pre)==40 and c.sizeof(WarmList)==136
        cfg=json.loads(Path(__file__).with_name('selection18.json').read_text())
        decay,amount=cfg['rule']
        assert decay in (0,2,3)and type(amount)==int and 0<=amount<=96
        self.plan={int(k):q for k,q in cfg['plans'].items()}
        assert set(self.plan)<=set(range(4,9)) and self.plan
        self.device=base.device
        self.mem=torch.zeros((40,384),device=self.device,dtype=torch.int32)
        self.enabled=torch.zeros(1,device=self.device,dtype=torch.int32)
        rankings=base.rules['extensions']['order']
        assert len(rankings)==40 and all(len(set(a))==8 and min(a)>=0 and max(a)<384 for a in rankings)
        prior=torch.zeros(40,384,dtype=torch.int32)
        order=torch.tensor(rankings,dtype=torch.int64)
        prior.scatter_(1,order[:,:6],8*torch.arange(6,0,-1,dtype=torch.int32).expand(40,6))
        self.frozen=order.int().to(self.device)
        self.prior=prior.to(self.device)
        self.live=self.frozen.clone()
        self.current=0
        self.refresh=[];self.ptr={};self.tables={};self.sources={};self.warmed=set();self.updated=set()
        layers={}
        for name,m in model.named_modules():
            r=re.search(r'(?:^|\.)layers\.(\d+)$',name)
            if r and hasattr(m,'attn')and hasattr(m,'ffn')and int(r[1])<40:
                key=int(r[1]);assert key not in layers
                layers[key]=m
        assert set(layers)==set(range(40))
        for l in range(40):
            owner=layers[l].ffn.experts
            a=matrix(owner,'w13_weight',(384,320,1280),self.device)
            b=matrix(owner,'w2_weight',(384,20,10240),self.device)
            aa,bb=a.data_ptr(),b.data_ptr()
            self.sources[l]=a,b
            self.ptr[aa,bb]=l
            self.refresh.append(Book(self.mem[l].data_ptr(),self.live[l].data_ptr(),self.prior[l].data_ptr(),self.enabled.data_ptr(),decay,amount))
            for m,(n,blocks,dn) in self.plan.items():
                assert all(type(v)==int for v in (n,blocks,dn))and 1<=n<=5 and 0<=dn<=n and 32<=blocks<=192
                assert (l,0,m)in base.pins
                old,kind,_=base.table[l,0,m]
                assert old.count-old.pad==5 and kind==7
                self.tables[l,m]=(Pre(aa,bb,self.live[l].data_ptr(),self.enabled.data_ptr(),n,dn),blocks)
        assert len(self.ptr)==40
        self.lib=c.CDLL(str(Path(__file__).with_name('librecent.so')))
        self.quant=self.lib.recent18
        self.quant.restype=ix
        self.quant.argtypes=[ptr]*6+[ix,ix,ptr,c.POINTER(Book)]
        self.prefetch=self.lib.anticipate18
        self.prefetch.restype=ix
        self.prefetch.argtypes=[ptr]*5+[ix,ix,ptr,Plan,ix,c.POINTER(WarmList),ix,ix,ptr,c.POINTER(Pre)]
        from . import p102_prior24
        self.prior24=p102_prior24.attach(self)
        from . import p102_ahead26
        self.extra26=p102_ahead26.attach(self)
        from .p102_forecast83 import Prefetch
        assert self.extra26 is not None
        self.forecast83=Prefetch(self,layers)
    def select(self,params):
        cfg=getattr(params,'extra_args',None)or{}
        value=cfg.get('p102_history18',0)
        self.current=int(type(value)==int and value==1 and (int(cfg.get('p102_look16',0))&5)==5)
        variant=cfg.get('p102_history19',0)
        if self.current and type(variant)==int and 1<=variant<=4:
            self.current=variant+1
        self.mem.zero_()
        self.live.copy_(self.frozen)
        self.enabled.fill_(self.current)
        if self.prior24 is not None:self.prior24.choose(self)
        if self.extra26 is not None:self.extra26.select(self)
    def pre(self,arguments,l,m):
        tbl,ctas=self.tables[l,m]
        a,b=self.sources[l]
        assert tbl.up==a.data_ptr()and tbl.dn==b.data_ptr()
        args=arguments[:12]+(ctas,arguments[13],c.byref(tbl))
        self.warmed.add((l,m))
        return self.prefetch(*args)
def prepare(model,device):
    global state
    if state is not None or os.getenv('P102_HISTORY18')!='1':return
    from . import p102_look16
    from vllm.distributed import get_tp_group
    import torch.distributed as dist
    tp=get_tp_group()
    if tp.world_size!=8:return
    complete=False;unit=None
    try:
        unit=Recorder(model,device,p102_look16.state)
        complete=True
    except (AssertionError,AttributeError,OSError,TypeError,KeyError,ValueError)as err:
        log.warning('p102 history18 unsupported %s',type(err).__name__)
    check=torch.tensor([int(complete)],device='cpu',dtype=torch.int32)
    dist.all_reduce(check,op=dist.ReduceOp.MIN,group=tp.cpu_group)
    if check.item():
        state=unit;log.info('p102 history18 ready layers=40 widths=%d',len(state.plan))
    else:log.warning('p102 history18 disabled across all workers')
def select(params):
    if state is not None:state.select(params)
def reduce_or_use(ordinary,arguments,key):
    l,section,width=key
    if state is None or section or (l,width)not in state.tables:return ordinary(*arguments)
    return state.pre(arguments,l,width)
def init_or_use(ordinary,args,w1,w2):
    if state is None or w1 is None or w2 is None or not timing.track or not torch.cuda.is_current_stream_capturing():
        return ordinary(*args)
    from vllm.forward_context import get_forward_context
    if not get_forward_context().additional_kwargs.get('p102_decoder_capture'):return ordinary(*args)
    l=state.ptr.get((w1.data_ptr(),w2.data_ptr()))
    if l is None:return ordinary(*args)
    m=args[6]
    assert _MIN23<=m<=8 and args[7]==256 and timing.layer16==l and timing.width==m and timing.section==1
    state.updated.add((l,m))
    if m in (4,5) and state.prior24 is not None:
        from .p102_forecast83 import active
        if (active() is not None and l+1 in state.forecast83.bank and
            state.prior24.params[l].first==1 and not state.prior24.params[l].last):
            # The enabled estimate is produced by the next attention
            # projection. When disabled, neither original kernel changes
            # state. Preserve all current-layer visits and the ordered top 5.
            if not hasattr(state,'skipped194'):state.skipped194=set()
            state.skipped194.add((l,m))
            if len(state.skipped194)in (37,74):
                log.info('p102 prior194 successor replaced frames=%d',len(state.skipped194))
            return state.quant(*args,c.byref(state.refresh[l]))
        return state.prior24.apply(state,l,args)
    return state.quant(*args,c.byref(state.refresh[l]))
def audit(batch):
    if state is None or batch.has_prefill or batch.num_tokens not in range(4,9):return
    from vllm import p102_observe as obs
    if obs.decode_path!='audit':return
    m=batch.num_tokens
    with gpu_sync_allowed():
        if state.enabled.item()!=state.current:raise RuntimeError('p102 audit discrepancy history18 switch')
        if not state.current:
            if state.mem.count_nonzero().item()!=0 or not state.live.equal(state.frozen):raise RuntimeError('p102 audit discrepancy history18 reset')
            return
        if not all((l,m)in state.updated for l in range(40)):
            raise RuntimeError('p102 audit discrepancy history18 updates')
        if state.prior24 is not None:state.prior24.audit(state,m)
        if state.extra26 is not None:state.extra26.audit(state,m)
        active=state.live if state.extra26 is not None else state.live[:,:5]
        changed=(state.mem.sum(1)>0).all()
        bounded=(active>=0).all()&(active<384).all()&(active.sort(1).values.diff(dim=1)>0).all()
        if not (changed&bounded).item():raise RuntimeError('p102 audit discrepancy history18 bounds')
    obs.audit_counts['update18']=obs.audit_counts.get('update18',0)+40
    if m in state.plan:
        if not all((l,m)in state.warmed for l in range(40)):raise RuntimeError('p102 audit discrepancy history18 readers')
        obs.audit_counts['history18']=obs.audit_counts.get('history18',0)+40

