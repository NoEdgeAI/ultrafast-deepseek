"""Read an immutable subset of the weights consumed after a TP8 sum.
No allocation of an alternate model, no changes to inputs, scales or logits.
The hints execute in surplus CTAs. The original stripes still do every sum.
"""
from pathlib import Path
import torch,os,re,ctypes as c,json
from vllm import p102_clock as timing
from vllm.logger import init_logger
from .p102_wave import Plan
import torch.distributed as dist
log=init_logger('vllm.p102_look16')
state=None
class Span(c.Structure):
    _fields_=[("address",c.c_void_p),("size",c.c_int),("pad",c.c_int)]
class WarmList(c.Structure):
    _fields_=[("span",Span*8),("count",c.c_int),("pad",c.c_int)]
def group16(v):
    x=WarmList()
    assert 0<len(v)<=8 and c.sizeof(x)==136
    for i,w in enumerate(v):
        n=w.numel()*w.element_size()
        assert w.data_ptr()%128==0 and n%128==0 and n>=128 and n<=24<<20
        x.span[i]=Span(w.data_ptr(),n,0)
    x.count=len(v)
    return x
def weights16(block,second):
    if second:
        return [block.attn.fused_wqa_wkv,block.attn.wq_b]
    f=block.ffn
    return [f.gate,f.shared_experts.gate_up_proj,f.shared_experts.down_proj]
def spans16(block,second,device):
    sizes=[(5120,1792),(1280,4096)]if second else [(384,5120),(5120,576),(288,5120)]
    weights=[];scale=[]
    for i,(item,size)in enumerate(zip(weights16(block,second),sizes,strict=True)):
        router=not second and i==0
        w=getattr(item,'_p102_gate25',item.weight)if router else item.weight
        assert w.device==device and w.is_cuda and w.is_contiguous() and w.shape==size
        assert not w.requires_grad and w.dtype==(torch.bfloat16 if router else torch.float8_e4m3fn)
        weights.append(w)
        if not router:
            s=item.weight_scale
            assert item._p102_split in (4,8,16)
            assert s.is_contiguous()and s.device==w.device and s.dtype==torch.uint8 and s.numel()*32==w.numel()
            scale.append(s)
    return weights,scale
def more16(block,device,layer,section,rows,options):
    if not options:return []
    qty=options['output' if section else 'hot'].get(str(rows),0)
    if not qty:return []
    if section:
        assert type(qty)==int and 1<=qty<=2
        a,b=block.attn.wo_a.weight,block.attn.wo_b.weight
        assert a.dtype==torch.uint8 and a.shape==(1024,4096)
        assert b.dtype==torch.float8_e4m3fn and b.shape==(1024,5120)
        extra=[a] if qty==1 else [b,a]
    else:
        assert type(qty)==int and 1<=qty<=5
        # On the installed MoE implementation the runner delegates the
        # actual parameters to its routed_experts child. Resolve the one
        # packed first projection and verify its exact in-memory layout.
        runner=block.ffn.experts
        owner=getattr(runner,'routed_experts',runner)
        w=getattr(owner,'w13_weight',None)
        if w is None:
            possible=[t for name,t in runner.named_parameters()
                      if name.split('.')[-1]=='w13_weight'and tuple(t.shape)==(384,320,1280)]
            if len(possible)!=1:raise ValueError('missing unique packed expert matrix')
            w=possible[0]
        assert w.dtype==torch.int32 and w.shape==(384,320,1280)and w.is_contiguous()
        order=options['order'][layer][:qty]
        assert len(order)==len(set(order))==qty and all(type(n)==int and 0<=n<384 for n in order)
        extra=[w[x]for x in order]
    assert all(t.device==device and t.is_contiguous()and not t.requires_grad for t in extra)
    return extra
class Context:
    def __init__(self,device):
        self.flag=torch.zeros(1,dtype=torch.int32,device=device)
        self.second=torch.zeros_like(self.flag)
        self.active=0
        self.device=self.flag.device
        self.mode22=torch.zeros(1,dtype=torch.int32,device=self.device)
        self.active22=0
        import os as environment25
        if environment25.getenv('P102_ISOLATED_PEER_CHECK')=='allocated-windows':
            self.early25=torch.zeros(1,dtype=torch.int32,device=self.device)
            self.fifth26=torch.zeros_like(self.early25)
        self.draft22=torch.zeros(1,dtype=torch.int32,device=self.device)
        self.lib=c.CDLL(str(Path(__file__).with_name('libwarm16.so')))
        self.fn=self.lib.anticipate16
        self.fn.argtypes=[c.c_void_p]*5+[c.c_int,c.c_int,c.c_void_p,Plan,c.c_int,c.POINTER(WarmList),c.c_int,c.c_int,c.c_void_p]
        self.fn.restype=c.c_int
        self.extra=c.CDLL(str(Path(__file__).with_name('libselect.so')))
        self.b=self.extra.anticipate16b
        self.b.argtypes=self.fn.argtypes
        self.b.restype=self.fn.restype
        self.rules=json.loads(Path(__file__).with_name('look16.json').read_text())
        self.table={};self.guard={};self.seen=set();self.pins=set()
        self.cadence={}
        plans=json.loads(Path(__file__).with_name('pace17.json').read_text())
        for name,(gain,choice)in plans.items():
            m,k=map(int,name.split('-'))
            blocks,algorithm,pause,weight=choice
            assert 4<=m<=8 and k in (0,6) and .48<=gain<=20. and all(type(i)==int for i in choice)
            assert 32<=blocks<=128 and weight in (1,2)
            assert (algorithm==41 and pause in (1,2))or(algorithm==44 and 2400<=pause<=8100)
            self.cadence[m,k]=choice
    def setup(self,model):
        roots={}
        for name,module in model.named_modules():
            m=re.search(r'(?:^|\.)layers\.(\d+)$',name)
            if m and hasattr(module,'ffn')and hasattr(module,'attn')and int(m[1])<40:
                key=int(m[1])
                assert key not in roots
                roots[key]=module
        if set(roots)!=set(range(40)):raise ValueError(len(roots))
        backing=set()
        for i in range(40):
            for section in (0,1):
                j=i+section
                if j>=40:continue
                rules=self.rules[str(section)]
                if not rules:continue
                tensors,scales=spans16(roots[j],section,self.device)
                backing.update(tensors+scales)
                for m in range(4,9):
                    values=rules.get(str(m))
                    if values is None:continue
                    mode,ctas,fields=values
                    assert all(type(v)==int for v in values) and 1<=mode<=7 and 1<=ctas<=768
                    assert 1<=fields<=15 and (section==0 or not fields&4)
                    data=[t for h,t in enumerate(tensors)if (1<<h)&fields]
                    if fields&8:data+=scales
                    key=i,section,m
                    try:
                        ext=more16(roots[j],self.device,j,section,m,self.rules.get('extensions',{}))
                        if ext:
                            assert len(data)+len(ext)<=8
                            group16(ext)
                    except (AssertionError,AttributeError,IndexError,TypeError,KeyError,ValueError)as exc:
                        if j<=1:log.warning('p102 look16 optional hint unavailable layer=%d section=%d width=%d reason=%s',j,section,m,type(exc).__name__)
                        ext=[]
                    if ext:
                        data+=ext
                        backing.update(ext)
                        self.pins.add(key)
                    tab=group16(data)
                    tab.pad=len(ext)
                    assert sum(t.numel()*t.element_size() for t in data)<=40<<20
                    self.table[key]=tab,mode,ctas
                    self.guard[key]=tuple((t,t.data_ptr(),t.numel()*t.element_size())for t in data)
        assert self.table
        self.backing=backing
        from . import p102_issue176
        p102_issue176.register(self,roots)
def prepare(model,device):
    global state
    if state is not None or os.getenv('P102_LOOK16')!='1'or torch.cuda.get_device_capability(device)!=(8,9):return
    from vllm.distributed import get_tp_group
    tp=get_tp_group()
    if tp.world_size!=8:return
    count=-1
    try:
        ctx=Context(device)
        ctx.setup(model)
        count=len(ctx.table)
    except (AttributeError,ValueError,AssertionError,OSError,TypeError,KeyError)as exc:
        log.warning('p102 look16 setup skipped %s',type(exc).__name__)
    check=torch.tensor([count,-count],device='cpu',dtype=torch.int32)
    dist.all_reduce(check,op=dist.ReduceOp.MIN,group=tp.cpu_group)
    if check[0]<=0 or int(check[0])!=-int(check[1]):
        log.warning('p102 look16 paths differ across ranks')
        return
    counts=torch.tensor([int(key in ctx.pins)for key in sorted(ctx.table)],device='cpu',dtype=torch.int32)
    dist.all_reduce(counts,op=dist.ReduceOp.MIN,group=tp.cpu_group)
    for key,valid in zip(sorted(ctx.table),counts.tolist()):
        if valid or key not in ctx.pins:continue
        ctx.pins.remove(key)
        tab=ctx.table[key][0]
        tab.count-=tab.pad
        tab.pad=0
    state=ctx
    log.info('p102 look16 resident parameters=%d eligible=%d extra=%d',len(ctx.backing),count,len(ctx.pins))
    log.info('p102 pace17 accepted=%d',len(ctx.cadence))
def select(params):
    if state is None:return
    value=(getattr(params,'extra_args',None)or{}).get('p102_look16',0)
    state.active=value if type(value)==int and 0<=value<=15 else 0
    from . import p102_lane22
    p102_lane22.set_policy(state,params)
    state.flag.fill_(state.active&7)
    state.second.fill_((state.active&3)|((state.active&8)>>1))
def issue(x,shared,out,bus,entry,k):
    if out.numel() in (10240,15360):
        from . import p102_small23
        answer=p102_small23.reduce(state,x,shared,out,bus,entry,k,timing)
        if answer is not None:return answer
    if state is None or not timing.track or not torch.cuda.is_current_stream_capturing():return False
    if k not in (0,6) or timing.section!=int(k==6):return False
    from vllm.forward_context import get_forward_context
    if not get_forward_context().additional_kwargs.get('p102_decoder_capture'):return False
    key=timing.layer16,timing.section,timing.width
    if key not in state.table:return False
    tab,mode,ctas=state.table[key]
    off,seq,plan=entry
    if (timing.width,k)in state.cadence:
        ctas,alg,gap,ratio=state.cadence[timing.width,k]
        # Keep the same per-width CTA owners and mailbox counter slots.
        # Never mutate the global dispatch plan or the fallback path.
        assert plan.nr==8 and not plan.nw and plan.threads==256
        plan=Plan(plan.nr,plan.nw,plan.send,gap,plan.threads,alg,ratio)
    n=timing.width*10240
    assert x.is_cuda and x.device==out.device==state.device and x.is_contiguous() and out.is_contiguous()
    assert x.dtype==out.dtype==torch.bfloat16 and x.numel()*2==n*(6 if k else 1)and out.numel()*2==n
    if k:
        assert shared.dtype==x.dtype and shared.is_contiguous()and shared.numel()==out.numel() and shared.device==x.device
    assert all(t.data_ptr()==addr and t.numel()*t.element_size()==amount for t,addr,amount in state.guard[key])
    fn=state.b if tab.pad else state.fn
    flag=state.second if k else state.flag
    from . import p102_history18
    arguments=(x.data_ptr(),shared.data_ptr()if k else None,out.data_ptr(),bus.dev_base+off,
            seq.data_ptr(),bus.rank,n,torch.cuda.current_stream(x.device).cuda_stream,plan,k,c.byref(tab),mode,ctas,flag.data_ptr())
    from . import p102_lane22
    ret=p102_lane22.issue(state,bus,arguments,key)
    if ret is None:ret=p102_history18.reduce_or_use(fn,arguments,key)
    if ret:raise RuntimeError('p102 look16 status '+str(ret))
    if key not in state.seen:
        state.seen.add(key)
        if len(state.seen)in (1,40,80,200,len(state.table)):
            log.info('p102 look16 recorded %d of %d',len(state.seen),len(state.table))
    return True
def audit(batch):
    if state is None or batch.has_prefill or not 4<=batch.num_tokens<=8:return
    from vllm import p102_observe as obs
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    if obs.decode_path!='audit':return
    with gpu_sync_allowed():
        expected=(state.active&7,(state.active&3)|((state.active&8)>>1))
        if (state.flag.item(),state.second.item())!=expected:raise RuntimeError('p102 audit discrepancy look16 flag')
    m=batch.num_tokens
    n=sum(1 for key in state.seen if key[2]==m and state.active&(1<<key[1]))
    eligible=sum(1 for key in state.table if key[2]==m and state.active&(1<<key[1]))
    if n!=eligible:raise RuntimeError(f'p102 audit discrepancy look16 capture m={m}')
    if n:obs.audit_counts['look16']=obs.audit_counts.get('look16',0)+n
    for section,name in enumerate(('pin16','out16')):
        bits=(1<<section)|(4<<section)
        if state.active&bits!=bits:continue
        y=sum(1 for k in state.pins if k[1:]==(section,m))
        if y:obs.audit_counts[name]=obs.audit_counts.get(name,0)+y
