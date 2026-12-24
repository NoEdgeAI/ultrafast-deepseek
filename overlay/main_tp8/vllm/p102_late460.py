"""Only complete 4090-row text partitions between archived images.
No modifications to any image, mask, KV layout, pre/post history or CED policy.
All eight ranks vote before a window can use the row projector.
"""
import os,stat
from pathlib import Path
from types import SimpleNamespace as N
REV='530'
MARK='_owner_suffix460'
ROOT=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80')
current=None
def choice():
    p=ROOT/('postrows'+REV+'.mode')
    try:
        info=p.lstat()
        if (p.resolve()!=p or info.st_uid!=os.getuid()or info.st_nlink!=1 or not stat.S_ISREG(info.st_mode)
            or info.st_mode&0o077 or not 1<=info.st_size<=7):return 0
        return {b'check\n':1,b'on\n':2}.get(p.read_bytes(),0)
    except (TypeError,RuntimeError,ValueError,OverflowError,OSError):return 0
def select(extra,family,level,ids):
    extra.pop(MARK,None)
    if type(level)is not int or level!=100 or family not in ('frames','visiontools')or not 224128<=len(ids)<=1048576:return
    if extra.get('p102_segments')!=2 or extra.get('p102_modal19')!=2 or extra.get('p102_mm_reuse')!=1:return
    if any(k in extra for k in ('_internal_gap442','p102_lab','p102_aux','p102_private21','p102_full_prefill','p102_flow273')):return
    code=choice()
    if code:extra[MARK]=code
def validate(entry,slot,flag):
    from vllm import p102_gap442 as base
    if type(flag)is not int or flag not in (1,2) or not 224128<=entry.prompt_len<=1048576:return
    params=entry.sampling_params
    opts=params.extra_args
    if (base.KEY in opts or getattr(params,'skip_reading_prefix_cache',False) or params.n!=1 or
       opts.get('p102_modal19')!=2 or opts.get('p102_mm_reuse')!=1 or opts.get('p102_segments')!=2):return
    # Feed the existing validator a private descriptor. The request, token
    # sequence, metadata and input tensors are never assigned to or edited.
    ext=opts.copy();ext[base.KEY]=7 if flag==1 else 1
    proxy=N(temperature=params.temperature,top_p=params.top_p,prompt_logprobs=params.prompt_logprobs,extra_args=ext)
    subject=N(sampling_params=proxy,prompt_len=entry.prompt_len,mm_features=entry.mm_features,
        num_computed_tokens=entry.num_computed_tokens,prefill_token_ids=entry.prefill_token_ids,
        prompt_embeds=getattr(entry,'prompt_embeds',None))
    passed=base.validate(subject,slot)
    if not passed:return
    _,spans=passed
    if any(b-a>1024 or b-a<8 for a,b in spans):return
    for f,(lo,hi) in zip(entry.mm_features,spans):
        if f.mm_position.extract_embeds_range()!=[(lo,hi-1)]:return
    return passed
class Scope:
    def __init__(self,entry,slot,stamp,group,rank):
        from vllm import p102_gap442 as base
        self.audit=base.State(entry,stamp,rank)
        self.rank=rank;self.req=entry.req_id;self.group=group;self.check320=self.audit.shadow
        self.rows380=10;self.count380=0;self.compared380=0;self.used380=set()
        self.windows=0;self.decline=0;self.open=False;self.drift=0
        self.last=-1;self.missing=0;self.window_start=0
    def valid(self,ib,step):
        self.audit.qualify(ib,step)
        if not self.audit.open:return False
        req=step.plan.requests[0]
        if req.query_len!=4090 or req.start<=self.last:return False
        if tuple((q.left,q.right)for q in step.p102_parts)!=((0,1920),(1920,4090)):return False
        if req.start<self.audit.spans[0][1]:return False
        return True
    def close(self):
        if self.open and self.count380-self.window_start!=20:self.missing+=1
        self.open=False;self.audit.open=False
    def log(self,end):
        from vllm.logger import init_logger
        init_logger('vllm.post460').info('p102 post460 %d %d %d %d %d %d %d %d %d %d',
          self.rank,int(end),int(self.check320),self.windows,self.decline,self.count380,self.compared380,self.drift,
          self.missing,len(self.used380))
def begin(entry,slot):
    global current
    current=None
    opts=getattr(getattr(entry,'sampling_params',None),'extra_args',None)or{}
    mode=opts.get(MARK)
    if type(mode)is not int or mode not in (1,2):return
    from vllm.distributed import get_tp_group
    from vllm import p102_live,p102_front454
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    tp=get_tp_group()
    if tp.world_size!=8:return
    ok=None
    try:ok=validate(entry,slot,mode)
    except (AttributeError,TypeError,ValueError,OverflowError,KeyError,IndexError):pass
    with gpu_sync_allowed():
        allow=p102_live.consent(bool(ok and p102_front454.room()),tp.cpu_group)
    if not allow:return
    current=Scope(entry,slot,ok,tp.cpu_group,tp.rank_in_group)
    current.log(False)
def finish(req):
    global current
    if current is None or current.req!=req:return
    holding=current
    current=None
    holding.close()
    holding.log(True)
def reset():
    if current is not None:current.close()
def segment(ib,step):
    frame=current
    if frame is None:return
    frame.close()
    from vllm import p102_live
    peer=p102_live.active
    yes=False
    if not (peer is not None and (peer.active or peer.failed)):
        try:yes=frame.valid(ib,step)
        except (AttributeError,IndexError,ValueError,TypeError,KeyError):pass
    # One record per scheduled encoder window; no vote during decode.
    if not p102_live.consent(yes,frame.group):
        frame.decline+=1
        return
    frame.window_start=frame.count380
    frame.windows+=1;frame.last=step.plan.requests[0].start;frame.open=True
def certified(owner,index,shadow):
    return (current is not None and current is owner and current.open and shadow==current.check320 and
             2<=index<=11 and current.rows380==10)
def project(x,xs,layer,out):
    p=current
    if p is None or not p.open:return
    from vllm_sm80.distributed import p102link,p102_rows380
    pending=getattr(p102link._defer,'active',None)
    if pending is None or len(pending)!=5 or not 2<=pending[3]<=11:return
    import torch
    from vllm import p102_tile341 as t,p102_live
    # All shape and layout checks must succeed before a row collective.
    m=len(x)
    v=t.weights(p,layer,1024,5120,True,None)
    ok=bool(v is not None and m==pending[0]and m in (1920,2170) and
         not torch.cuda.is_current_stream_capturing()and x.shape==(m,1024)and xs.shape==(m,32)and
         out.shape==(m,5120)and x.dtype==torch.float8_e4m3fn and xs.dtype==torch.uint8 and out.dtype==torch.bfloat16)
    if ok:
        w,ws=v
        ok=(x.is_cuda and all(q.device==x.device and q.is_contiguous() for q in (x,xs,w,ws,out)) and
          not (x.data_ptr()%4 or w.data_ptr()%16 or ws.data_ptr()%4 or out.data_ptr()%4))
    # The first use of each layer verifies eight-rank agreement before any
    # all-gather. Later uses keep normal shape checks and pointer binding.
    if pending[3]not in p.used380:
        if not p102_live.consent(ok,p.group):return
    elif not ok:
        raise RuntimeError('cached prefill projector no longer matches the qualified layout')
    if p102_rows380.capture(p,x,xs,w,ws,layer,p.check320):return True
