"""Request-local image overlap with bit-for-bit confirmation at consumption.
No sockets of our own, no reference outside this request. Each existing IPC
client has exactly one producer. Only work intended for an already-qualified
grid is enqueued. Clearing any pending request drains all current transfers.
"""
import os,stat,logging,time,atexit,collections
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import torch
log=logging.getLogger('vllm.p102_overlap24')
bf=torch.bfloat16
MAX_BYTES=720*1024**2
WINDOW=8
_session=None
_extra=None
_previous=None
_disabled=False
_verified=collections.Counter()
_invalid=set()
def setting():
    p=os.getenv('P102_LOOKAHEAD24')
    if not p:return ''
    try:
        f=Path(p);m=f.lstat()
        if not stat.S_ISREG(m.st_mode)or m.st_uid!=os.getuid()or m.st_mode&0o077 or m.st_size>18:return ''
        v=f.read_text().strip()
        return v if v in ('one','two','late','compare')else''
    except (OSError,UnicodeError):return ''
def constraints(req):
    items=req.mm_features
    opts=getattr(req.sampling_params,'extra_args',None)or{}
    if not items or not 4<=len(items)<=384 or any(t.modality!='image'for t in items):return False
    if getattr(req,'lora_request',None)is not None or 'p102_lab'in opts:return False
    if getattr(req.sampling_params,'prompt_logprobs',None)is not None:return False
    if getattr(req,'prompt_embeds',None)is not None:return False
    return True
def grid(t):
    if t.data is None:return
    try:
        raw=t.data['patches'].data
        g=t.data['vit_grid'].data
        if not isinstance(raw,torch.Tensor)or not isinstance(g,torch.Tensor):return
        if raw.dtype!=bf or raw.device.type!='cpu'or g.device.type!='cpu'or not raw.is_contiguous():return
        if g.dtype not in (torch.int32,torch.int64)or g.numel()!=2:return
        h,w=[int(z)for z in g.view(-1).tolist()]
        if not(0<h<=10000 and 0<w<=10000 and h*w<=10000):return
        if raw.numel()!=h*w*588:return
        n=((h+2)//3)*((w+2)//3)
        if n+((h+2)//3)+2>1024:return
        return raw.view(h*w,3,14,14),h,w,n
    except (AttributeError,IndexError,TypeError,KeyError,RuntimeError):return
def same(a,b):
    return (a.device.type==b.device.type=='cpu'and a.dtype==b.dtype==bf and a.shape==b.shape
        and a.is_contiguous()and b.is_contiguous()and torch.equal(a.view(torch.int16),b.view(torch.int16)))
def calculate(client,raw,h,w):
    # Each IPC worker copies the tensor into an anonymous buffer, awaits
    # completion, and clears that buffer. Only the parent uses CUDA copy.
    with torch.inference_mode():
        y=client.image(raw,h,w)
        if y is None:return None
        n=((h+2)//3)*((w+2)//3)
        if y.dtype!=bf or y.device.type!='cpu'or y.shape!=(n,5120)or not y.is_contiguous():
            raise ValueError('invalid response layout')
        return y
class Window:
    def __init__(self,key,inputs,main,peer,style,verified,bad,width):
        self.key=key;self.inputs=inputs;self.clients=(main,peer)
        self.pool=[ThreadPoolExecutor(max_workers=1,thread_name_prefix='vit24a')]
        if peer:self.pool.append(ThreadPoolExecutor(max_workers=1,thread_name_prefix='vit24b'))
        self.style=style;self.ready=verified;self.bad=bad;self.width=width
        self.start=0;self.closed=False
        self.queue=deque();self.bytes=0;self.peak=0
        self.stats=collections.Counter()
        self.wait=0.;self.copy=0.;self.started=time.monotonic()
        self.fail=False;self.submitted=collections.Counter()
    def schedule(self):
        if self.closed:raise RuntimeError('inactive schedule')
        while self.start<len(self.inputs)and len(self.queue)<self.width:
            data,h,w,n=self.inputs[self.start]
            size=data.nbytes+2*n*5120
            pair=(h,w)
            have=self.clients[1]is not None and pair not in self.bad
            verify=have and (self.style=='compare'or self.ready[pair]+self.submitted[pair]<2)
            if verify:size+=2*n*5120
            if self.bytes+size>MAX_BYTES:break
            tick=time.monotonic()
            source=data.clone().contiguous()
            self.copy+=time.monotonic()-tick
            use_aux=have and not verify and self.ready[pair]>=2 and self.start%2==1
            side=int(use_aux)
            main=self.pool[side].submit(calculate,self.clients[side],source,h,w)
            check=None
            if verify:
                self.submitted[pair]+=1
                check=self.pool[1].submit(calculate,self.clients[1],source,h,w)
            self.queue.append((source,h,w,main,check,side,size))
            self.bytes+=size;self.peak=max(self.peak,self.bytes);self.start+=1
            self.stats['sent']+=1
    def prime49(self,raw,h,w):
        if self.closed or self.start or self.queue:return False
        candidate=raw.to('cpu',non_blocking=False).contiguous()
        for j,(source,gh,gw,n)in enumerate(self.inputs):
            if h==gh and w==gw and same(source,candidate):
                if j:
                    self.inputs=self.inputs[j:]
                    self.stats['deferred49']+=j
                self.schedule()
                return True
        return False
    def fetch(self,raw,h,w):
        if self.closed or not self.queue:return None
        original,r,c,main,check,side,size=self.queue[0]
        if h!=r or w!=c:return None
        # Native execution re-establishes input order. Raw CPU candidates
        # are never accepted based on shape, user IDs, or pixel hashes alone.
        candidate=raw.to('cpu',non_blocking=False).contiguous()
        if not same(original,candidate):return None
        if main.done():self.stats['complete']+=1
        ts=time.monotonic()
        y=main.result(timeout=16.)
        if check is not None:
            z=check.result(timeout=16.)
            self.submitted[(h,w)]-=1
            if z is None or y is None or not same(y,z):
                self.bad.add((h,w));self.ready.pop((h,w),None)
                self.stats['differ']+=1
                return None
            self.ready[(h,w)]+=1;self.stats['checks']+=1
        if y is None or (side and ((h,w)in self.bad or self.ready[(h,w)]<2)):return None
        self.wait+=time.monotonic()-ts
        self.stats['extra']+=side;self.stats['used']+=1
        self.queue.popleft();self.bytes-=size
        self.schedule()
        return y
    def close(self):
        if self.closed:return
        self.closed=True
        for data,h,w,primary,check,side,size in self.queue:
            primary.cancel()
            if check is not None:check.cancel()
        for p in self.pool:p.shutdown(wait=True,cancel_futures=True)
        for data,h,w,primary,check,side,size in self.queue:
            for f in (primary,check):
                if f is not None and not f.cancelled()and f.exception()is not None:self.fail=True
        self.inputs=[];self.queue.clear();self.bytes=0
        log.info('p102 visual24 style=%s sent=%d used=%d ready=%d secondary=%d checks=%d diff=%d failed=%d peak_mb=%d wait_ms=%.3f copy_ms=%.3f',
            self.style,self.stats['sent'],self.stats['used'],self.stats['complete'],self.stats['extra'],self.stats['checks'],
            self.stats['differ'],int(self.fail),self.peak>>20,1000*self.wait,1000*self.copy)
def drop_extra():
    global _extra
    if _extra is not None:
        try:_extra.close()
        except Exception:pass
    _extra=None;_verified.clear()
def end(key=None):
    global _session
    obj=_session
    if obj is not None and (key is None or obj.key==key):
        _session=None
        obj.close()
        if obj.fail:drop_extra()
def stop():
    global _previous
    end();drop_extra();_previous=None
atexit.register(stop)
def admit(req,owner,ready,blocked,allowed,mode,encoded=None):
    global _session,_extra,_previous,_disabled
    end()
    if owner is None or mode!=4 or _disabled:return
    if _previous is not owner:
        _previous=owner;_verified.clear()
    try:
        if not constraints(req):return
        style=setting()
        if not style:return
        deferred49=not owner.ready
        policy=allowed()
        if not policy:return
        start=int(req.num_computed_tokens)
        if start<0:return
        present=encoded if type(encoded)is dict else {}
        items=[];last=-1;first=None;skipped=0;seen=set()
        for obj in req.mm_features:
            p=obj.mm_position
            a,b=int(p.offset),int(p.offset+p.length)
            if not(last<=a<b<=req.prompt_len):return
            last=b
            if b<=start:continue
            # Skip work only. Any discrepancy takes the normal existing fallback.
            key=getattr(obj,"identifier",None)
            if type(key)is str and 0<len(key)<=256:
                if key in present or key in seen:
                    skipped+=1
                    continue
                seen.add(key)
            pair=grid(obj)
            if pair is None:continue
            _,h,w,_=pair
            # Approval for delivery remains in p102_vision_fast.choose().
            if (h,w)in blocked or (h,w)not in policy:continue
            if first is None:first=a
            items.append(pair)
        if skipped:
            log.info("p102 ahead31 hits=%d queued=%d",skipped,len(items))
        if len(items)<4:return
        peer=None
        if style in ('two','compare','late'):
            if _extra is None:
                _extra=type(owner)(Path(os.environ['P102_VISION_DIR']),3)
            if _extra.available(0.):peer=_extra
        room=64 if first-start>=120000 and style!='late'else WINDOW
        _session=Window(req.req_id,items,owner,peer,style,_verified,_invalid,room)
        if style!='late' and not deferred49:_session.schedule()
        if deferred49 or any(ready[(h,w)]<2 for _,h,w,_ in items):
            log.info('p102 warm49 new=%d pending=%d',sum(ready[(h,w)]<2 for _,h,w,_ in items),int(deferred49))
    except Exception as err:
        log.warning('p102 visual24 kept sequential encoding after admission error %s',type(err).__name__)
        stop();_disabled=True
def obtain(client,raw,h,w):
    if _session is not None:
        if client is _session.clients[0]:
            try:
                if not _session.start:
                    _session.prime49(raw,h,w)
                value=_session.fetch(raw,h,w)
                if value is not None:return value
            except Exception:
                _session.fail=True
                end()
                raise
        # A changed request order, a skipped cached item, or a failed
        # optional comparison returns to the standard sequential encoder.
        end()
    return client.image(raw,h,w)

