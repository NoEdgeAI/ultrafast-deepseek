"""Feature screen for private, one-use, synthetic replay jobs only.
Require a matching complete prompt, single-row output budget and isolated slot.
Keep CPU data only within that job. User requests and mixed batches are ineligible.
"""
from array import array
from hashlib import sha256
import hmac,os,time,torch
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
KEEP=(8,20,37,38,39)
def digest(tokens):return sha256(array('I',tokens).tobytes()).hexdigest()
def approved(info,params,n,ids):
    try:
        return (info.get('purpose')=='public19' and info.get('synthetic')==1 and
            info.get('record')==list(KEEP) and info.get('until',0)>=time.time() and
            info.get('until')<=time.time()+310 and info.get('from_pos',0)>0 and
            info['from_pos']<n-8 and params.max_tokens==1 and
            127<=n<=4090 and n==len(ids)==info.get('n') and
            isinstance(ids,(list,tuple)) and hmac.compare_digest(digest(ids),info['input_proof']) and
            all(type(t)is int and 0<=t<129280 and t!=129264 for t in ids))
    except (AttributeError,ValueError,TypeError,OverflowError,KeyError):
        return False
class Layers:
    def __init__(self,exp):
        self.exp=exp
        self.start=exp.opts['from_pos'];self.left=0
        self.store={i:[]for i in KEEP};self.cursor=0;self.take=0;self.good=True;self.original=None;self.trained=None
        self.resident=torch.cuda.memory_stats().get('num_alloc_retries',0)
    def before(self,ib):
        self.take=0
        if not self.good:return
        try:
            n=int(ib.num_tokens)
            if (ib.num_reqs!=1 or list(ib.req_ids)!=[self.exp.req] or self.cursor+n>self.exp.prompt
                or self.exp.opts['until']<time.time()):
                self.good=False;return
            # Only the replay's verified token IDs can arm collection.
            with gpu_sync_allowed():
                pos=ib.positions[:n].detach().cpu().tolist()
                ids=ib.input_ids[:n].detach().cpu().tolist()
            if pos!=list(range(self.cursor,self.cursor+n)) or self.original is None or ids!=self.original[self.cursor:self.cursor+n]:
                self.good=False;return
            self.left=max(0,self.start-self.cursor)
            self.take=n;self.cursor+=n
            if (self.exp.opts.get('trace191')==1 and 127<=n<=1024 and self.start==1
                and self.exp.prompt==n and self.cursor==n and self.good):
                from vllm.p102_signals191 import Signals
                self.signals191=Signals(self)
        except Exception:
            self.good=False
    def record(self,i,aux,features):
        if not self.good or self.take<=self.left or i not in self.store:return
        try:
            self.trained=list(features)
            x=aux[self.left:self.take]
            if x.ndim!=2 or x.shape!=(self.take-self.left,5120) or x.dtype!=torch.bfloat16:
                self.good=False;return
            with gpu_sync_allowed():self.store[i].append(x.detach().to(device='cpu',copy=True))
        except Exception:
            self.good=False
    def finish(self):
        self.original=None
        self.exp.layer_probe=None
        self.exp.cfg.update(probe_complete=False,probe_count=self.cursor,aux=self.trained,
            retries=int(torch.cuda.memory_stats().get('num_alloc_retries',0))-self.resident)
        if not self.good or self.cursor!=self.exp.prompt:return
        if any(not xs or sum(len(x)for x in xs)!=self.cursor-self.start for xs in self.store.values()):return
        arr={str(i):torch.cat(xs) for i,xs in self.store.items()}
        dest=self.exp.root/'replay.pt'
        with dest.open('xb') as f:
            os.fchmod(f.fileno(),0o600)
            torch.save(arr,f)
        self.exp.cfg.update(probe_complete=True)
        if self.good and getattr(self,'signals191',None) is not None:
            self.signals191.write(self.exp)
        self.store.clear()
def observe(exp,i,features,aux,h,res,post,mix,op,sp):
    layer=getattr(exp,'layer_probe',None)
    if layer is None or not layer.good or not layer.take or sp or i not in KEEP:return
    if aux is not None:
        layer.record(i,aux,features)
        return
    # Reconstruct only the probe slice. The regular forward never consumes it.
    xs=(h,res,post,mix)
    if any(x is None or x.shape[0]<layer.take for x in xs):
        layer.good=False;return
    try:
        n=layer.take
        parts=[]
        for start in range(layer.left,n,256):
            stop=min(start+256,n)
            parts.append(op(*(v[start:stop]for v in xs)).mean(dim=1))
        if parts:
            left=layer.left;total=layer.take
            layer.take=n-left;layer.left=0
            layer.record(i,torch.cat(parts,dim=0),features)
            layer.left=left;layer.take=total
    except Exception:
        layer.good=False

