"""Frozen-target proposal tests. All changes precede sampling and q caching.

Read only a locally approved, immutable file with its SHA-256 name. Never
use a request-provided path. Revert indexed weights before the next request.
The ordinary path leaves all native embeddings and candidate scores intact.
"""
import hashlib,os,re,json,stat,time
from pathlib import Path
import torch
from vllm.triton_utils import triton,tl
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.logger import init_logger
log=init_logger(__name__)

@triton.jit
def _hidden(Flags,H,W,Out):
    if tl.load(Flags+1)==0:return
    i=tl.program_id(0)
    j=tl.program_id(1)
    col=tl.arange(0,8192)
    h=tl.load(H+i*5120+col,mask=col<5120,other=0.).to(tl.float32)
    w=tl.load(W+j*5120+col,mask=col<5120,other=0.).to(tl.float32)
    y=tl.sum(h*w,0)*tl.rsqrt(tl.sum(h*h,0)/5120.+1e-6)
    tl.store(Out+i*256+j,y)

@triton.jit
def _condition(Flags,Offset,Hist,Lookup,Hidden,Anchor,Drafts,Embed,I:tl.constexpr):
    if tl.load(Flags)==0:return
    j=tl.arange(0,256)
    original=tl.load(Embed+j).to(tl.float32)
    y=tl.load(Offset+I*256+j).to(tl.float32)
    if tl.load(Flags+1)!=0:
        y+=tl.load(Hidden+I*256+j)
    if tl.load(Flags+2)!=0:
        for dist in tl.static_range(0,4):
            if I>=dist:
                if I==dist:
                    key=tl.load(Anchor)
                else:
                    key=tl.load(Drafts+I-dist-1)
                row=tl.load(Lookup+key,mask=(key>=0)&(key<129280),other=0)
                y+=tl.load(Hist+(8192*dist+row)*256+j).to(tl.float32)
    tl.store(Embed+j,original+y)

def safe_file(p):
    q=p.lstat()
    return q.st_uid==os.getuid()and not q.st_mode&0o077 and stat.S_ISREG(q.st_mode)

def approved(params):
    extra=getattr(params,'extra_args',None)or{}
    auth=extra.get('p102_head_key')
    if not isinstance(auth,str)or not re.fullmatch('[a-f0-9]{32}',auth):return None
    root=Path(os.environ['P102_HEAD_DIR'])
    f=root/(auth+'.allow')
    try:
        if not safe_file(f):return None
        cfg=json.loads(f.read_text())
    except (OSError,ValueError):return None
    digest=cfg.get('hash','')
    if (cfg.get('until',0)<time.time() or cfg.get('synthetic')!=1
            or not re.fullmatch('[a-f0-9]{64}',digest)):return None
    return digest

def load_weights(digest):
    from safetensors.torch import load
    file=Path(os.environ['P102_HEAD_DIR'])/(digest+'.safetensors')
    assert safe_file(file)and file.stat().st_size<100000000
    blob=file.read_bytes()
    assert hashlib.sha256(blob).hexdigest()==digest
    d=load(blob)
    assert d and set(d)<={'in_idx','in_val','out_idx','out_val','pos','hidden','history','lookup'}
    for name in ('in','out'):
        if name+'_val' in d:
            ix=d[name+'_idx']
            assert ix.dtype==torch.long and ix.ndim==1 and 0<ix.numel()<=32768
            assert ix.min()>=0 and ix.max()<129280 and ix.unique().numel()==ix.numel()
            assert d[name+'_val'].shape==(len(ix),256)
        else:assert name+'_idx' not in d
    if 'history'in d:
        assert d['lookup'].shape==(129280,)and d['lookup'].dtype==torch.int32
        assert d['lookup'].min()>=0 and d['lookup'].max()<8192
        assert not d['history'][:,0].count_nonzero()
    else:assert 'lookup' not in d
    for name,shape in [('pos',(7,256)),('hidden',(256,5120)),('history',(4,8192,256))]:
        if name in d:assert d[name].shape==shape
    for name,v in d.items():
        if not name.endswith('_idx')and name!='lookup':
            assert v.dtype==torch.bfloat16 and v.isfinite().all() and v.abs().max()<50
    return d

class Modifier:
    def __init__(self,head):
        self.a=head.markov_w1.weight
        self.b=head.markov_w2.weight
        assert self.a.dtype==self.b.dtype==torch.bfloat16
        assert self.a.shape==self.b.shape==(129280,256)
        dev=self.a.device
        def alloc(*shape,dtype=torch.bfloat16):
            return torch.zeros(shape,dtype=dtype,device=dev)
        self.enabled=alloc(3,dtype=torch.int32)
        self.pos=alloc(7,256)
        self.hist=alloc(4,8192,256)
        self.lookup=alloc(129280,dtype=torch.int32)
        self.hidden=alloc(256,5120)
        self.y=alloc(7,256,dtype=torch.float32)
        self.saved=[]
        self.active=None
    def begin(self,hidden):
        _hidden[(7,256)](self.enabled,hidden,self.hidden,self.y,num_warps=4)
    def modify(self,anchor,drafts,emb,i):
        _condition[(1,)](self.enabled,self.pos,self.hist,self.lookup,self.y,anchor,drafts,emb,i,num_warps=2)
    def restore(self):
        if self.active is None:return
        self.enabled.zero_()
        for p,i,old in self.saved:p.index_copy_(0,i,old)
        self.saved=[]
        self.active=None
    @torch.inference_mode()
    def select(self,params):
        key=approved(params)
        if key==self.active:return
        self.restore()
        if key is None:return
        with gpu_sync_allowed():
            d=load_weights(key)
            # Stash only touched rows, preserving the original BF16 bits.
            self.active=key
            try:
                for k,p in [('in',self.a),('out',self.b)]:
                    if k+'_val'in d:
                        idx=d[k+'_idx'].to(p.device)
                        self.saved.append((p,idx,p.index_select(0,idx)))
                        p.index_copy_(0,idx,d[k+'_val'].to(p.device))
                self.pos.zero_()
                if 'pos'in d:self.pos.copy_(d['pos'])
                if 'hidden'in d:self.hidden.copy_(d['hidden'])
                if 'history'in d:
                    self.hist.copy_(d['history'])
                    self.lookup.copy_(d['lookup'])
                self.enabled[1].fill_(int('hidden'in d))
                self.enabled[2].fill_(int('history'in d))
                self.enabled[0].fill_(int(any(k in d for k in ('pos','hidden','history'))))
            except Exception:
                self.restore()
                raise
        log.info('p102: approved proposal-only test loaded %s',key[:12])
