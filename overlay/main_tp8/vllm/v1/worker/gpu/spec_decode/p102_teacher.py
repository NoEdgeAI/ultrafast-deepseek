"""Diagnostic-only capture for self-generated, non-sensitive coding exercises.

The allow directory comes from the existing private per-request capability
check. No token text or prompt is written here. Numeric training records stay
on this host. Only tensor-parallel rank 0 is allowed to take a snapshot.
"""
from pathlib import Path
import os,torch
from vllm.triton_utils import tl,triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

@triton.jit
def _record(enable,src,values,index,first,H,B,I,D):
    if tl.load(enable)==0:return
    i=tl.program_id(0)
    j=tl.program_id(1)
    v=tl.arange(0,1024)
    pos=i*5120+j*1024+v
    tl.store(H+pos,tl.load(src+pos))
    if j==0:
        k=i*1024+v
        tl.store(B+k,tl.load(values+k))
        tl.store(I+k,tl.load(index+k))
        if i==0:tl.store(D,tl.load(first))

class Snapshot:
    def __init__(self,dev):
        self.enabled=torch.zeros(1,device=dev,dtype=torch.int32)
        self.hidden=torch.zeros((7,5120),device=dev,dtype=torch.bfloat16)
        self.base=torch.zeros((7,1024),device=dev,dtype=torch.bfloat16)
        self.ids=torch.zeros((7,1024),device=dev,dtype=torch.int32)
        self.first=torch.zeros(1,device=dev,dtype=torch.int32)
    def take(self,hidden,base,index,anchor):
        assert hidden.is_contiguous()and hidden.shape==(7,5120)
        assert index.is_contiguous()and base.is_contiguous()and base.numel()==7*1024
        _record[(7,5)](self.enabled,hidden,base,index,anchor,self.hidden,self.base,self.ids,self.first)
    def clear(self):
        for v in (self.enabled,self.hidden,self.base,self.ids,self.first):v.zero_()

class Collector:
    def __init__(self,experiment):
        self.exp=experiment
        assert self.exp.mode=='teach' and self.exp.master and (self.exp.opts.get('synthetic')==1 or self.exp.opts.get('_verified_history21')is True)
        assert abs(self.exp.temperature-.65)<1e-4 or (
           self.exp.opts.get('high19')==1 and self.exp.opts.get('contexts')==1 and
           self.exp.prompt<4096 and abs(self.exp.temperature-1.)<1.e-6)
        self.dst=self.exp.root/'numeric'
        self.dst.mkdir(mode=0o700)
        self.size=0;self.part=0;self.seen=0;self.skipped=0
        self.active=False;self.snapshot=None
        self.count=24
        self.limit=min(10000,max(1,int(self.exp.opts.get('limit',4096))))
        self.with_hidden=self.exp.opts.get('features',True)
        dims={'cand':(torch.int32,7,1024),'base':(torch.bfloat16,7,1024),
              'actual':(torch.bfloat16,7,1024),'target':(torch.float32,7,1024),
              'draw':(torch.int32,8),'meta':(torch.int32,7),
              'stats':(torch.float32,7,7),'topids':(torch.int32,7,32),'topp':(torch.float32,7,32)}
        if self.with_hidden:dims['hidden']=(torch.bfloat16,7,5120)
        self.store={k:torch.empty((self.count,*shape),device='cuda',dtype=dt)for k,(dt,*shape)in dims.items()}
    def before(self,r,ib):
        self.active=False
        if self.seen>=self.limit:return
        if self.snapshot is None:
            self.snapshot=r.speculator._p102_snapshot
            self.snapshot.enabled.fill_(1)
        if ib.num_draft_tokens==0:return
        if ib.num_reqs!=1 or ib.num_tokens!=8 or ib.num_draft_tokens!=7 or len(ib.logits_indices)!=8:
            self.skipped+=1
            return
        self.q=r.speculator.draft_logits[0,:7]
        self.active=True
    def verify(self,logits,drafts,out,num):
        if not self.active or logits.shape!=(8,129280):return
        self.active=False
        k=self.size
        s=self.snapshot
        v=self.store
        ids=s.ids.long()
        p=torch.softmax(logits[:7].float(),dim=-1)
        selected=p.gather(1,ids)
        raw=self.q.gather(1,ids)
        qs=(raw.float()/self.exp.temperature).softmax(dim=-1)
        mass=selected.sum(1)
        overlap=torch.minimum(selected,qs).sum(1)
        d=drafts[1:8].long().clamp_min(0).view(7,1)
        pd=p.gather(1,d).flatten()
        qd=(qs*(ids==d)).sum(1)
        val,topid=p.topk(32,dim=-1)
        v['cand'][k].copy_(s.ids)
        v['base'][k].copy_(s.base)
        v['actual'][k].copy_(raw)
        v['target'][k].copy_(selected)
        v['topids'][k].copy_(topid)
        v['topp'][k].copy_(val)
        v['draw'][k].copy_(drafts[:8])
        if self.with_hidden:v['hidden'][k].copy_(s.hidden)
        v['stats'][k].copy_(torch.stack((mass,overlap,pd,qd,
            (qs*qs).sum(1),qs.amax(1),val[:,0]),1))
        a=out.reshape(-1)[:8]
        mask=torch.arange(8,device=a.device)<num[0]
        starts=((a==128821)&mask).any()
        ends=((a==128822)&mask).any()
        match=((torch.arange(7,device=a.device)>=num[0]-1)|(drafts[1:8]==a[:7])).all()
        v['meta'][k].copy_(torch.stack((num[0]-1,s.first[0],starts,ends,match,
            (drafts>=0).all(),torch.isfinite(raw).all())).int())
        self.size+=1;self.seen+=1
        if self.size==self.count:
            with gpu_sync_allowed():self.flush()
    def flush(self):
        if not self.size:return
        data={k:t[:self.size].to('cpu') for k,t in self.store.items()}
        file=self.dst/f'block{self.part:05d}.pt'
        with file.open('xb') as f:
            os.fchmod(f.fileno(),0o600)
            torch.save(data,f)
        self.part+=1
        self.size=0
    def finish(self):
        if self.snapshot is not None:self.snapshot.clear()
        self.flush()
        if hasattr(self,'prefix_cache'):
            self.prefix_cache.flush()
            self.exp.cfg.update(projected_rows=self.prefix_cache.total,context_parts=self.prefix_cache.part)
        self.exp.cfg.update(teach_steps=self.seen,skipped=self.skipped,
                            parts=self.part,features=self.with_hidden)

