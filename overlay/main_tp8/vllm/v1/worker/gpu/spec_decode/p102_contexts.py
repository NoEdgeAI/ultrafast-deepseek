"""Additional projected context for opt-in synthetic DSpark development.
No chat text is recorded. Only the generation that set the private permit
is eligible. The service's untagged execution never takes this path.
"""
from pathlib import Path
import os,torch
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
class Context:
    def __init__(self,c):
        assert c.exp.opts.get('contexts')==1 and c.exp.master and (c.exp.opts.get('synthetic')==1 or c.exp.opts.get('_verified_history21')is True)
        assert c.exp.mode=='teach' and c.exp.prompt<4096
        self.dir=c.dst/'context'
        self.dir.mkdir(mode=0o700)
        self.items=[]
        self.total=0
        self.part=0
    def record(self,c,h,positions,slots,q,qp):
        if c.seen>=c.limit or not c.active and c.skipped>0:return
        attn=slots[0] if isinstance(slots,list)else slots
        if attn is None or h.ndim!=2 or len(h)!=len(positions)or h.shape[1]!=5120:return
        if len(h)>4096 or self.total+len(h)>90000:return
        n=len(h)
        with gpu_sync_allowed():
            row=dict(step=int(c.seen),h=h.detach().to('cpu',copy=True),pos=positions[:n].detach().to('cpu',copy=True),
                ok=(attn[:n]>=0).detach().cpu(),query=q.detach().to('cpu',copy=True),qpos=qp.detach().to('cpu',copy=True))
            self.items.append(row)
            self.total+=n
            if len(self.items)>=96:self.flush()
    def flush(self):
        if not self.items:return
        z=self.items
        body={k:torch.cat([v[k]for v in z])for k in ('h','pos','ok')}
        for name in ('query','qpos'):body[name]=torch.stack([v[name]for v in z])
        body.update(s=torch.tensor([v['step']for v in z],device='cpu',dtype=torch.int32),
                    lens=torch.tensor([len(v['pos'])for v in z],device='cpu',dtype=torch.int32))
        path=self.dir/f'ctx{self.part:04d}.pt'
        with path.open('xb')as f:
            os.fchmod(f.fileno(),0o600)
            torch.save(body,f)
        self.items.clear();self.part+=1
def add(collector,sp,n,slots):
    if collector is None or collector.exp.opts.get('contexts')!=1:return
    if collector.exp.prompt>=4096 or (collector.exp.opts.get('synthetic')!=1 and collector.exp.opts.get('_verified_history21')is not True):return
    if not hasattr(collector,'prefix_cache'):collector.prefix_cache=Context(collector)
    k=sp.num_query_per_req
    collector.prefix_cache.record(collector,sp.hidden_states[:n],sp.context_positions[:n],slots,
              sp.input_buffers.input_ids[:k],sp.input_buffers.positions[:k])
