"""Prepare read-only DSpark context in parallel with block verification.
The first verifier exchange has twelve native FP32 statistics per row.
Send the 640 projected BF16 values as opaque words on the same rank.
There is no second communication stream. Only the uncommitted local
projections run on a side stream. No cache write is allowed here."""
import torch
H=5120
def packet(stats,projection):
    m=len(projection)
    if (stats.shape!=(1,m,12)or stats.dtype!=torch.float32 or projection.shape!=(m,640)
          or projection.dtype!=torch.bfloat16 or not projection.is_contiguous()or not stats.is_contiguous()
          or projection.device!=stats.device or not 4<=m<=8):
        raise RuntimeError('invalid verifier packet')
    # Integer views preserve all NaN payloads and signed zeros.
    return torch.cat((stats.view(torch.int32),projection.view(torch.int32).view(1,m,320)),dim=2)
def extract(x,m):
    if (not 4<=m<=8 or x.dtype!=torch.int32 or x.shape!=(8,m,332)or not x.is_contiguous()):
        raise RuntimeError('incomplete verifier packet')
    stats=x[:,:,:12].contiguous().view(torch.float32)
    body=x[:,:,12:].view(torch.bfloat16).movedim(0,1).reshape(m,5120)
    if not body.is_contiguous()or not stats.is_contiguous():
        raise RuntimeError('incompatible verifier result')
    return stats,body
class Exchange:
    def __init__(self,group,dev,projection,consume,style):
        self.group=group;self.dev=dev;self.project=projection;self.local=consume
        assert group.world_size==8 and style in (1,2,3)
        self.streams=[torch.cuda.Stream(device=dev)for _ in range(2)]
        self.waiting=None;self.steps=0;self.style=style
        self.source=torch.zeros((8,3*H),device=dev,dtype=torch.bfloat16)
    def start(self,m):
        if not (4<=m<=8)or self.waiting is not None:raise RuntimeError('overlapping draft context')
        root=torch.cuda.current_stream(self.dev)
        other=next(s for s in self.streams if s.cuda_stream!=root.cuda_stream)
        self.waiting=(m,root,other)
        self.stage=1
        if self.style==1:self.prepare()
    def prepare(self):
        m,root,other=self.waiting
        if self.stage!=1 or root!=torch.cuda.current_stream(self.dev):
            raise RuntimeError('incorrect projection stream')
        other.wait_stream(root)
        with torch.cuda.stream(other):
            self.value=self.project(self.source[:m])
        self.stage=2
    def all_gather(self,v,dim=0):
        # Called strictly twice by the aligned verifier: first the stats
        # then correction scores. No side stream may touch these channels.
        m,root,other=self.waiting
        if v.shape[0:2]!=(1,m)or root!=torch.cuda.current_stream(self.dev)or dim!=0:
            raise RuntimeError('incorrect verifier call shape')
        if self.stage==3:
            if v.shape[-1]!=4:raise RuntimeError('expected correction scores')
            self.stage=4
            return self.group.all_gather(v,dim=0)
        if self.stage!=2 or v.shape[-1]!=12:raise RuntimeError('expected verification statistics')
        root.wait_stream(other)
        fused=packet(v,self.value)
        joined=self.group.all_gather(fused,dim=0)
        stats,h=extract(joined,m)
        other.wait_stream(root)
        with torch.cuda.stream(other):
            self.local_result=self.local(h,m)
        # Retain h until the stream join even during uncaptured warm-up.
        self.keep=(fused,joined,h)
        self.stage=3
        return stats
    def finish(self):
        m,root,other=self.waiting
        if self.stage!=4 or root!=torch.cuda.current_stream(self.dev):
            raise RuntimeError('incomplete verifier exchange')
        root.wait_stream(other)
        vals=self.local_result
        self.steps+=1
        self.waiting=self.value=self.keep=self.local_result=None
        self.stage=0
        return vals

