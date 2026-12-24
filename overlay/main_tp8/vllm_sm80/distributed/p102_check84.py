"""Aggregate hint hit counts on an explicitly registered synthetic
eight-row route trace only. Never called in ordinary graph replay. Extra
arrays never contain input tokens, answers, logits or hidden states."""
import ctypes as c,torch
from vllm_sm80.distributed import p102_history18 as backend
def enabled(session):
    return (session is not None and session.route and session.master and session.mode=='routes'
        and session.opts.get('synthetic')==1 and session.opts.get('forecast84')==1)
class Counts:
    def __init__(self,session,unit):
        self.last=-1
        self.unit=unit
        self.probe=unit.forecast83
        self.dev=unit.live.device
        self.memory=torch.zeros((5,40,384),dtype=torch.int32,device=self.dev)
        self.turn=torch.ones(1,dtype=torch.int32,device=self.dev)
        self.private=torch.empty_like(self.probe.tmp)
        self.out=torch.full((len(session.route_buf),5,40,16),-1,dtype=torch.int32,device=self.dev)
        self.template=unit.frozen.clone()
    def step(self,session,l,x):
        i=session.ri
        if l not in self.probe.bank:return
        if self.last!=i:
            assert self.last+1==i and l==2
            if i:
                previous=session.route_buf[i-1].long()
                for which,m in enumerate(range(4,9)):
                    top=previous[:,:m].flatten(1)
                    # Never issue an address load based on the target IDs.
                    good=((top>=0)&(top<384)).int()
                    self.memory[which].bitwise_right_shift_(1)
                    self.memory[which].scatter_add_(1,top.clamp(0,383),good*8)
            self.last=i
        w,b=self.probe.bank[l]
        assert x.is_contiguous()and x.shape==(8,5120)and x.dtype==torch.bfloat16 and x.device==self.dev
        stream=torch.cuda.current_stream(self.dev).cuda_stream
        for which,m in enumerate(range(4,9)):
            tensors=(x,w,self.private,b,self.memory[which,l],self.unit.prior[l],self.turn,self.template[l],self.out[i,which,l])
            if self.probe.next95(*(v.data_ptr()for v in tensors),m,12,.003,stream):raise RuntimeError('address study failed')
    def finish(self,z):
        n=z.route_count
        if self.last!=n-1 or n<8:return
        exact=z.route_buf[:n].long().cpu()
        forecasts=self.out[:n].long().cpu()
        if exact.min()<0 or exact.max()>=384:return
        f=forecasts[:,:,sorted(self.probe.bank)]
        if f.min()<0 or f.max()>=384 or (f.sort(3).values.diff(dim=3)==0).any():return
        base=self.unit.prior.cpu()
        tie=torch.arange(383,-1,-1)
        data={}
        for j,m in enumerate(range(4,9)):
            ids=exact[:,:,:m].flatten(2)
            x=torch.zeros(n,40,384,dtype=torch.int32)
            x.scatter_add_(2,ids,torch.ones_like(ids,dtype=torch.int32))
            record=torch.zeros_like(x)
            for a in range(1,n):record[a]=record[a-1].bitwise_right_shift(1)+x[a-1]*8
            old=((record*3+base)*512+tie).topk(8,dim=2).indices
            active=x[3:].gt(0)
            past=active.gather(2,old[3:]);guess=active.gather(2,forecasts[3:,j].clamp(0,383))
            width=5 if m==7 else 8
            amount=5
            assert (self.unit.tables[2,m][0].want,self.unit.tables[2,m][0].down)==(5,5)
            expanded={4:9,5:11,6:11,7:11,8:13}[m]
            counts=torch.stack((active.sum((0,2)),past[:,:,:amount].sum((0,2)),guess[:,:,:amount].sum((0,2)),
                past[:,:,:width].sum((0,2)),guess[:,:,:width].sum((0,2)),guess[:,:,:expanded].sum((0,2))),1)
            data[str(m)]={str(l):counts[l].tolist()for l in sorted(self.probe.bank)}
        z.cfg['address_hits84']={'turns':n-3,'sums':data}
def observe(session,l,x):
    if not enabled(session)or session.ri<0 or not 0<=l<40 or x.shape!=(8,5120):return
    item=getattr(session,'_read84',None)
    if item is None:
        item=Counts(session,backend.state)
        session._read84=item
    item.step(session,l,x)
def finish(session):
    if not enabled(session):return
    obj=getattr(session,'_read84',None)
    if obj is not None:
        obj.finish(session)
        session._read84=None
