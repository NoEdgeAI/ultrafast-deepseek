"""Skip work only beyond a conservative K. The real host chooser keeps its
authority and checks the upper bound from the same D2H confidence packet."""
from pathlib import Path
import torch,ctypes as ct,os
from vllm.triton_utils import triton,tl
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax
from vllm.logger import init_logger
log=init_logger(__name__)
@triton.jit
def _noise_guard(Logits,Slot,Temps,Seeds,Pos,Best,R,Limit,I:tl.constexpr):
    if tl.load(Limit)<=I:return
    block=tl.program_id(0)
    col=block*512+tl.arange(0,512)
    k=R*16384+col
    v=tl.load(Logits+col,mask=k<129280,other=-float('inf')).to(tl.float32)
    slot=tl.load(Slot)
    seed=tl.load(Seeds+slot,mask=slot>=0,other=0)
    temp=tl.load(Temps+slot,mask=slot>=0,other=0.)
    step=tl.load(Pos)-1
    z,i=gumbel_noised_argmax(v,k,k<129280,seed,step,temp,IS_DRAFTING=True,USE_FP64=False,APPLY_TEMPERATURE=True)
    tl.store(Best+block,z)
    tl.store(Best+32+block,R*16384+block*512+i)
class Ceiling:
    def __init__(self,device,guide):
        self.lib=ct.CDLL(str(Path(__file__).with_name('libcap.so')))
        for name,n,m in [('ceiling',5,1),('score_limit',5,2),('ballot_limit',6,3)]:
            f=getattr(self.lib,name)
            f.argtypes=[ct.c_void_p]*n+[ct.c_int]*m+[ct.c_void_p]
            f.restype=ct.c_int
        self.device=device
        self.coeff=torch.from_numpy(guide.marginal).contiguous().to(device=device)
        self.cost=torch.from_numpy(guide.fresh12).contiguous().to(device=device)
        assert self.coeff.shape==(29,7)and self.coeff.dtype==torch.float64 and self.cost.shape==(5,)and self.cost.dtype==torch.float64
        self.armed=torch.zeros(1,dtype=torch.int32,device=device)
        self.limit=torch.full_like(self.armed,7)
        self.in_use=False
    def compute(self,x,armed=None,limit=None):
        aa=self.armed if armed is None else armed
        ll=self.limit if limit is None else limit
        n=aa.numel()
        assert x.is_contiguous()and x.dtype==torch.float32 and x.numel()>=8*n and ll.numel()==n
        code=self.lib.ceiling(x.data_ptr(),self.coeff.data_ptr(),self.cost.data_ptr(),aa.data_ptr(),
                              ll.data_ptr(),n,torch.cuda.current_stream(x.device).cuda_stream)
        if code:raise RuntimeError(f'P102 upper K status {code}')
    def markov(self,w,x,scores,q,i):
        assert x.dtype==scores.dtype==q.dtype==w.dtype==torch.bfloat16 and q.numel()==16384
        assert w.shape==(scores.numel(),256) and x.numel()==256 and x.is_contiguous()and w.is_contiguous()and scores.is_contiguous()and q.is_contiguous()
        code=self.lib.score_limit(w.data_ptr(),x.data_ptr(),scores.data_ptr(),q.data_ptr(),self.limit.data_ptr(),
            scores.numel(),i,torch.cuda.current_stream(x.device).cuda_stream)
        if code:raise RuntimeError(f'P102 upper K Markov status {code}')
    def noise(self,q,idx,temp,seeds,pos,tmp,rank,i):
        _noise_guard[(32,)](q,idx,temp,seeds,pos,tmp,rank,self.limit,i,num_warps=4)
    def draw(self,q,idx,temp,seeds,pos,out,trans,rank,i):
        assert trans is not None and trans.rank==rank
        assert idx.numel()==out.numel()==1 and idx.dtype in (torch.int32,torch.int64) and out.dtype in (torch.int32,torch.int64)
        tmp=q.new_empty((1,2,32),dtype=torch.float32)
        self.noise(q,idx,temp,seeds,pos,tmp,rank,i)
        code=self.lib.ballot_limit(tmp.data_ptr(),idx.data_ptr(),out.data_ptr(),trans.address,trans.seq.data_ptr(),
            self.limit.data_ptr(),rank,out.element_size(),i,torch.cuda.current_stream(q.device).cuda_stream)
        if code:raise RuntimeError(f'P102 upper K election status {code}')
        return out
