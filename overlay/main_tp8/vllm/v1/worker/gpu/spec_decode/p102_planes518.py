"""Seven-row proposal-only path. Always retain all 129280 candidate tokens.
The target's lossless representation is independently checked at install.
During graph capture a per-request scalar chooses the read width. No request
can supply its own scalar or point this kernel at another projection.
"""
import torch,hashlib,os,ctypes as ct
from pathlib import Path
import torch.nn.functional as F
from vllm.logger import init_logger
LOG=init_logger(__name__)
LAYOUT='ed37ba523e7b3e1a954186bac809f4f1c5a0425d95309571b0bb22497f241fff'
SHA='a68d81da099b0b582452a53ce59360361274a6239efc4cae376ccd9fc2242d99'
def _api():
    f=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route418/libroute518.so')
    m=f.lstat()
    if (f.resolve()!=f or not f.is_file()or m.st_uid!=os.getuid()or m.st_mode&0o022 or m.st_nlink!=1
         or hashlib.sha256(f.read_bytes()).hexdigest()!=SHA):
        raise RuntimeError('proposal projection not recognized')
    route=ct.CDLL(str(f)).route518
    route.argtypes=[ct.c_void_p]*4+[ct.c_int]*3+[ct.c_void_p]
    route.restype=ct.c_int
    return route
class Proposal:
    def __init__(self,q,n,layout):
        assert layout==LAYOUT and q.is_cuda and q.is_contiguous()and q.dtype==torch.uint8
        assert q.shape==(16384,8320)and q.data_ptr()%128==0 and n in (16384,14592)
        self.q=q
        self.rows=n
        self.active=False
        self.control=q.new_zeros((1,),dtype=torch.int32)
        self.fn=_api()
    def choose(self,enabled):
        self.active=bool(enabled)
        self.control.fill_(int(self.active))
    def project(self,x):
        assert x.shape==(7,5120)and x.dtype==torch.bfloat16 and x.device==self.q.device
        z=x.contiguous()
        if z.data_ptr()%16:z=z.clone()
        out=x.new_empty((7,16384))
        args=[z.data_ptr(),self.q.data_ptr(),out.data_ptr(),self.control.data_ptr(),7,self.rows,16384]
        rc=self.fn(*args,torch.cuda.current_stream(x.device).cuda_stream)
        if rc:raise RuntimeError(f'width selection failed {rc}')
        return out
    def reference(self,x):
        from . import p102_head15
        assert self.active and not torch.cuda.is_current_stream_capturing()
        w=p102_head15.restore(self.q,self.rows)
        # Only the private temporary is rounded. Rows past the last shard
        # remain zero, exactly as in the independent reference projection.
        w[:self.rows].view(torch.int16).bitwise_and_(-16).bitwise_or_(8)
        return F.linear(x,w)
def certify(q,valid,raw,gen):
    assert raw.shape==(16384,5120)and raw.is_contiguous()and raw.dtype==torch.bfloat16
    assert not torch.cuda.is_current_stream_capturing()
    obj=Proposal(q,valid,LAYOUT)
    words=raw.clone()
    words[:valid].view(torch.int16).bitwise_and_(-16).bitwise_or_(8)
    ok=[]
    for active in (0,1,0,1,1,0):
        obj.choose(active)
        x=torch.randn(7,5120,generator=gen,dtype=raw.dtype,device=raw.device)
        z=obj.project(x)
        ref=F.linear(x,words if active else raw)
        ok.append((ref.view(torch.int16)==z.view(torch.int16)).all()&torch.isfinite(z).all())
    return bool(torch.stack(ok).all().item())
