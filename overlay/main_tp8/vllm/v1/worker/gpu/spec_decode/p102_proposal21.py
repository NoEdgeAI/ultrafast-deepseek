"""Optional 7-row proposal-only projection for the aligned full-support lane.
Never substitutes a checkpoint tensor, sampler, target or verifier. The target
still uses its certified lossless 13-bit representation. One control word is
updated per request before any graph executes.
"""
from pathlib import Path
import ctypes as c
import torch
from vllm.logger import init_logger
log=init_logger(__name__)
class Proposal21:
    def __init__(self,h,n):
        q=h._align11
        assert q.shape==(16384,8320) and q.dtype==torch.uint8 and q.is_contiguous() and q.is_cuda
        assert h._p102_vocab15_valid==n and n in (16384,14592)
        lib=c.CDLL(str(Path(__file__).with_name('libproposal8.so')))
        for name,a,m in [('make8',2,2),('recover8',2,2),('request8',5,3)]:
            fn=getattr(lib,name)
            fn.argtypes=[c.c_void_p]*a+[c.c_int]*m+[c.c_void_p]
            fn.restype=c.c_int
        self.lib=lib
        self.control=q.new_zeros(1,dtype=torch.int32)
        self.extra=q.new_empty((16384,5120))
        self.original=q
        self.rows=n
        self.active=False
        self.logged=False
        self.call('make8',[q,self.extra],n,1)
    def call(self,name,args,*ints):
        rc=getattr(self.lib,name)(*[a.data_ptr()for a in args],*ints,torch.cuda.current_stream(self.control.device).cuda_stream)
        if rc:raise RuntimeError(f'proposal21 {name} failed {rc}')
    def choose(self,enabled):
        self.active=bool(enabled)
        self.control.fill_(int(self.active))
        if self.active and not self.logged:
            self.logged=True
            log.info('p102 alternate proposal21 selected for aligned full vocabulary only')
    def project(self,x):
        assert x.shape==(7,5120) and x.dtype==torch.bfloat16 and x.device==self.extra.device
        z=x.contiguous()
        out=x.new_empty((7,16384))
        self.call('request8',[z,self.original,self.extra,out,self.control],7,self.rows,1)
        return out
    def reference(self,x):
        # Independent dense BF16 matmul for a signed synthetic audit. recover8
        # has already been tested bitwise against BF16 rounding for all shards.
        assert self.active
        w=x.new_empty((16384,5120))
        self.call('recover8',[self.extra,w],self.rows,1)
        return torch.nn.functional.linear(x,w)

