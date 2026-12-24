"""p102 staged FP32 sum and exact all-gather. No network, one TP8 group per host."""
import threading
_defer=threading.local()
import ctypes as ct
import mmap
import os
from pathlib import Path

import torch
from .host_shm_all_reduce import HostShmAllreduce, HEADER_BYTES

V, I = ct.c_void_p, ct.c_int
_COMMON = [V,V,V,V,V,I,I,I,I,V]
_HEADER = 16384

class Staged(HostShmAllreduce):
    def __init__(self, group, device, kind, cap):
        assert kind in ('sum','gather','small')
        self.kind = kind
        self.pipe = self.crew = None
        self.workers = int(os.environ.get('P102_LINK_WORKERS','24'))
        self.tile = int(os.environ.get('P102_LINK_TILE','2097152'))
        self.gpu = int(os.environ.get('P102_GPU_PIPE','0'))
        super().__init__(group, device, max_size=cap)

    def _setup(self):
        assert self.world_size==8 and 1<=self.workers<=32 and self.tile%64==0
        self.seg_bytes=HEADER_BYTES+(16 if self.kind=='small' else 9)*self.slot_bytes
        return super()._setup()

    def _load(self):
        super()._load()
        self.lib=ct.CDLL(str(Path(__file__).with_name('libp102link.so')))
        lib=self.lib
        for sym,args,ret in [
            ('create_pipe',[],V),('release_pipe',[V],None),('gather_by_rows',_COMMON,I),
            ('cpu_start',[V,I,I,I,I],V),('cpu_release',[V],None),
            ('pipeline',_COMMON+[V,I,I],I),('small_gather',_COMMON,I),
            ('host_gather',_COMMON,I),
        ]:
            f=getattr(lib,sym)
            f.argtypes=args
            f.restype=ret
        self.op={'sum':lib.pipeline,'gather':lib.host_gather,'small':lib.small_gather}[self.kind]

    def _map_segment(self):
        fd=os.open(self._path(),os.O_RDWR)
        try:self._mm=mmap.mmap(fd,self.seg_bytes)
        finally:os.close(fd)
        self._cbuf=ct.c_char.from_buffer(self._mm)
        self.host_ptr=ct.addressof(self._cbuf)
        assert self.host_ptr%4096==0
        for i in (self.rank,self.rank+8) if self.kind=='small' else (self.rank,):
            ct.memset(self.host_ptr+_HEADER+i*self.slot_bytes,0,self.slot_bytes)
        if self.rank==2 and self.kind=='sum':
            ct.memset(self.host_ptr+_HEADER+8*self.slot_bytes,0,self.slot_bytes)

    def _alloc_seq(self):
        super()._alloc_seq()
        if self.kind=='sum':
            with torch.cuda.device(self.device):
                self.pipe=self.lib.create_pipe()
            if not self.pipe:raise RuntimeError('p102 stream allocation failed')
            if self.rank==2 and not self.gpu:
                self.crew=self.lib.cpu_start(self.host_ptr,self.slot_bytes,self.workers,-7,1)
                if not self.crew:raise RuntimeError('p102 pinned-host worker allocation failed')

    def apply(self,x,dst=None):
        assert self._registered and not self.disabled and x.device==self.device
        x=x.contiguous()
        if self.kind!='gather':x=self._aligned(x)
        size=x.numel()*x.element_size()
        assert 0<size<=self.slot_bytes
        y=(dst if dst is not None else torch.empty_like(x)) if self.kind=='sum' else torch.empty((8,)+x.shape,device=x.device,dtype=x.dtype)
        args=(x.data_ptr(),y.data_ptr(),self.dev_base,self.host_ptr,self.seq.data_ptr(),self.rank,
              size,self.slot_bytes,self.workers,torch.cuda.current_stream(self.device).cuda_stream)
        if self.kind=='sum':args+=(self.pipe,self.tile,self.gpu)
        rc=self.op(*args)
        if rc:raise RuntimeError(f'p102 {self.kind} CUDA failure {rc}')
        return y

    def close(self):
        try:
            if self.pipe:
                try:torch.cuda.synchronize(self.device)
                except Exception:pass
                if self.crew:
                    self.lib.cpu_release(self.crew)
                    self.crew=None
                self.lib.release_pipe(self.pipe)
                self.pipe=None
        finally:
            super().close()

class HostLink:
    def __init__(self,group,device):
        self.large=Staged(group,device,'sum',4096*10240)
        self.ag=Staged(group,device,'gather',4096*6400)
        self.ag_small=Staged(group,device,'small',65536)
        if any(t.disabled for t in (self.large,self.ag,self.ag_small)):
            raise RuntimeError('p102 TP8 collective initialization failed')

    def by_rows(self,x):
        assert x.dim()==2 and x.dtype==torch.bfloat16 and x.size(1)==3200
        x=x.contiguous()
        g=self.ag
        assert g._registered and not g.disabled and g.device==x.device
        count=x.shape[0]
        span=(count+7)//8
        valid=min(span,count-g.rank*span)
        y=torch.empty((8,valid,x.size(1)),dtype=x.dtype,device=x.device)
        rc=g.lib.gather_by_rows(x.data_ptr(),y.data_ptr(),g.dev_base,g.host_ptr,g.seq.data_ptr(),g.rank,
            count,x.size(1)*2,g.slot_bytes,torch.cuda.current_stream(x.device).cuda_stream)
        if rc:raise RuntimeError(f'p102 gate transpose {rc}')
        return y.transpose(0,1).reshape(valid,-1)

    def gather(self,x,dim):
        n=x.numel()*x.element_size()
        if not n or n>self.ag.slot_bytes or x.dim()==0 or not (0<=dim<x.dim()):
            return None
        # The small kernel uses aligned vector stores; use DMA for tails.
        use_small=n<=self.ag_small.slot_bytes and n%16==0 and x.data_ptr()%16==0
        binding=self.ag_small if use_small else self.ag
        z=binding.apply(x)
        return z.movedim(0,dim).reshape(x.shape[:dim]+(8*x.shape[dim],)+x.shape[dim+1:])

    def reduce(self,x):
        pending=getattr(_defer,"active",None)
        if pending is not None and x.shape==(pending[0],5120) and x.dtype==torch.bfloat16:
            assert pending[1] is None and not torch.cuda.is_current_stream_capturing()
            # Copy out of any reusable MoE scratch buffer. This is also a fresh
            # output for the functional PyTorch collective.
            y=x.contiguous().clone()
            pending[1]=self
            pending[2]=y
            return y
        return self.large.apply(x)

    def launch(self,x):
        if not hasattr(self,"ar_side"):
            self.ar_side=torch.cuda.Stream(device=x.device)
        work=self.ar_side
        main=torch.cuda.current_stream(x.device)
        work.wait_stream(main)
        y=torch.empty_like(x)
        with torch.cuda.stream(work):
            self.large.apply(x,y)
            done=work.record_event()
        return y,(done,x)

    def close(self):
        self.large.close()
        self.ag.close()
        self.ag_small.close()
