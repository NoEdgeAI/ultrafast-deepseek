"""p102 staged FP32 sum and exact all-gather. No network, one TP8 group per host."""
import threading
_defer=threading.local()
import ctypes as ct
import mmap
import os
from pathlib import Path

import torch
from . import p102_joint350 as joint350, p102_rows380 as rows380
from .host_shm_all_reduce import HostShmAllreduce, HEADER_BYTES

V, I = ct.c_void_p, ct.c_int
_COMMON = [V,V,V,V,V,I,I,I,I,V]
_HEADER = 16384
_gather_flags=[]
def select20(params):
    if not _gather_flags:return
    ext=getattr(params,'extra_args',None)or{}
    v=ext.get('p102_gather20')
    if v is None:v=int(os.path.isfile(os.environ.get('P102_GATHER_PLAN','')))
    if type(v)is not int or v!=1 or 'p102_lab' in ext:v=0
    for t in _gather_flags:t.fill_(v)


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
        self._p102_word_offset=0
        if self.kind=='small'and os.getenv('P102_WORD15')=='1':
            assert self.seg_bytes>=_HEADER+16*self.slot_bytes and self.seg_bytes%128==0
            self._p102_word_offset=self.seg_bytes
            self.seg_bytes+=4096
        return super()._setup()

    def _load(self):
        super()._load()
        joint350.prepare(self)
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
        if self._p102_word_offset and self.rank==2:
            ct.memset(self.host_ptr+self._p102_word_offset,0,4096)
        rows380.reserve(self,HEADER_BYTES)
        if self.kind=='sum':
            joint350.map_output(self,self.host_ptr+_HEADER+8*self.slot_bytes)

    def _alloc_seq(self):
        super()._alloc_seq()
        self._trial20=None
        if self.kind=='small' and os.environ.get('P102_GATHER_PLAN'):
            self._link20=ct.CDLL(str(Path(__file__).with_name('libgather20.so')))
            fn=self._link20.small_gather20
            fn.argtypes=_COMMON+[V]
            fn.restype=I
            gate=torch.zeros(1,device=self.device,dtype=torch.int32)
            self._trial20=(fn,gate.data_ptr())
            _gather_flags.append(gate)
        if self._p102_word_offset:
            self._p102_word_count=torch.zeros(1,dtype=torch.int32,device=self.device)
        if self.kind=='sum':
            with torch.cuda.device(self.device):
                self.pipe=self.lib.create_pipe()
            if not self.pipe:raise RuntimeError('p102 stream allocation failed')
            joint350.allocate(self)

    def apply(self,x,dst=None):
        if self.kind=='sum':joint350.flush(self)
        assert self._registered and not self.disabled and x.device==self.device
        x=x.contiguous()
        if self.kind!='gather':x=self._aligned(x)
        size=x.numel()*x.element_size()
        assert 0<size<=self.slot_bytes
        if self.kind=='sum' and size>131072:
            from vllm import p102_status462 as status462
            status462.submit(self,size)
        y=(dst if dst is not None else torch.empty_like(x)) if self.kind=='sum' else torch.empty((8,)+x.shape,device=x.device,dtype=x.dtype)
        args=(x.data_ptr(),y.data_ptr(),self.dev_base,self.host_ptr,self.seq.data_ptr(),self.rank,
              size,self.slot_bytes,self.workers,torch.cuda.current_stream(self.device).cuda_stream)
        if self.kind=='sum':args+=(self.pipe,self.tile,self.gpu)
        from vllm import p102_observe as obs
        if self.kind=='sum' and obs.current is not None:obs.inspect191('fragment',x)
        timing=obs.current.link_start(size,self.kind) if obs.current is not None and obs.current.linked else None
        from . import p102_lane22 as _tiny22
        rc=_tiny22.packet(self,args)if self.kind=='small'else None
        if rc is not None:pass
        elif self._trial20 is not None:
            fn20,ptr20=self._trial20
            rc=fn20(*args,ptr20)
        else:
            rc=self.op(*args)
        if timing is not None:timing.record()
        if rc:raise RuntimeError(f'p102 {self.kind} CUDA failure {rc}')
        return y

    def close(self):
        try:
            if self.pipe:
                try:torch.cuda.synchronize(self.device)
                except Exception:pass
                joint350.close(self)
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
        from vllm import p102_status462 as status462
        status462.attach(self.large)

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
            y=torch.empty_like(x) if rows380.bypass(pending) else x.contiguous().clone()
            pending[1]=self
            pending[2]=y
            return y
        return self.large.apply(x)

    def launch(self,x,paired=False):
        main=torch.cuda.current_stream(x.device)
        work=getattr(self,"ar_side",None)
        if work is None or work.cuda_stream==main.cuda_stream:
            for attempt in range(4):
                proposal=torch.cuda.Stream(device=x.device)
                if proposal.device==x.device and proposal.cuda_stream!=main.cuda_stream:
                    work=proposal
                    break
            else:
                # Correct synchronous fallback for a runtime without two
                # distinct streams. The caller still receives a completion event.
                work=main
            self.ar_side=work
            if not hasattr(self,"_announced154"):
                from vllm.logger import init_logger
                init_logger("vllm.p102link").info("p102 dma154 independent=%d candidate=%d",int(main.cuda_stream!=work.cuda_stream),attempt+1)
                self._announced154=True
        # If main was the previous lane, this event joins that lane too.
        work.wait_stream(main)
        y=torch.empty_like(x)
        with torch.cuda.stream(work):
            done=joint350.combine(self.large,x,y,work,main) if paired else None
            if done is None:
                self.large.apply(x,y)
                done=work.record_event()
        return y,(done,x)

    def close(self):
        self.large.close()
        self.ag.close()
        self.ag_small.close()
