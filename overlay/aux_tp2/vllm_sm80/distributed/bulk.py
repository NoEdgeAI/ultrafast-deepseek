"""8-rank FP32 reduction for contiguous BF16 prefill rows on this server."""
import ctypes as C
import mmap
from pathlib import Path
import torch
from .host_shm_all_reduce import HostShmAllreduce,HEADER_BYTES
P=C.c_void_p
I=C.c_int

class BulkReduction(HostShmAllreduce):
    def _setup(self):
        assert self.world_size == 8
        self.seg_bytes=HEADER_BYTES+9*self.slot_bytes
        return super()._setup()

    def _load(self):
        super()._load()
        self.lib=C.CDLL(str(Path(__file__).with_name('libbulk.so')))
        self.launch=self.lib.large_ar
        self.launch.argtypes=[P,P,P,P,P,I,I,I,I,P]
        self.launch.restype=I

    def _map_segment(self):
        # Producer first-touch places each DMA source on its local NUMA node.
        import os
        fd=os.open(self._path(),os.O_RDWR)
        try:self._mm=mmap.mmap(fd,self.seg_bytes)
        finally:os.close(fd)
        self._cbuf=C.c_char.from_buffer(self._mm)
        self.host_ptr=C.addressof(self._cbuf)
        assert self.host_ptr%4096==0
        C.memset(self.host_ptr+4096+self.rank*self.slot_bytes,0,self.slot_bytes)
        if self.rank==2:C.memset(self.host_ptr+4096+8*self.slot_bytes,0,self.slot_bytes)

    def host_all_reduce(self,inp):
        assert not self.disabled and self._registered and inp.device==self.device
        assert 0<inp.numel()*2<=self.slot_bytes and inp.dtype==torch.bfloat16
        x=self._aligned(inp.contiguous())
        y=torch.empty_like(x)
        rc=self.launch(x.data_ptr(),y.data_ptr(),self.dev_base,self.host_ptr,self.seq.data_ptr(),
                       self.rank,x.numel()*2,self.slot_bytes,8,torch.cuda.current_stream(self.device).cuda_stream)
        if rc:raise RuntimeError(f'p102 host reduction launch failed with CUDA status {rc}')
        return y
