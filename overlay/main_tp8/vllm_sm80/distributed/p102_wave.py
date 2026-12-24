"""Width-specific GPU reductions, enabled only by an eight-rank validation."""
import ctypes as c,os,json
from pathlib import Path
import torch
from .host_shm_all_reduce import HostShmAllreduce
from vllm.logger import init_logger
log=init_logger(__name__)
class Plan(c.Structure):
    _fields_=[(name,c.c_int)for name in ('nr','nw','send','recv','threads','algorithm','tuning')]

def load(file):
    if not file or not Path(file).is_file():return {}
    d=json.loads(Path(file).read_text())
    assert d['world']==8 and d['tested'] and d['version']==1
    plans={}
    for m,it in d['guarded'].items():
        op=Plan(*it)
        assert (op.nr==8 and op.nw==0 and op.send in (0,1) and op.recv in (1,2,4)
                and op.threads in (512,1024) and 1<=op.algorithm<=3 and op.tuning==0)
        assert int(m) in (4,5,6,7,8)
        plans[int(m)*10240]=op
    return plans

class Hybrid(HostShmAllreduce):
    def _setup(self):
        conf=os.getenv('P102_WAVE_TABLE')
        self.fast=load(conf)
        self.extra=self.seg_bytes
        if self.fast:
            self.seg_bytes+=2*1024*1024
            self.wave_seq=torch.zeros(64,dtype=torch.int32,device=self.device)
            lib=c.CDLL(str(Path(__file__).with_name('libwave.so')))
            self.wave=lib.wave_run
            self.wave.argtypes=[c.c_void_p]*5+[c.c_int]*2+[c.c_void_p,Plan]
            self.wave.restype=c.c_int
            assert lib.wave_size()<=2*1024*1024
            self.input_offset=lib.wave_input()
            self.output_offset=lib.wave_output()
            self.fault_offset=lib.wave_fault()
            log.info('p102: reduced-barrier GPU verification rows %s',[i//10240 for i in self.fast])
        return super()._setup()

    def _map_segment(self):
        super()._map_segment()
        if self.fast:
            host=self.host_ptr+self.extra
            c.memset(host+self.input_offset+self.rank*131072,0,131072)
            if self.rank==2:
                c.memset(host,0,self.input_offset)
                c.memset(host+self.output_offset,0,131072)

    def error_flags(self):
        v=super().error_flags()
        if self.fast and v:
            for r in range(8):
                p=self.extra+self.fault_offset+128*r
                v[r]|=int.from_bytes(self._mm[p:p+8],'little')
        return v

    def host_all_reduce(self,inp):
        size=inp.numel()*inp.element_size()
        plan=self.fast.get(size)
        if plan is None or inp.dtype!=torch.bfloat16:
            return super().host_all_reduce(inp)
        inp=inp.contiguous()
        src=self._aligned(inp)
        result=torch.empty_like(inp)
        rc=self.wave(src.data_ptr(),result.data_ptr(),self.dev_base+self.extra,
                     self.host_ptr+self.extra,self.wave_seq.data_ptr(),self.rank,size,
                     torch.cuda.current_stream(inp.device).cuda_stream,plan)
        if rc:raise RuntimeError(f'GPU reduction failed with CUDA status {rc}')
        self.calls+=1
        if self.calls%self.check_every==0:self._check_error_flags()
        return result
