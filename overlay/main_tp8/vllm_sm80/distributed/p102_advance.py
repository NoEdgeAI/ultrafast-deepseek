"""Per-width private mailboxes for a qualified pipelined TP8 collective.
A launch must never share completion counters with a different stripe count.
Larger messages are not eligible. All choices are read once before capture.
"""
import ctypes as c,os,json
from pathlib import Path
import torch
from vllm import p102_clock as clock
from vllm.logger import init_logger
from .p102_bus import Hybrid as Existing
from .p102_wave import Plan

logger=init_logger(__name__)
def verified(filename):
    if not filename or not Path(filename).is_file():return {}
    raw=json.loads(Path(filename).read_text())
    assert raw['version']==3 and raw['world']==8
    result={}
    for m,q in raw['accepted'].items():
        assert int(m)in range(4,9)
        n,w,count,lag,t,kind,mult=q
        assert n==8 and w==0 and count in (2,3,4,6,8)and mult in (1,2)and t in (256,512)
        assert kind in (40,41,42,44)
        assert lag in ((4700,8100) if kind==44 else (1,2))
        candidates=[v for v in raw['measurements'][m]if v['plan']==q]
        assert len(candidates)==1 and candidates[0]['accepted']
        assert max(candidates[0]['ratio'])<=.952
        result[10240*int(m)]=Plan(*q)
    return result
class Hybrid(Existing):
    def _setup(self):
        self.staged={}
        qualified=verified(os.getenv('P102_PIPE_PLAN'))
        if qualified:
            assert self.world_size==8
            self.txlib=c.CDLL(str(Path(__file__).with_name('libpipe8.so')))
            self.tx=self.txlib.advance
            self.tx.argtypes=[c.c_void_p]*5+[c.c_int]*2+[c.c_void_p,Plan,c.c_void_p]
            self.tx.restype=c.c_int
            self.tx_in=self.txlib.wave_input()
            self.tx_out=self.txlib.wave_output()
            self.tx_fault=self.txlib.wave_fault()
            assert 0<self.txlib.wave_size()<=2*1024*1024
            for k,plan in sorted(qualified.items()):
                self.staged[k]=(self.seg_bytes,torch.zeros(64,dtype=torch.int32,device=self.device),plan)
                self.seg_bytes+=2*1024*1024
        from . import p102_lane22
        p102_lane22.reserve(self)
        from . import p102_small23 as _short23
        _short23.open_bus(self)
        ok=super()._setup()
        if ok:p102_lane22.ready(self)
        if ok and self.staged:
            logger.info('p102: private pipeline widths %s',[v//10240 for v in self.staged])
        return ok
    def _map_segment(self):
        super()._map_segment()
        from . import p102_lane22
        p102_lane22.map_extra(self)
        for offset,_,_ in self.staged.values():
            addr=self.host_ptr+offset
            c.memset(addr+self.tx_in+self.rank*131072,0,131072)
            if self.rank==2:
                c.memset(addr,0,self.tx_in)
                c.memset(addr+self.tx_out,0,131072)
    def error_flags(self):
        err=super().error_flags()
        if err:
            for offset,_,_ in self.staged.values():
                for r in range(8):
                    k=offset+self.tx_fault+r*128
                    err[r]|=int.from_bytes(self._mm[k:k+8],'little')
        from . import p102_lane22
        return p102_lane22.inspect(self,err)
    def host_all_reduce(self,inp):
        size=inp.numel()*inp.element_size()
        if size not in self.staged or inp.dtype!=torch.bfloat16:
            return super().host_all_reduce(inp)
        off,seq,plan=self.staged[size]
        active=clock.track
        if active:clock.arstart('staged'+str(plan.algorithm),size//10240)
        src=self._aligned(inp.contiguous())
        out=torch.empty_like(src)
        from . import p102_look16
        rc=0
        if not p102_look16.issue(src,None,out,self,self.staged[size],0):
            from . import p102_lane22 as _channel22
            rc=_channel22.draft_reduce(self,src,out,size)
            if rc is None:rc=self.tx(src.data_ptr(),out.data_ptr(),self.dev_base+off,self.host_ptr+off,
                   seq.data_ptr(),self.rank,size,torch.cuda.current_stream(inp.device).cuda_stream,plan,None)
        if rc:raise RuntimeError(f'Pipeline status {rc}')
        if active:clock.arend()
        self.calls+=1
        if self.calls%self.check_every==0:self._check_error_flags()
        return out

