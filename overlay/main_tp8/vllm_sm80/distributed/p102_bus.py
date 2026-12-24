"""Measured, guarded small-message operations. Larger and untested shapes
keep the previous transport. No algorithm changes after CUDA graph capture.
"""
import ctypes as c,json,os
from pathlib import Path
from .p102_wave import Hybrid as Old,Plan,log
import torch
from vllm import p102_clock as clock

def new_plans(file):
    if not file or not Path(file).is_file():return {}
    config=json.loads(Path(file).read_text())
    assert config['world']==8 and config['tested']and config['version']==2
    result={}
    for m,values in config['guarded'].items():
        assert int(m)in range(4,9)and len(values)==7
        n,w,tx,rx,t,z,v=values
        if z in (1,2,3):continue
        assert n==8 and 1<=v<=2 and t in (512,1024) and w==0
        if z in (12,13):assert tx==0 and rx==1
        elif z in (21,22,23):assert tx in (0,4,24) and rx==24
        elif z in (30,31,32,33):assert tx==rx and tx in (8,32)
        else:raise ValueError(z)
        proof=[item for item in config['evidence'][m]if item['plan']==values]
        assert len(proof)==1 and proof[0]['accepted']and max(proof[0]['ratios'])<=.964
        result[int(m)*10240]=Plan(*values)
    return result

class Hybrid(Old):
    def _setup(self):
        self.bus={}
        requested=new_plans(os.getenv('P102_BUS_TABLE'))
        ok=super()._setup()
        if not (ok and self.fast and requested):return ok
        lib=c.CDLL(str(Path(__file__).with_name('libpacked_ar.so')))
        for key,d in requested.items():
            name='lossless_ar'if d.algorithm>=30 else 'striped' if d.algorithm>=20 else 'fabric'
            f=getattr(lib,name)
            f.argtypes=[c.c_void_p]*5+[c.c_int]*2+[c.c_void_p,Plan,c.c_void_p]
            f.restype=c.c_int
            self.bus[key]=(f,d)
        log.info("p102: verified small-message plans %s",{size//10240:x[1].algorithm for size,x in self.bus.items()})
        self.buslib=lib
        return ok
    def host_all_reduce(self,inp):
        size=inp.numel()*inp.element_size()
        if clock.track:
            kind=('bus%d'%self.bus[size][1].algorithm if size in self.bus else
                  'wave%d'%self.fast[size].algorithm if size in self.fast else 'stock')
            clock.arstart(kind,size//10240)
            try:return self._reduce(inp)
            finally:clock.arend()
        return self._reduce(inp)
    def _reduce(self,inp):
        size=inp.numel()*inp.element_size()
        if size not in self.bus or inp.dtype!=torch.bfloat16:return super().host_all_reduce(inp)
        f,op=self.bus[size]
        src=self._aligned(inp.contiguous())
        result=torch.empty_like(src)
        rc=f(src.data_ptr(),result.data_ptr(),self.dev_base+self.extra,self.host_ptr+self.extra,
             self.wave_seq.data_ptr(),self.rank,size,torch.cuda.current_stream(inp.device).cuda_stream,op,None)
        if rc:raise RuntimeError(f'Bus status {rc}')
        self.calls+=1
        if self.calls%self.check_every==0:self._check_error_flags()
        return result
