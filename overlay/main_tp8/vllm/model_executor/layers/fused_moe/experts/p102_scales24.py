"""Resident, reversible storage for R18's physical Marlin scale planes.
Only the exact {0,113..127} byte set is representable. Check the entire
plane, then compare all direct short-graph outputs to unmodified dispatch.
Both CED and all other original Marlin calls get full E8M0 buffers.
"""
from pathlib import Path
import ctypes as c,hashlib,os,stat
import torch
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.torch_utils import direct_register_custom_op
log=init_logger('vllm.scales24')
FULL=((384,160,640),(384,10,5120))
THIN=((384,160,320),(384,10,2560))
TYPE=torch.float8_e8m0fnu
class Codec:
    def __init__(self,device):
        path=Path(__file__).with_name('libattach24.so')
        m=path.lstat()
        if path.resolve()!=path or not stat.S_ISREG(m.st_mode)or m.st_nlink!=1 or m.st_uid!=os.getuid()or m.st_mode&0o022:
            raise RuntimeError('wrong scale decoder file')
        if hashlib.sha256(path.read_bytes()).hexdigest()!='aec4010747404ed7f03d953a7298bf7517ca773bdf44bfc3b3c9d6d7d740d464':
            raise RuntimeError('unrecognized scale decoder build')
        self.device=device
        self.lib=c.CDLL(str(path))
        self.codec=self.lib.nibble24
        p=c.c_void_p;i=c.c_int
        self.codec.argtypes=[p,p,p,i,i,p]
        self.codec.restype=i
        self.short=self.lib.live24
        self.short.argtypes=[p]*10+[i]*5+[p];self.short.restype=i
        if self.lib.prepare24():raise RuntimeError('shared-memory preparation failed')
        self.ready={};self.cases=0;self.packed=0;self.observed=set();self.fallback=0
    def plane(self,x):
        if x.dtype!=TYPE or tuple(x.shape)not in FULL or x.device!=self.device or not x.is_contiguous()or x.data_ptr()%16!=0:
            raise ValueError('unexpected scale plane')
        v=THIN[FULL.index(tuple(x.shape))]
        z=torch.empty(v,device=x.device,dtype=torch.uint8)
        bad=torch.zeros(1,device=x.device,dtype=torch.int32)
        status=self.codec(x.data_ptr(),z.data_ptr(),bad.data_ptr(),x.nbytes,1,torch.cuda.current_stream(x.device).cuda_stream)
        if status or bad.item():raise ValueError('unrepresentable E8M0 values')
        rec=recover(z)
        if not torch.equal(x.view(torch.uint8),rec.view(torch.uint8)):
            raise ValueError('lossless plane mismatch')
        return z
from functools import lru_cache
@lru_cache(maxsize=1)
def _trial26():
    if os.environ.get('P102_PEER_LAYOUT26')!='both-tested':return False
    if os.environ.get('P102_ISOLATED_PEER_CHECK')!='allocated-windows':return False
    if os.environ.get('P102_COLUMN22')or os.environ.get('P102_EXTRA26'):return False
    if os.environ.get('P102_REDUCE22')!='study':return False
    return ('p102_vmm_trial=22'in Path('/proc/cmdline').read_text().split()
        and Path('/sys/module/nvidia/version').read_text().strip()=='580.173.02')
def mode():
    v=os.getenv('P102_SCALE24','')
    if v and (v not in ('up','both')or (os.getenv('P102_ISOLATED_PEER_CHECK')and not(v=='both'and _trial26()))):
        raise ValueError('incompatible scale test')
    return v
control=None
def fake(z:torch.Tensor)->torch.Tensor:
    return z.new_empty((z.shape[0],z.shape[1],z.shape[2]*2),dtype=TYPE)
def recover(z:torch.Tensor)->torch.Tensor:
    if control is None or tuple(z.shape)not in THIN or z.device!=control.device or z.dtype!=torch.uint8 or not z.is_contiguous()or z.data_ptr()%16:
        raise RuntimeError('unexpected compressed scales')
    r=fake(z)
    if control.codec(z.data_ptr(),r.data_ptr(),None,r.nbytes,0,torch.cuda.current_stream(z.device).cuda_stream):
        raise RuntimeError('scale conversion failed')
    return r
direct_register_custom_op('p102_scale_restore24',op_func=recover,fake_impl=fake)
def maybe_restore(a:torch.Tensor,side:int):
    if a.dtype==torch.uint8 and a.ndim==3 and a.shape[0]==384:
        if (side==0 and a.shape[1]==160 and a.shape[2]==320)or(side==1 and a.shape[1]==10 and a.shape[2]==2560):
            return torch.ops.vllm.p102_scale_restore24(a)
    return a
def attach(w1,w2,s1,s2):
    global control
    config=mode()
    if not config or w1.shape!=(384,320,1280)or w2.shape!=(384,20,10240):return s1,s2
    from . import p102_compact as core
    renderer=core.state;key=(w1.data_ptr(),w2.data_ptr())
    if not renderer or key not in renderer.ready:raise RuntimeError('unverified short layout')
    if control is None:control=Codec(w1.device)
    if w1.device!=control.device or key in control.ready:raise RuntimeError('unexpected scale attachment')
    with gpu_sync_allowed(),torch.inference_mode():
        first=control.plane(s1);last=control.plane(s2)if config=='both'else s2
        entry=(first.data_ptr(),last.data_ptr())
        control.ready[key]=entry
        generator=torch.Generator(device=w1.device);generator.manual_seed(115910+len(control.ready)*98135)
        for k in range(core._MIN23,9):
            x=torch.randn((k,5120),device=w1.device,dtype=torch.bfloat16,generator=generator)
            v=torch.rand((k,6),device=w1.device,dtype=torch.float32,generator=generator)
            ids=torch.rand((k,384),device=w1.device,generator=generator,dtype=torch.float32).topk(6,dim=1).indices.int()
            a=renderer.smoke(x,w1,w2,s1,s2,v,ids)
            b=renderer.smoke(x,w1,w2,first,last,v,ids)
            if not torch.equal(a.view(torch.int16),b.view(torch.int16)):raise RuntimeError('compressed SM89 projection disagrees')
            control.cases+=1
        control.packed+=s1.nbytes+s2.nbytes-first.nbytes-last.nbytes
        if len(control.ready)in (1,40):
            log.info('p102 scales24 attached=%d saved=%d checks=%d mode=%s',len(control.ready),control.packed,control.cases,config)
    return first,last
def pick(w1,w2,s1,s2,m,normal,second,side):
    if s1.dtype!=torch.uint8:
        if s1.dtype!=TYPE or s2.dtype!=TYPE or tuple(s1.shape)!=FULL[0]or tuple(s2.shape)!=FULL[1]:
            raise ValueError('unknown compact scale format')
        return normal,side,second,1
    if control is None or w1.device!=control.device or not 2<=m<=8:
        raise RuntimeError('wrong scale execution device')
    entry=control.ready.get((w1.data_ptr(),w2.data_ptr()))
    if entry!=(s1.data_ptr(),s2.data_ptr())or tuple(s1.shape)!=THIN[0] or not s1.is_contiguous():
        raise RuntimeError('invalid first scale plane')
    if s2.dtype==torch.uint8:
        if tuple(s2.shape)!=THIN[1] or not s2.is_contiguous()or mode()!='both':
            raise RuntimeError('invalid second scale plane')
        last=control.short;last_mode=21
    else:
        if tuple(s2.shape)!=FULL[1]or s2.dtype!=TYPE or mode()!='up':
            raise RuntimeError('unknown second plane')
        last=second;last_mode=1
    if torch.cuda.is_current_stream_capturing():control.observed.add((w1.data_ptr(),m))
    return control.short,25,last,last_mode

