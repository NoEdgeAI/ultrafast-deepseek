"""Validation-only M2 / M3 graph support, selected before drafting.
A control ticket may limit the number of guesses. It cannot relax the
verification rule. Unticketed traffic retains the existing budget.
"""
import os,ctypes as c,hashlib,functools,logging,math
from pathlib import Path
import numpy as np
log=logging.getLogger('vllm.short23')
DIR=Path(__file__).resolve().parent
LABEL='_r18_internal_count23'
PIN={'libfirst23.so':'3bb3b2dc33ee251f9412fdfee1b0252af00644a1500d4ea1cc0925aad9503db2',
     'libcost23.so':'e5b5048732070213cff4f0177234b82c96f6ccd2b1fa05aacbae59efa18f445a',
     'libnarrow23.so':'f769ac9a755f6b223c6b23b0e70d8c29602ff5d98d9c0b7d27b4035ac02b1968'}
BUDGET=(8.483684,8.929495,9.448351,10.239172,10.900448)
# Marginal prices under test, not device measurements for the new widths.
PRICES={4:(1,.30),5:(1,.45),6:(1,.60),7:(1,.75),8:(1,.90),9:(1,1.05),10:(2,.6)}
COUNTS={1,2,3,*PRICES,*range(11,17)}
TABLE={2:((1,4,2,800,1100,810,0),(1,4,2,550,720,610,2)),
       3:((1,3,2,1066,1100,810,0),(1,3,2,733,720,610,2))}
class Config(c.Structure):
    _fields_=[(z,c.c_int)for z in ('policy','tiles','weight','pace','enter','exit','depth')]
def activated():
    return os.getenv('P102_NARROW23')=='trial'
@functools.lru_cache(maxsize=None)
def api(name):
    path=DIR/name
    if not path.is_file()or path.resolve()!=path or path.stat().st_uid!=os.getuid()or path.stat().st_mode&0o022:
        raise PermissionError('short graph payload')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PIN[name]:raise ValueError('invalid short graph kernel')
    return c.CDLL(str(path))
class Prices:
    def __init__(self):
        self.price={}
        for idx,(start,drop)in PRICES.items():
            values=(BUDGET[0]-2*drop,BUDGET[0]-drop,*BUDGET)
            self.price[idx]=(start,np.ascontiguousarray(values,np.float64))
        self.mod=api('libcost23.so');f=self.mod.reduce23
        f.argtypes=[c.c_void_p,c.c_void_p,c.c_void_p,c.c_double,c.c_int,c.c_int]
        f.restype=c.c_int;self.eval=f
    def choose(self,guide,code,cap,normal):
        if code<=3:return min(code,cap)
        if normal!=3:return normal
        start,array=self.price[code]
        k=self.eval(*guide.arg12,array.ctypes.data,.35,cap,start)
        if not start<=k<=3:raise RuntimeError('narrow choice outside range')
        return k
prices=None;action=0;counts=[0]*8;wires=None
def select(params):
    global action,prices,counts
    value=(getattr(params,'extra_args',None)or{}).get(LABEL,0)
    if type(value)is not int or (value and value not in COUNTS):raise ValueError('invalid short study id')
    if value and not activated():raise RuntimeError('shorter verification unavailable')
    if action:
        if wires is None:raise RuntimeError('missing compact graph')
        if wires.rank==0:log.info('p102 short23 prior=%d distribution=%s',action,counts[1:])
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed
        with gpu_sync_allowed():
            epoch=[int(wires.narrow[m][1][0].item())for m in (2,3)]
        if wires.rank==0:log.info('p102 short23 packet epochs=%s',epoch)
        if any(wires.error_flags()):raise RuntimeError('short reduction fault')
    if value and prices is None:prices=Prices()
    from . import p102_decision24 as _p24
    _p24.select(value)
    action=value;counts=[0]*8
def choose(guide,style,cap,standard):
    if not action or style!='marginal'or not guide.available or not 3<=cap<=7:return standard
    # The ordinary marginal calculation first synchronized the existing
    # pinned confidence vector. The same data are used on every rank.
    if action>=11:
        from vllm import p102_observe as _obs24
        if guide.policy24 is None:raise RuntimeError('missing preproposal rule')
        result=guide.policy24.resolve(guide,style,cap,standard,action,_obs24.decode_path=='audit')
    else:result=prices.choose(guide,action,cap,standard)
    if not 1<=result<=cap:raise RuntimeError('invalid shortened prefix')
    counts[result]+=1
    return result
def open_bus(bus):
    if not activated():return
    if os.environ.get('P102_ISOLATED_PEER_CHECK')or os.getenv('P102_REDUCE22')!='study':
        raise ValueError('incompatible short transport')
    assert bus.world_size==8
    from .p102_wave import Plan
    import torch
    bus.narrow={}
    for m in (2,3):
        # Separate native fallback and experimental tagged communication
        # windows. No counter or mailbox is shared with ordinary widths.
        n=10240*m
        assert n not in bus.staged
        bus.staged[n]=(bus.seg_bytes,torch.zeros(64,device=bus.device,dtype=torch.int32),Plan(8,0,3,4700,256,44,1))
        bus.seg_bytes+=2<<20
        bus.narrow[m]=(bus.seg_bytes,torch.zeros(128,device=bus.device,dtype=torch.int32))
        bus.seg_bytes+=4<<20
    bus.narrow_zero=torch.zeros(1,dtype=torch.int32,device=bus.device)
def buffers(bus):
    return [t[0]for t in getattr(bus,'narrow',{}).values()]
def init_bus(bus):
    global wires
    if not activated():return
    from .p102_look16 import WarmList
    from .p102_history18 import Pre
    lib=api('libnarrow23.so')
    assert lib.nr_room23()==bus.size22 and c.sizeof(Config)==28
    op=lib.narrow_step23;p=c.c_void_p;i=c.c_int
    op.argtypes=[p,p,p,p,p,i,i,p,i,c.POINTER(WarmList),i,i,p,c.POINTER(Pre),c.POINTER(Config)]
    op.restype=i
    bus.narrow_op=op;bus.narrow_seen=set()
    if wires is not None and wires is not bus:raise RuntimeError('multiple compact TP8 groups')
    wires=bus
def first(runner,rows):
    if rows not in (2,3)or not activated():return runner.gemm
    if not hasattr(runner,'narrow23'):
        import torch
        if torch.cuda.is_current_stream_capturing():raise RuntimeError('short MoE not checked in warm-up')
        lib=api('libfirst23.so')
        if lib.prepare23():raise RuntimeError('short projection shared-memory attribute')
        runner.narrow23=lib.first23
        runner.narrow23.restype=c.c_int;runner.narrow23.argtypes=runner.gemm.argtypes
    return runner.narrow23
def reduce(ctx,x,shared,out,bus,entry,k,clock):
    import torch
    from .p102_look16 import WarmList
    if not activated()or not hasattr(bus,'narrow')or x.dtype!=torch.bfloat16:return None
    if k not in (0,6)or out.numel()not in (2*5120,3*5120):return None
    assert bus is wires and out.dtype==x.dtype
    m=out.numel()//5120
    assert out.is_contiguous()and x.is_contiguous()and x.device==out.device==bus.device
    if k:
        assert shared is not None and shared.is_contiguous()and shared.numel()==out.numel()and shared.dtype==x.dtype and x.numel()==6*out.numel()
    else:assert shared is None and x.numel()==out.numel()
    offset,seq=bus.narrow[m]
    book=WarmList();mode=7;blocks=0;active=bus.narrow_zero
    recipe=Config(*TABLE[m][int(bool(k))])
    capture=torch.cuda.is_current_stream_capturing()
    if ctx is not None and capture and clock.track and clock.width==m and clock.section==int(k==6):
        from vllm.forward_context import get_forward_context
        if get_forward_context().additional_kwargs.get('p102_decoder_capture'):
            key=(clock.layer16,clock.section,4)
            if key in ctx.table:
                t,mode,blocks=ctx.table[key]
                assert all(v.data_ptr()==p and v.numel()*v.element_size()==a for v,p,a in ctx.guard[key])
                book=WarmList.from_buffer_copy(t)
                if book.pad:
                    book.count-=book.pad;book.pad=0
                assert book.count>0 and 1<=blocks<=256
                active=ctx.second if k else ctx.flag
            record=(clock.layer16,k,m)
            if record not in bus.narrow_seen:
                bus.narrow_seen.add(record)
                if bus.rank==0 and len(bus.narrow_seen)in (1,40,80,120,160):log.info('p102 short23 captures=%d',len(bus.narrow_seen))
    ret=bus.narrow_op(x.data_ptr(),shared.data_ptr()if k else None,out.data_ptr(),bus.dev_base+offset,seq.data_ptr(),
            bus.rank,10240*m,torch.cuda.current_stream(bus.device).cuda_stream,k,c.byref(book),mode,blocks,active.data_ptr(),None,c.byref(recipe))
    if ret:raise RuntimeError('short reduction error '+str(ret))
    return True

