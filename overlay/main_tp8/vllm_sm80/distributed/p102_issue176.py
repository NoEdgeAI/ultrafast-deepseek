"""Graph-only attention projection and TP8 host reduction. The partial
projection is immediately consumed by a single row-parallel reduction.
Every other width, tensor, and the regular graph keep their original path.
A pending capture or a mismatch in any expected binding aborts capture."""
import ctypes as c,os,hashlib
from pathlib import Path
import torch
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
log=init_logger('vllm.attention176')
WIDTHS=(4,5,6)
SHA='8a274eac8877493fff81012f168c9069d90a178e805fd0b3b181b97457bc48a6'
state=None
def reserve(bus):
    if getattr(bus,'regions176',None)or os.getenv('P102_ISOLATED_PEER_CHECK')or bus.size22*2>=4<<20:
        raise RuntimeError('invalid host layout')
    bus.regions176={}
    for m in WIDTHS:
        off=bus.seg_bytes
        bus.regions176[m]=off
        bus.seg_bytes=off+(4<<20)
def buffers(bus):return list(getattr(bus,'regions176',{}).values())
class Work:
    def __init__(self,bus):
        p=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/latency22/libfused192.so')
        if (p.resolve()!=p or not p.is_file()or p.stat().st_uid!=os.getuid()or
            p.stat().st_mode&0o022 or p.stat().st_nlink!=1 or hashlib.sha256(p.read_bytes()).hexdigest()!=SHA):
            raise RuntimeError('unverified attention projection')
        if bus.device22 is not None or bus.world_size!=8 or set(bus.regions176)!=set(WIDTHS):
            raise ValueError('unexpected TP8 topology')
        self.lib=c.CDLL(str(p))
        if self.lib.room176()!=bus.size22:raise RuntimeError('invalid exchange region')
        self.op=self.lib.forecast176
        self.op.argtypes=[c.c_void_p]*10+[c.c_int]*3+[c.c_void_p]
        self.op.restype=c.c_int
        self.slot={};self.bus=bus;self.pending=None;self.used=set();self.last=None
        for m,off in bus.regions176.items():
            base=bus.dev_base+off
            if base%128 or off+2*bus.size22>bus.seg_bytes:raise ValueError('attention base alignment')
            epoch=torch.zeros(16,dtype=torch.int64,device=bus.device)
            arrivals=torch.zeros(16,dtype=torch.int32,device=bus.device)
            self.slot[m]=(base,epoch,arrivals)
        live=buffers(bus)
        if len(set(live))!=len(live)or any(abs(u-v)<(4<<20)for u in live for v in live if u!=v):
            raise RuntimeError('exchange overlap')
def init(bus):
    global state
    if state is not None:raise ValueError('attention path already installed')
    state=Work(bus)
def register(table,roots):
    if hasattr(table,'bound176'):raise RuntimeError('duplicate attention registry')
    params={}
    for i,layer in roots.items():
        o=layer.attn.wo_b
        key=(o.weight.data_ptr(),o.weight_scale.data_ptr())
        if (key in params or key[0]%16 or key[1]%16 or o.weight.shape!=(1024,5120)
            or o.weight_scale.shape!=(5120,32) or o.weight.dtype!=torch.float8_e4m3fn
            or o.weight_scale.dtype!=torch.uint8 or getattr(o,'_p102_split',None)!=8):
            raise RuntimeError('unverified attention matrices')
        params[key]=i
    if set(params.values())!=set(range(40)):raise ValueError('incomplete attention registry')
    table.bound176=params
def begin():
    if state is None or state.pending is not None or state.used:raise RuntimeError('overlapping attention capture')
def end(m):
    if state.pending is not None or state.used!=(set(range(40))if m in WIDTHS else set()):
        raise RuntimeError(('incomplete projected reductions',m,len(state.used)))
    if state.used:log.info('p102 launch176 captured m=%d projection=%d',m,len(state.used))
    state.used.clear()
def post(x,w,s,y,opt,m):
    if m not in WIDTHS or opt!=58:return False
    from vllm import p102_exec119 as gate
    if not gate.active():return False
    from vllm import p102_clock as t
    from . import p102_look16 as registry
    owner=registry.state
    branch=owner.bound176.get((w.data_ptr(),s.data_ptr()))
    if branch is None:return False
    if (not torch.cuda.is_current_stream_capturing()or state is None or state.pending is not None
        or not t.track or t.width!=m or branch!=t.layer16 or t.section!=0 or branch in state.used
        or (branch,0,m)not in owner.table or x.shape!=(m,1024) or y.shape!=(m,5120)
        or x.dtype!=torch.bfloat16 or y.dtype!=torch.bfloat16 or not x.is_contiguous()
        or not y.is_contiguous()or x.data_ptr()%8 or y.data_ptr()%8 or x.device!=owner.device):
        raise RuntimeError('mismatched attention producer')
    state.pending=(x,w,s,y,(branch,0,m),torch.cuda.current_stream(x.device).cuda_stream)
    return True
def dispatch(ctx,bus,args,key,pre):
    if state is None or state.pending is None:return None
    x,w,s,y,expected,stream=state.pending
    i,side,m=key
    tab,kind,_=ctx.table[key]
    if (not torch.cuda.is_current_stream_capturing()or key!=expected or state.bus is not bus
        or args[0]!=y.data_ptr()or args[1] is not None or not args[2]or args[2]==args[0]
        or args[5]!=bus.rank or args[6]!=m*10240 or args[7]!=stream or args[9]!=0
        or args[11]!=kind or kind!=7 or args[12]!=128 or args[13]!=ctx.flag.data_ptr()
        or tab.count-tab.pad!=5 or not 0<=tab.pad<=3 or side or not pre or
        pre.want!=5 or pre.down!=5 or not pre.order or not pre.enabled):
        raise RuntimeError('mismatched attention consumer')
    base,epoch,issued=state.slot[m]
    if base!=bus.dev_base+bus.regions176[m]:raise RuntimeError('attention buffer binding')
    rc=state.op(x.data_ptr(),w.data_ptr(),s.data_ptr(),y.data_ptr(),args[2],base,
          epoch.data_ptr(),issued.data_ptr(),c.byref(tab),c.byref(pre),bus.rank,m,args[12],stream)
    if rc:raise RuntimeError(('attention fusion',rc))
    state.pending=None;state.used.add(i)
    return 0
def report():
    if state is None:return
    if state.pending is not None or state.used:raise RuntimeError('unfinished attention dispatch')
    with gpu_sync_allowed():
        counters=[]
        for m,(_,epoch,issued)in sorted(state.slot.items()):
            a=epoch.tolist();b=issued.tolist()
            if (len(set(a[:m]))!=1 or any(a[m:])or any(b[1:])or ((b[0]-160*a[0])&0xffffffff)):
                raise RuntimeError('attention barrier inconsistency')
            counters.append(a[0])
    if state.bus.rank==0 and counters!=state.last:
        log.info('p102 launch176 verified reductions=%s',counters)
        state.last=counters

