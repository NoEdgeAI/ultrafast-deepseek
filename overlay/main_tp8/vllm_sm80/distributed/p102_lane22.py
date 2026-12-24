"""Per-request study toggle for the validated R18 decode graph only.
All widths own separate counters, tag buffers and guard words. In normal
operation only the original release path is selected.
"""
import ctypes as c,os,json,hashlib
from pathlib import Path
import torch
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
log=init_logger('vllm.p102_lane22')
class Control(c.Structure):
    _fields_=[('host',c.c_void_p),('epoch',c.c_void_p),('enabled',c.c_void_p),('peers',c.c_void_p*8),
       ('peerSequence',c.c_void_p),('peer_style',c.c_int),('peer_tiles',c.c_int),('peer_pace',c.c_int),('peer_weight',c.c_int)]
ROOT=Path(__file__).resolve().parent
RESERVE=4*1024*1024
from . import p102_columns22 as column22,p102_small23 as _small23
from . import p102_issue176 as attention176
def features():
    return os.getenv('P102_REDUCE22')=='study'
def reserve(bus):
    bus.extra22={}
    if not features()or not bus.staged:return
    if bus.world_size!=8 or set(bus.staged)!={10240*m for m in range(4,9)}:raise RuntimeError('expected R18 layout')
    peer=os.getenv('P102_ISOLATED_PEER_CHECK')=='allocated-windows'
    if peer:
        if ('p102_vmm_trial=22'not in Path('/proc/cmdline').read_text().split()
            or Path('/sys/module/nvidia/version').read_text().strip()!='580.173.02'):
            raise RuntimeError('no temporary window')
        mod=ROOT/'libwindow26.so'
    else:mod=ROOT/'libcombo22.so'
    if c.sizeof(Control)!=112 or mod.is_symlink()or mod.stat().st_uid!=os.getuid()or mod.stat().st_mode&0o022:
        raise RuntimeError('invalid study module')
    expected='8bd586dbacf1e2aa0b6cd5ebba7fdeb243493591a63e194e33966753f1d457fc' if peer else os.environ.get('P102_REDUCE22_HASH')
    if hashlib.sha256(mod.read_bytes()).hexdigest()!=expected:raise RuntimeError('unapproved communication build')
    bus.module22=c.CDLL(str(mod))
    bus.size22=bus.module22.room22()
    assert bus.size22==bus.txlib.wave_size() and 2*bus.size22<RESERVE and bus.module22.window22()==112
    column22.opening(bus)
    attention176.reserve(bus)
    for n in sorted(bus.staged):
        bus.extra22[n]=(bus.seg_bytes,torch.zeros(128,dtype=torch.int32,device=bus.device))
        bus.seg_bytes+=RESERVE
def map_extra(bus):
    # The allocator runs once per rank before registration. Inputs stay
    # local to each writer. Only recurrent m4..6 outputs use a 1:3 split.
    columns=getattr(bus,'column_regions',{})
    enabled227=(bus.world_size==8 and os.sysconf('SC_PAGE_SIZE')==4096
                 and not os.getenv('P102_ISOLATED_PEER_CHECK') and
                 set(columns)=={4,5,6,7,8} and len(set(columns.values()))==5)
    chosen227={columns[m]for m in (4,5,6)}if enabled227 else set()
    count227=0
    for offset in [p[0]for p in bus.extra22.values()]+column22.buffers(bus)+_small23.buffers(bus)+attention176.buffers(bus):
        for j in range(2):
            x=bus.host_ptr+offset+j*bus.size22
            c.memset(x+bus.tx_in+bus.rank*131072,0,131072)
            if bus.rank==2:
                c.memset(x,0,bus.tx_in)
            if offset in chosen227 and (x+bus.tx_out)%4096==0:
                if bus.rank in (0,2):
                    start=x+bus.tx_out
                    for band in range(8):
                        if bus.rank==0:c.memset(start+band*16384,0,4096)
                        else:c.memset(start+band*16384+4096,0,12288)
                count227+=1
            elif bus.rank==2:
                c.memset(x+bus.tx_out,0,131072)
    if count227:log.info('p102 placement227 initialized regions=%d rank=%d',count227,bus.rank)
def inspect(bus,errors):
    if not errors or not getattr(bus,'extra22',None):return errors
    for off in [p[0]for p in bus.extra22.values()]+column22.buffers(bus)+_small23.buffers(bus)+attention176.buffers(bus):
        for rank in range(8):
            at=off+bus.tx_fault+128*rank
            errors[rank]|=int.from_bytes(bus._mm[at:at+8],'little')
    return errors
_registered22=None
def ready(bus):
    global _registered22
    bus.transport22=None
    if not bus.extra22:return
    from .p102_look16 import Plan,WarmList
    from .p102_history18 import Pre
    f=bus.module22.measured22
    f.restype=c.c_int
    a=c.c_void_p;i=c.c_int
    f.argtypes=[a]*5+[i,i,a,Plan,i,c.POINTER(WarmList),i,i,a,c.POINTER(Pre),c.POINTER(Control)]
    bus.transport22=f
    import hashlib as digest57
    from pathlib import Path as Path57
    binary57=Path57(os.path.join(os.environ.get('ULTRAFAST_RUNTIME_DIR', os.path.expanduser('~/ultrafast-deepseek/runtime')), 'r11/img19/latency22/librelay57.so'))
    if (binary57.resolve()!=binary57 or not binary57.is_file() or binary57.stat().st_uid!=os.getuid()
          or binary57.stat().st_mode&0o022 or binary57.stat().st_nlink!=1 or
          digest57.sha256(binary57.read_bytes()).hexdigest()!='d061fdb23ad600ccf5f437bf9d00d583ca7284ae23fc874fc36b9b2e227875a7'):
        raise RuntimeError('unverified host reducer')
    if os.getenv('P102_ISOLATED_PEER_CHECK'):raise RuntimeError('host-only configuration')
    bus.module57=c.CDLL(str(binary57))
    if bus.module57.relayroom57()!=bus.size22 or bus.module57.relaysize57()!=c.sizeof(Control):
        raise RuntimeError('wrong host transport layout')
    bus.response57=bus.module57.relay57
    bus.response57.argtypes=list(f.argtypes);bus.response57.restype=c.c_int
    bus.checks57=set()
    binary71=Path57(os.path.join(os.environ.get('ULTRAFAST_RUNTIME_DIR', os.path.expanduser('~/ultrafast-deepseek/runtime')), 'r11/img19/latency22/librelay71.so'))
    if (binary71.resolve()!=binary71 or not binary71.is_file() or binary71.stat().st_uid!=os.getuid()
          or binary71.stat().st_mode&0o022 or binary71.stat().st_nlink!=1 or
          digest57.sha256(binary71.read_bytes()).hexdigest()!='6133fa64df8283fac6e4c0ded35923538ee8cb9c9d62f77fc796ad453b2db2b6'):
        raise RuntimeError('unverified host return path')
    bus.module71=c.CDLL(str(binary71))
    if bus.module71.relayroom71()!=bus.size22 or bus.module71.relaysize71()!=c.sizeof(Control):
        raise RuntimeError('host return ABI')
    bus.response71=bus.module71.relay71
    bus.response71.argtypes=list(f.argtypes);bus.response71.restype=c.c_int
    bus.checks71=set()
    bus.device22=None
    if os.getenv('P102_ISOLATED_PEER_CHECK')=='allocated-windows':
        from .p102_ipc22 import initialize
        if bus.size22*5>8<<20:raise RuntimeError('excessive window')
        with torch.cuda.device(bus.device),gpu_sync_allowed():
            handle,verified=initialize(bus.group,ROOT/'libmap22.so',8<<20)
            bus.device22=handle
            init_more(bus)
            log.info('p102 direct per-allocation test rank=%d checked=%d',bus.rank,verified)
    if _registered22 is not None and _registered22 is not bus:raise RuntimeError('multiple communication groups')
    _registered22=bus
    column22.init(bus)
    _small23.init_bus(bus)
    attention176.init(bus)
    log.info('p102 independent reduction buffers rank=%d modes=%d',bus.rank,2 if bus.device22 is None else 3)
def set_policy(state,params):
    if state is None or not features():return
    code=(getattr(params,'extra_args',None)or{}).get('_r18_internal_link22',0)
    peer=os.getenv('P102_ISOLATED_PEER_CHECK')=='allocated-windows'
    if type(code)is not int or code not in ((0,1,2,5,6,9,10,18,22,26,34,38,42,50,54,58,14,30,46,62,66,78,82,94)if peer else(0,1,5,9)):
        raise ValueError('not a registered reduction')
    if not hasattr(state,'mode22'):state.mode22=torch.zeros(1,device=state.device,dtype=torch.int32)
    if code&16 and not getattr(_registered22,'link_tiny',None):raise RuntimeError('missing small plan')
    if code&2 and getattr(_registered22,'device22',None)is None:raise RuntimeError('missing peer buffers')
    column22.report()
    attention176.report()
    previous(state,code)
    state.mode22.fill_(code)
    if peer:
        if not hasattr(state,'draft22'):raise RuntimeError('auxiliary counter not initialized')
        state.draft22.fill_(2 if code&32 else 0)
        state.early25.fill_(int(code&15==14))
        state.fifth26.fill_(int((code&15)==14 and not(code&64)))
    state.active22=code
def issue(state,bus,arguments,key):
    if not features()or not getattr(bus,'transport22',None):return None
    from . import p102_history18
    l,sec,m=key;k=arguments[9];n=arguments[6]
    if not 4<=m<=8 or n!=10240*m or k not in (0,6):return None
    if not hasattr(state,'mode22'):
        state.mode22=torch.zeros(1,device=state.device,dtype=torch.int32)
        state.active22=0
    if k==6:
        done=column22.deliver(bus,arguments,key)
        if done is not None:return done
    off,ticket=bus.extra22[n]
    ctrl=Control()
    ctrl.host=bus.dev_base+off
    ctrl.epoch=ticket.data_ptr()
    ctrl.enabled=state.mode22.data_ptr()
    if bus.device22 is not None:
        shift=(m-4)*bus.size22
        assert shift+bus.size22<=bus.device22.size
        for j,ptr in enumerate(bus.device22.addr):ctrl.peers[j]=ptr+shift
        ctrl.peerSequence=ticket.data_ptr()+256
        # These are fixed before graph capture and come from local microbenchmarks.
        rules=json.loads(os.environ['P102_DIRECT22_TABLE'])
        spec=rules[str(m)]
        if not(len(spec)==4 and all(type(x)is int for x in spec)):raise RuntimeError('bad direct plan')
        ctrl.peer_style,ctrl.peer_tiles,ctrl.peer_pace,ctrl.peer_weight=spec
        if not (0<=spec[0]<=7 and 1<=spec[1]<=16 and 0<=spec[2]<=5000 and spec[3] in (1,2)):
            raise RuntimeError('unverified communication configuration')
    diag=None
    if not sec:
        st=p102_history18.state
        if st is None or (l,m)not in st.tables:return None
        tbl,ctas=st.tables[l,m];a,b=st.sources[l]
        if tbl.up!=a.data_ptr()or tbl.dn!=b.data_ptr():raise RuntimeError('changed expert mapping')
        arguments=arguments[:12]+(ctas,arguments[13])
        st.warmed.add((l,m))
        from .p102_forecast83 import late83
        data83=late83(st,l,m,tbl)
        diag=c.byref(data83)
    response176=attention176.dispatch(state,bus,arguments,key,data83)if not sec else None
    if response176 is not None:r=response176
    elif (5<=m<=8 and k==0)or(m==8 and k==6):
        if bus.device22 is not None or ctrl.peerSequence or ctrl.peer_tiles or ctrl.peer_style or ticket.numel()<2*m:
            raise RuntimeError('unexpected transfer auxiliary state')
        if (m,k)not in bus.checks71:
            bus.checks71.add((m,k))
            log.info('p102 relay71 capture m=%d k=%d',m,k)
        r=bus.response71(*arguments,diag,c.byref(ctrl))
    elif m==4 and k==0:
        if bus.device22 is not None or ctrl.peerSequence or ctrl.peer_tiles or ctrl.peer_style or ticket.numel()<2*m:
            raise RuntimeError('unexpected transfer auxiliary state')
        if (m,k)not in bus.checks57:
            bus.checks57.add((m,k))
            log.info('p102 relay57 capture m=%d k=%d',m,k)
        r=bus.response57(*arguments,diag,c.byref(ctrl))
    else:
        r=bus.transport22(*arguments,diag,c.byref(ctrl))
    if not hasattr(state,'calls22'):state.calls22=set()
    state.calls22.add((l,sec,m))
    if len(state.calls22)in (1,80,200,395)and bus.rank==0:log.info('p102 measured graph capture %d',len(state.calls22))
    return r

"""Methods used only in the pre-verified isolated one-boot window."""

class Tiny(c.Structure):
    _fields_=[('p',c.c_void_p*8),('episode',c.c_void_p),('gate',c.c_void_p),('method',c.c_int),('cap',c.c_int)]
def init_more(bus):
    holder=bus.device22
    assert holder and holder.size>=6*bus.size22+524288
    if 'P102_TINY22_TABLE'not in os.environ:return
    file=ROOT/'libtiny22.so'
    assert not file.is_symlink()and file.stat().st_uid==os.getuid()and not file.stat().st_mode&0o022
    if hashlib.sha256(file.read_bytes()).hexdigest()!='be97eb59e096f3f25ddba3e7928292b903482dc9faaa983807ebf7249e4d29b6':
        raise RuntimeError('unexpected small transport')
    bus.tinylib=c.CDLL(str(file))
    assert c.sizeof(Tiny)==88 and bus.tinylib.little_bytes22()==524288
    a=c.c_void_p;i=c.c_int
    bus.link_tiny=bus.tinylib.shortpipe22
    bus.link_tiny.argtypes=[a]*5+[i,i,i,i,a,c.POINTER(Tiny)]
    bus.link_tiny.restype=i
    bus.tiny_epoch=torch.zeros(32,dtype=torch.int32,device=bus.device)
    spec=json.loads(os.environ['P102_TINY22_TABLE'])
    assert len(spec)==2 and all(type(z)is int for z in spec)
    assert spec[0]in (0,1,2)and 16<=spec[1]<=16384 and spec[1]%16==0
    bus.small_plan=spec
    bus.tiny_count=0
def packet(channel,arguments):
    bus=_registered22
    if (bus is None or not getattr(bus,'link_tiny',None)or channel.kind!='small'
        or arguments[6]>bus.small_plan[1]or not torch.cuda.is_current_stream_capturing()):return None
    from .p102_look16 import state
    if state is None:return None
    assert channel.rank==bus.rank and channel.world_size==8 and channel.device==bus.device
    assert arguments[5]==bus.rank and arguments[6]%16==0
    a=Tiny()
    for k,ptr in enumerate(bus.device22.addr):a.p[k]=ptr+6*bus.size22
    a.episode=bus.tiny_epoch.data_ptr()
    a.gate=state.mode22.data_ptr()
    a.method,a.cap=bus.small_plan
    ret=bus.link_tiny(*arguments,c.byref(a))
    bus.tiny_count+=1
    if bus.rank==0 and bus.tiny_count in (1,10,20):
        log.info('p102 trial small captured count=%d bytes=%d',bus.tiny_count,arguments[6])
    return ret
def draft_reduce(bus,x,y,n):
    if bus is _registered22 and n==71680 and getattr(bus,'device22',None)is None:
        from .p102_draft157 import issue
        prior157=issue(bus,x,y,n)
        if prior157 is not None:return prior157
    if bus is not _registered22 or getattr(bus,'device22',None)is None or n!=71680 or not torch.cuda.is_current_stream_capturing():return None
    from .p102_look16 import state,WarmList
    if state is None or not hasattr(state,'draft22'):return None
    off,sequence,plan=bus.staged[n]
    host,ticket=bus.extra22[n]
    ctrl=Control()
    ctrl.host=bus.dev_base+host
    ctrl.epoch=ticket.data_ptr()
    ctrl.enabled=state.draft22.data_ptr()
    shift=5*bus.size22
    for j,ptr in enumerate(bus.device22.addr):ctrl.peers[j]=ptr+shift
    ctrl.peerSequence=ticket.data_ptr()+128
    spec=json.loads(os.environ['P102_DIRECT22_TABLE'])['7']
    assert len(spec)==4 and all(type(z)is int for z in spec)
    ctrl.peer_style,ctrl.peer_tiles,ctrl.peer_pace,ctrl.peer_weight=spec
    table=WarmList()
    args=(x.data_ptr(),None,y.data_ptr(),bus.dev_base+off,sequence.data_ptr(),bus.rank,n,torch.cuda.current_stream(bus.device).cuda_stream,plan,
          0,c.byref(table),0,0,state.flag.data_ptr())
    ret=bus.transport22(*args,None,c.byref(ctrl))
    bus.draft_cap=getattr(bus,'draft_cap',0)+1
    if bus.rank==0 and bus.draft_cap in (1,6,7):log.info('p102 trial additional 7-row captured count=%d',bus.draft_cap)
    return ret
def previous(state,requested):
    bus=_registered22
    if bus is None or bus.rank!=0:return
    was=state.active22
    if not(was or requested):return
    with gpu_sync_allowed():
        # No per-token synchronization. Read total counters only when the
        # next request is setting up, after the preceding one has finished.
        fields=[t for k,(_,t)in sorted(bus.extra22.items())]
        values=torch.stack(fields).cpu()
        host=int(values[:,0].long().sum())
        direct=int(values[:,64].long().sum())
        draft=int(values[3,32])
        tiny=int(bus.tiny_epoch[0].item())if hasattr(bus,'tiny_epoch')else 0
        found=bus.error_flags()
    if any(found):raise RuntimeError('p102 experimental transfer flag')
    log.info('p102 trial counters former=%d selected=%d four=%d direct=%d other=%d small=%d',
        was,requested,host,direct,draft,tiny)
