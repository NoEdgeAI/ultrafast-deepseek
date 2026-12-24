from pathlib import Path
import ctypes as c,os,hashlib,functools
POLICIES={5: (3, 3, 0, 0), 6: (3, 3, 0, 0), 7: (1, 0, 0, 0)}
@functools.lru_cache(maxsize=1)
def op():
    p=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80/libprefetch164.so')
    if (p.resolve()!=p or not p.is_file()or p.stat().st_uid!=os.getuid()
         or p.stat().st_mode&0o022 or p.stat().st_nlink!=1
         or hashlib.sha256(p.read_bytes()).hexdigest()!="6449fbc5421bf46eca0f4cc4de881e43c359be7af29f518db0d468c9b3df467f"):
        raise ValueError('invalid prefetch variant')
    f=c.CDLL(str(p)).read164
    f.argtypes=[c.c_void_p]*4+[c.c_int]*5+[c.c_void_p]
    f.restype=c.c_int
    return f
POLICY239={4: (2, 1, 2, 2), 5: (-1, 3, 0, 1), 6: (-1, 3, 0, 2), 7: (1, 2, 2, 2), 8: (-1, 3, 0, 1)}
observed239={}
@functools.lru_cache(None)
def invoke239():
    p=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80/libprewarm235b.so')
    if (p.resolve()!=p or not p.is_file()or p.stat().st_uid!=os.getuid()or p.stat().st_mode&0o022
        or p.stat().st_nlink!=1 or hashlib.sha256(p.read_bytes()).hexdigest()!='3e6d1f8759ea976df73340fd56c5d97b947e11f629c8fb880d867340c9da274e'):
        raise RuntimeError('unverified read kernel')
    fn=c.CDLL(str(p)).read235
    fn.argtypes=[c.c_void_p]*6+[c.c_int]*8+[c.c_void_p]
    fn.restype=c.c_int
    return fn
def limits239(m,part,base,n,layout):
    kind=POLICY239[m][part]
    scope=POLICY239[m][part+2]
    hi=(12,14,14,16,16)[m-4]
    a,b=((base,base+n),(0,base+n),(0,hi),(0,5))[scope]
    if (kind not in (-1,1,2,3,4)or not 0<=a<b<=hi or not base+n<=hi<=16
        or layout not in (0,1,3,4)):
        raise RuntimeError('invalid expert read')
    return kind,a,b
def maybe239(m,second,up,down,order,flag,base,n,style,blocks,stream,settings):
    if m not in POLICY239:return None
    layout=4 if settings is None or settings[second]<0 else settings[second]
    kind,a,b=limits239(m,second,base,n,layout)
    if kind<0 and m not in (5,6,8):return None
    import torch
    from vllm import p102_exec119 as branch
    from vllm.model_executor.layers.fused_moe.experts import p102_scales24 as scales
    if not branch.active()or not torch.cuda.is_current_stream_capturing():return None
    ctrl=scales.control
    if ctrl is None or scales.mode()!='both' or os.getenv('P102_ISOLATED_PEER_CHECK'):return None
    entry=ctrl.ready.get((up,down))
    if not entry:return None
    u,v=entry
    if (not u or not v or (u|v|up|down)&127 or (up,u,m)not in branch.approved['up']
         or (down,v,m)not in branch.approved['down'] or stream!=torch.cuda.current_stream(ctrl.device).cuda_stream):
        return None
    # No data is returned from the reads. Memory ownership is certified
    # by the same pointers that will be consumed in the actual GEMMs.
    code=None
    if m==4:
        from vllm.p102_hints450 import launch
        code=launch(m,second,up,down,u,v,order,flag,base,n,style,blocks,layout,kind,a,b,stream)
    if m in (5,6,8):
        from vllm.p102_hints469 import launch as invoke469
        code=invoke469(m,second,up,down,u,v,order,flag,base,n,style,blocks,layout,kind,a,b,stream)
        if code is None and kind<0:return None
    if code is None:
        code=invoke239()(up,down,u,v,order,flag,base,n,style,blocks,layout,kind,a,b,stream)
    seen=observed239.setdefault((m,second),set())
    if up not in seen:
        seen.add(up)
        if len(seen)==37:
            from vllm.logger import init_logger
            log=init_logger('vllm.scale239')
            log.info('p102 scale239 captured width=%d position=%d count=37',m,second)
    return code
def warm(original,m,second,up,down,order,flag,base,n,style,blocks,stream):
    if m not in (4,5,6,7,8)or second not in (0,1):raise ValueError('invalid prefetch key')
    end={4:9,5:11,6:11,7:11,8:13}[m]
    want=(end,5 if m==7 else 3,int(m!=7),48)if second else (5,end-5,int(m!=8),32 if m==8 else 48)
    if (base,n,style,blocks)!=want:raise RuntimeError('unverified read interval')
    settings=POLICIES.get(m)
    code239=maybe239(m,second,up,down,order,flag,base,n,style,blocks,stream,settings)
    if code239 is not None:return code239
    if settings is None or settings[second]<0:
        return original(up,down,order,flag,1,base,n,style,blocks,stream)
    return op()(up,down,order,flag,base,n,style,settings[2+second]or blocks,settings[second],stream)
