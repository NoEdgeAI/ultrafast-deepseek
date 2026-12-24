"""Same ordering and BF16 values as the frozen single-split attention.
Only requests already approved for early handoff participate. The decode
and expanded image attention masks stay on their existing paths."""
from pathlib import Path
from functools import lru_cache
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
import hashlib,math,os,ctypes as c,torch
@lru_cache(None)
def library():
    p=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route310/libmixed328.so')
    if (p.resolve()!=p or not p.is_file()or p.stat().st_uid!=os.getuid() or p.stat().st_mode&0o022
        or p.stat().st_nlink!=1 or hashlib.sha256(p.read_bytes()).hexdigest()!='0fff91f7d643dd667edfec8750b7027320530f390be9464ed2686662709dfae7'):
        raise RuntimeError('unexpected prefill implementation')
    fn=c.CDLL(str(p)).global328
    fn.argtypes=[c.c_void_p]*10+[c.c_int64]*12+[c.c_int]*5+[c.c_float,c.c_void_p];fn.restype=c.c_int
    return fn
def state(h):
    if h==32:
        from vllm.models.deepseek_v4_1.nvidia.p102_tower_probe import _peer
        peer=_peer
        if (peer is None or not peer.active or peer.depth305>=14 or peer.ctrl.get(6)!=328
            or peer.seq>=peer.limit or peer.ch.strip308 not in(1,2)):return
        if getattr(peer,'epoch328',None)!=peer.id:
            peer.epoch328=peer.id
            peer.metrics328=[0,0,0,0]
        return peer.metrics328,bool(peer.ch.strip308&2)
    if h==8:
        from vllm import p102_live
        peer=p102_live.active
        if (peer is None or not peer.active or peer.failed or not peer.text274
            or not getattr(peer,'mixed328',False)or peer.depth305>=14 or peer.step>=peer.limit):return
        return peer.metrics328,peer.check320
def span(x):
    return 1+sum((i-1)*j for i,j in zip(x.shape,x.stride()))
def prepare(layer,q,s,g,si,gi,pos,cs,out,off):
    m,h=q.shape[:2]
    if (h not in (8,32)or not 33<=m<=4090 or si.shape!=(m,128)or gi is None or
        gi.shape!=(m,512)or g is None or torch.cuda.is_current_stream_capturing()):return
    policy=state(h)
    eligible528=policy is not None
    if policy is None and h==8 and m in (1920,2170)and out is not None and out.ndim==3 and out.size(1)<=4096:
        from vllm.p102_gap442 import mix
        policy=mix()
    if policy is None:return
    counts,shadow=policy
    sink=layer.attn_sink;scale=layer.scale
    def track():
        counts[3]+=1
        return None
    if (q.ndim!=3 or q.shape[2]!=512 or q.dtype!=torch.bfloat16 or not q.is_contiguous()or not q.is_cuda
        or s.shape[1:]!=(32,528)or s.dtype!=torch.uint8 or not len(s)
        or g.ndim!=3 or g.shape[2]!=288 or g.shape[1]not in(64,128)or not len(g)or g.dtype!=torch.uint8
        or any(t.dtype!=torch.int32 or not t.is_contiguous()for t in (si,gi))
        or sink is None or sink.numel()!=h or sink.dtype!=torch.float32 or not sink.is_contiguous()
        or pos.dtype!=torch.int64 or pos.numel()<m or not pos.is_contiguous()
        or cs.ndim!=2 or cs.shape[1]!=64 or cs.dtype!=torch.float32 or not cs.is_contiguous()
        or out.ndim!=3 or out.shape[2]!=4096 or out.shape[0]!=h//8 or out.dtype!=q.dtype or not out.is_contiguous()
        or off<0 or off+m>out.size(1)or out.size(1)>32768 or not math.isfinite(scale)
        or torch.cuda.get_device_capability(q.device)!=(8,9)):return track()
    for t in (s,g):
        if (t.stride(2)!=1 or t.stride(1)<t.size(2) or t.stride(0)<t.stride(1)*t.size(1)or
            t.stride(0)>2**31 or (t.stride(0)|t.stride(1)|t.data_ptr())&15):return track()
    if any(t.device!=q.device for t in (s,g,si,gi,pos,cs,out,sink)) or out.data_ptr()%16 or q.data_ptr()%16:return track()
    lo=out.data_ptr();high=lo+out.numel()*out.element_size()
    if any(t.data_ptr()<high and lo<t.data_ptr()+span(t)*t.element_size() for t in (s,g,si,gi,pos,cs,sink,q)):return track()
    buf=torch.empty_like(out)if shadow else out
    lse=torch.empty((m,h),device=q.device,dtype=torch.float32)
    inputs=(q,s,g,si,gi,sink,lse,pos,cs,buf)
    execute528=None
    if eligible528:
        from vllm.p102_tiles528 import select as choose528
        execute528=choose528(counts,shadow,h,m,q,si,gi,s,g,cs,out,off)
    fn528,choice528=execute528 if execute528 is not None else(library(),10)
    ret=fn528(*(u.data_ptr()for u in inputs),q.stride(0),q.stride(1),si.stride(0),gi.stride(0),
            span(s),span(g),s.stride(0),s.stride(1),g.stride(0),g.stride(1),len(cs),out.size(1),
            g.shape[1],m,h,off,choice528,scale,torch.cuda.current_stream(q.device).cuda_stream)
    if ret:raise RuntimeError(('global attention prefill',ret))
    counts[0]+=1
    if shadow:return counts,buf,off,m
    return True
def compare(ticket,out):
    counts,buf,off,m=ticket
    with gpu_sync_allowed():
        for start in range(off,off+m,256):
            end=min(off+m,start+256)
            x=buf[:,start:end]
            y=out[:,start:end]
            if not torch.equal(x.view(torch.int16),y.view(torch.int16)):
                from vllm.p102_gap442 import report
                if report(counts):return
                raise RuntimeError('different cached attention output')
            counts[2]+=x.numel()
    counts[1]+=1
def finish_aux(peer):
    if getattr(peer,'epoch328',None)==peer.id:
        a,b,c,d=peer.metrics328
        if (b!=(a if peer.ch.strip308&2 else 0)or bool(b)!=bool(c)):raise RuntimeError('inconsistent attention checks')
        print('mixed328 peer',peer.rank,peer.id,a,b,c,d,flush=True)
