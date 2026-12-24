"""GPU-only, exponent-guarded TP2 prefill index. The original BF16
implementation supplies every score outside the exact integer ranges."""
import json,sys,os,hashlib,ctypes as c,functools,torch
from pathlib import Path
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
@functools.lru_cache(None)
def entry():
    p=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route347/libscore389.so')
    if (p.resolve()!=p or not p.is_file()or p.stat().st_uid!=os.getuid() or
       p.stat().st_mode&0o022 or p.stat().st_nlink!=1 or hashlib.sha256(p.read_bytes()).hexdigest()!=
       '33b47c3d1272e93418efba07c6badc4f703cc82baa61f0c6a41d30bce9736796'):
        raise RuntimeError('prefill dot verification failed')
    fn=c.CDLL(str(p)).guarded389
    fn.argtypes=[c.c_void_p]*10+[c.c_int]*10+[c.c_void_p];fn.restype=c.c_int
    return fn
def dispatch(tensors,width,original):
    q,k,w,tab,ends,starts,cu,out=tensors
    m=len(q)
    if m<64 or width<65536:return False
    from vllm.models.deepseek_v4_1.nvidia.p102_tower_probe import _peer
    peer=_peer
    if peer is None or not peer.active or peer.depth305>=14 or peer.ctrl.get(6)!=333:return False
    if k.shape[1]!=64 or torch.cuda.is_current_stream_capturing():return False
    if getattr(peer,'run318',0)!=peer.id:
        peer.run318=peer.id;peer.plan318=[];peer.raw318=None;peer.reference363=None
        if peer.ch.strip308&2:
            peer.raw318=torch.zeros((20000,4),device=q.device,dtype=torch.int32)
    win=min(32768,(width+255)//256*256)
    capacity=win*389+4228*m+4
    scratch=torch.empty((capacity,),dtype=torch.uint8,device=q.device)
    status=peer.raw318
    args=tuple(x.data_ptr()for x in tensors)
    sizes=(m,width,64,tab.size(1),k.size(0),k.stride(0),w.stride(0),out.stride(0),win)
    st=torch.cuda.current_stream(q.device).cuda_stream
    stats=None
    if status is not None:
        assert len(peer.plan318)<len(status)
        stats=status[len(peer.plan318)].data_ptr()
    code=entry()(*args,scratch.data_ptr(),stats,*sizes,19,st)
    if code:raise RuntimeError(('integer prefill score',code))
    if status is not None:
        if (out.stride(1)==1 and out.stride(0)>=width and (m-1)*out.stride(0)+width<=134217728
                and out.shape==(m,width) and out.dtype==torch.float32):
            if peer.reference363 is None:
                peer.reference363=out.new_empty((134217728,))
            ref=peer.reference363.as_strided(out.shape,out.stride())
        else:
            ref=torch.empty_strided(out.shape,out.stride(),device=out.device,dtype=out.dtype)
        rc=original(*args[:7],ref.data_ptr(),scratch.data_ptr(),*sizes,3,st)
        if rc:raise RuntimeError(('reference prefill score',rc))
        with gpu_sync_allowed():
            if not torch.equal(out.view(torch.int32),ref.view(torch.int32)):
                raise RuntimeError('different prefill score')
        peer.plan318.append((m,width))
    return True
def complete(peer):
    if getattr(peer,'run318',-1)!=peer.id:return
    if peer.raw318 is not None:
        with gpu_sync_allowed():data=peer.raw318[:len(peer.plan318)].cpu().tolist()
        entries=0;tiles=0;active=0;badrows=0;badkeys=0
        for (q,w),(a,b,t,u) in zip(peer.plan318,data):
            assert 0<=a<=q and 0<=b<=(w+7)//8 and not t and not u
            entries+=q*w;tiles+=q*((w+7)//8)
            active+=(q-a)*((w+7)//8-b);badrows+=a;badkeys+=b
        print('index319 checked',peer.rank,peer.id,len(data),entries,tiles,active,badrows,badkeys,flush=True)
    peer.plan318=[];peer.raw318=None;peer.reference363=None
