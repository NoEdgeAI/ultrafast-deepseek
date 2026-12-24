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
    from vllm import p102_live
    peer=p102_live.active
    if peer is None or not peer.active or peer.failed or not peer.signed322 or not peer.text274:return False
    if peer.step>=peer.limit or peer.depth305>=14 or k.shape[1]!=64 or torch.cuda.is_current_stream_capturing():return False
    win=min(32768,(width+255)//256*256)
    capacity=win*389+4228*m+4
    scratch=torch.empty((capacity,),dtype=torch.uint8,device=q.device)
    args=tuple(x.data_ptr()for x in tensors)
    sizes=(m,width,64,tab.size(1),k.size(0),k.stride(0),w.stride(0),out.stride(0),win)
    st=torch.cuda.current_stream(q.device).cuda_stream
    stats=None
    code=entry()(*args,scratch.data_ptr(),stats,*sizes,19,st)
    if code:raise RuntimeError(('integer prefill score',code))
    peer.tasks322+=1
    if peer.check320:
        ref=torch.empty_strided(out.shape,out.stride(),device=out.device,dtype=out.dtype)
        rc=original(*args[:7],ref.data_ptr(),scratch.data_ptr(),*sizes,3,st)
        if rc:raise RuntimeError(('reference prefill score',rc))
        with gpu_sync_allowed():
            if not torch.equal(out.view(torch.int32),ref.view(torch.int32)):
                peer.errors322+=1
        # During a comparison the consumer uses the original results even
        # when a mismatch is recorded. Never approve a mismatching variant.
        out.copy_(ref)
        peer.cells322+=out.numel()
    return True
