"""Bounded temporary BF16 keys shared across rows of *one* prefill.
No state stored between calls. The caller still performs complete top-k.
Unsupported layouts fall through to the existing score path."""
from pathlib import Path
import ctypes as c,functools,hashlib,os,torch
from vllm.logger import init_logger
log272=init_logger("vllm.p102_window272")
@functools.lru_cache(None)
def library272():
    so=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/index25/libwindow270.so')
    if (so.resolve()!=so or not so.is_file()or so.stat().st_uid!=os.getuid()
        or so.stat().st_mode&0o022 or so.stat().st_nlink!=1
        or hashlib.sha256(so.read_bytes()).hexdigest()!='9c0377ea6ac4abf978a05c2dd7d51749200fe843978969450b49b391eecbe09d'):
        raise RuntimeError('unverified SM89 prefill library')
    fn=c.CDLL(str(so)).scanPrefill270
    fn.argtypes=[c.c_void_p]*9+[c.c_int]*10+[c.c_void_p]
    fn.restype=c.c_int
    return fn
seen272=set()
def window272(qf,k,w,tbl,ends,width,out,start,cu):
    m=qf.shape[0]
    if not 16<=m<=4096 or not 8192<=width<=1048576:return False
    if (not qf.is_cuda or torch.cuda.get_device_capability(qf.device)!=(8,9)or
        k.ndim!=3 or k.shape[1]not in(64,128)or k.shape[2]!=68 or k.dtype!=torch.uint8 or
        k.stride(1)!=68 or k.stride(2)!=1 or not len(k)or k.stride(0)<68*k.size(1)or
        k.stride(0)*len(k)>=1<<31 or k.stride(0)%16 or k.data_ptr()%16 or
        qf.shape!=(m,32,128)or qf.dtype!=torch.bfloat16 or not qf.is_contiguous()or
        w.shape!=(m,32)or w.stride(0)<32 or w.stride(1)!=1 or w.dtype!=torch.float32 or w.stride(0)*m>=1<<31 or
        tbl.ndim!=2 or tbl.size(0)!=1 or not 0<tbl.size(1)<1<<27 or tbl.stride(1)!=1 or tbl.dtype!=torch.int32 or
        out.shape!=(m,width)or out.stride(0)<width or out.stride(1)!=1 or out.dtype!=torch.float32 or out.stride(0)*m>=1<<31 or
        ends.shape!=(m,)or ends.dtype!=torch.int32 or not ends.is_contiguous()or
        start is None or start.shape!=(m,)or start.dtype!=torch.int32 or not start.is_contiguous()or
        cu is None or cu.dtype!=torch.int32 or cu.numel()!=2 or not cu.is_contiguous()):return False
    tensors=(qf,k,w,tbl,ends,start,cu,out)
    if any(v.device!=qf.device for v in tensors):return False
    fn=library272()
    from vllm.p102_dispatch322 import dispatch
    if dispatch(tensors,width,fn):return True
    window=min(32768,((width+255)//256)*256)
    scratch=torch.empty(window*257,dtype=torch.uint8,device=qf.device)
    rc=fn(*(v.data_ptr()for v in tensors),scratch.data_ptr(),m,width,k.size(1),tbl.size(1),k.size(0),k.stride(0),
          w.stride(0),out.stride(0),window,3,torch.cuda.current_stream(qf.device).cuda_stream)
    if rc:raise RuntimeError('p102 prefill key window '+str(rc))
    bucket=(k.size(1),int(width>131072),int(m>128))
    if bucket not in seen272:
        seen272.add(bucket)
        log272.info('window272 active size=%d long=%d many=%d',*bucket)
    return True
