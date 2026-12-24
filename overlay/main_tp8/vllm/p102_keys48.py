"""Single-request dense short window. No padding references.
Existing audited FP32 MXFP4 scores, exact selection with a stable tie rule."""
from pathlib import Path
import ctypes as c,os,hashlib,functools,torch
D=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/index25')
@functools.lru_cache(None)
def load():
    p=D/'libchoose48.so'
    if (p.resolve()!=p or not p.is_file()or p.stat().st_uid!=os.getuid() or p.stat().st_mode&0o022 or
        hashlib.sha256(p.read_bytes()).hexdigest()!='440b57f79d0e38ff105bb8886f956ac861bf473db6a99f8124e1770e35235b98'):
        raise RuntimeError('unrecognized selector')
    fn=c.CDLL(str(p)).shortlist48
    fn.argtypes=[c.c_void_p]*3+[c.c_int]*5+[c.c_void_p];fn.restype=c.c_int
    return fn
def run(q,s,k,w,table,ends,buf,idx,mode=2,warps=512,*,raw=False,symbol=None):
    from vllm.model_executor.kernels.attention.dsa.dsv41_indexer import _predecode_q,_validate_inputs
    if symbol is None:
        from vllm.model_executor.kernels.attention.dsa.p102_index25 import symbol
    _validate_inputs(q,s,k,w,table)
    m=len(q)
    if (not 2<=m<=8 or q.shape!=(m,32,64)or s.shape!=(m,32,4)or w.shape!=(m,32)
       or w.stride(0)<32 or w.stride(1)!=1 or w.stride(0)*m>=1<<31 or
       table.shape[0]not in (m,1)or table.size(1)<1 or table.stride(1)!=1 or
       table.stride(0)*m>=1<<31 or not 0<len(k)or k.shape[1]not in (64,128)or
       k.stride(0)<68*k.size(1)or k.stride(0)%16 or k.stride(1)!=68 or k.stride(2)!=1 or
       k.data_ptr()%16 or k.stride(0)*len(k)>=1<<31 or
       ends.dtype!=torch.int32 or ends.shape!=(m,)or not ends.is_contiguous()or
       buf.dtype!=torch.float32 or buf.ndim!=2 or buf.shape[0]!=m or
       buf.stride(0)<buf.size(1)or buf.stride(1)!=1 or buf.stride(0)>1<<22 or
       idx.dtype!=torch.int32 or idx.shape!=(m,512)or idx.stride(0)<512 or
       idx.stride(0)>8192 or idx.stride(1)!=1 or torch.cuda.get_device_capability(q.device)!=(8,9)):
        raise ValueError('short index input geometry')
    if any(v.device!=q.device for v in (s,k,w,table,ends,buf,idx)):
        raise ValueError('cross-device index input')
    if table.stride(0)==0:table=table[:1]
    flat=table.shape[0]==m
    if flat and table.stride(0)<table.size(1):raise ValueError('overlapping page tables')
    width=buf.size(1)
    if width not in (1024,2048,4096,8192):raise ValueError('width')
    qf=_predecode_q(q,s)
    launch=symbol('flat'if flat else'decode')
    st=torch.cuda.current_stream(q.device).cuda_stream
    rc=launch(qf.data_ptr(),k.data_ptr(),w.data_ptr(),table.data_ptr(),ends.data_ptr(),None,None,buf.data_ptr(),
        m,width,k.size(1),table.size(1),k.size(0),k.stride(0),w.stride(0),buf.stride(0),0,table.stride(0)if flat else 0,64,warps,st)
    if rc:raise RuntimeError('short score CUDA status '+str(rc))
    if raw:return
    rc=load()(buf.data_ptr(),ends.data_ptr(),idx.data_ptr(),m,width,buf.stride(0),idx.stride(0),mode,st)
    if rc:raise RuntimeError('short select CUDA status '+str(rc))

