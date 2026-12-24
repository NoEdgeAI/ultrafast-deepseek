"""Retain the registered gate on every unverified shape. The candidate
keeps all 384 experts, including every bit of the FP32 comparison key."""
import ctypes as c,functools,os,hashlib
from pathlib import Path
import torch
from vllm.logger import init_logger
log=init_logger('vllm.six174')
SHA="1775f192c9d06488955f2feada9d27df350cdc6bbe1b70cabb35724967bc732e"
qualified=set()
frames=set()
@functools.lru_cache(maxsize=1)
def call():
    p=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route418/liborder446.so')
    if (p.resolve()!=p or not p.is_file()or p.stat().st_uid!=os.getuid()or p.stat().st_nlink!=1 or
        p.stat().st_mode&0o022 or hashlib.sha256(p.read_bytes()).hexdigest()!=SHA):
        raise RuntimeError('unverified six-expert reduction')
    f=c.CDLL(str(p)).choose446
    f.argtypes=[c.c_void_p]*7+[c.c_int]*5+[c.c_void_p]
    f.restype=c.c_int
    return f
def run(tmp,y,b,v,t,a,i,s,base,probe):
    m=len(y);mm=v is not None
    if (type(s)not in (int,float)or s!=1.5 or b is None or m not in (4,5,6,7,8)
        or y.shape!=(m,384)or tmp.numel()<m*6144 or b.shape!=(384,) or i.shape!=(m,6)
        or a.shape!=i.shape or i.dtype not in (torch.int32,torch.int64)or
        any(z.dtype!=torch.float32 for z in (tmp,y,b,a))):return False
    if mm and (t is None or t.shape!=(m,)or v.shape!=(384,)or v.dtype!=b.dtype or t.dtype!=i.dtype):
        return False
    args=(tmp,y,b,v if mm else None,t if mm else None,a,i)
    if (not y.is_cuda or any(z.device!=y.device or not z.is_contiguous()for z in args if z is not None)
        or y.device.index!=torch.cuda.current_device()):return False
    k=(m,b.data_ptr(),v.data_ptr()if mm else 0)
    if not probe and k not in qualified:return False
    ptr=lambda z:z.data_ptr() if z is not None else None
    rc=call()(*(ptr(z)for z in args),m,base,i.element_size()*8,3,1,
               torch.cuda.current_stream(y.device).cuda_stream)
    if rc:raise RuntimeError(('router output 174',rc))
    if not probe:
        frames.add(k)
        if len(frames)in (1,40,80,120,160,200):
            log.info('p102 order446 captures=%d rows=%d id-width=%d',len(frames),m,i.element_size())
    return True
def certify(tmp,x,b,v,t,ref,ix,base):
    if torch.cuda.is_current_stream_capturing():raise RuntimeError('unexpected router certification')
    y=torch.empty_like(x);out=torch.empty_like(ref);ids=torch.empty_like(ix)
    yes=run(tmp,y,b,v,t,out,ids,1.5,base,True)
    if not yes:raise ValueError('unexpected router input')
    if not(torch.equal(x.view(torch.int32),y.view(torch.int32))
           and torch.equal(ref.view(torch.int32),out.view(torch.int32))and torch.equal(ids,ix)):
        raise RuntimeError('new router order mismatch')
    qualified.add((len(x),b.data_ptr(),v.data_ptr()if v is not None else 0))

