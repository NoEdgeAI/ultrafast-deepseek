"""Fused FP32 transition dot product for one draft-query shape only."""
import ctypes as C
from pathlib import Path
import torch
_lib=None
def fn():
    global _lib
    if _lib is None:
        _lib=C.CDLL(str(Path(__file__).with_name('libp102mark.so')))
        _lib.score.argtypes=[C.c_void_p]*6+[C.c_int]
        _lib.score.restype=C.c_int
    return _lib.score
def fast(w,e,dense,v,i,scale=1.,block=64):
    ok=(scale==1. and w.shape==(129280,256) and e.shape==(1,256) and dense.shape==(1,129280)
        and i.shape==v.shape==(1,1024) and i.dtype==torch.int64 and w.is_cuda
        and all(x.dtype==torch.bfloat16 for x in (w,e,dense,v))
        and all(x.device==w.device and x.is_contiguous() and x.data_ptr()%16==0 for x in (w,e,dense,v,i)))
    if not ok:return None
    code=fn()(w.data_ptr(),e.data_ptr(),v.data_ptr(),i.data_ptr(),dense.data_ptr(),torch.cuda.current_stream(w.device).cuda_stream,block)
    if code:raise RuntimeError(f'p102 draft markov CUDA error {code}')
    return dense
