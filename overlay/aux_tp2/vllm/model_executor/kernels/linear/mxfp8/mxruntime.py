"""Bit-preserving SM89 MXFP8 projection for short verification batches."""
import ctypes as c
from pathlib import Path
import torch
from vllm.utils.torch_utils import direct_register_custom_op

# Shapes are (K,N). The split order must be identical to ada._launch_config.
SPLITS={(5120,1792):16,(1280,4096):8,(5120,576):16,(288,5120):4,(1024,5120):8}

def store_layout(w,s):
    n,k=w.shape
    a=w.view(torch.uint8).view(n//16,2,8,k//32,2,4,4).permute(0,3,2,5,4,1,6).contiguous()
    b=s.view(n//16,2,8,k//32).permute(0,3,2,1).contiguous()
    return a.view(w.dtype).view(k,n),b.view(n,k//32)

def prefill_layout(w,s):
    k,n=w.shape
    wt=w.view(torch.uint8).view(n//16,k//32,8,4,2,2,4).permute(1,4,3,6,0,5,2).contiguous()
    st=s.view(n//16,k//32,8,2).permute(0,3,2,1).contiguous()
    return wt.view(w.dtype).view(k,n),st.view(n,k//32)

_fn=None
def kernel():
    global _fn
    if _fn is None:
        lib=c.CDLL(str(Path(__file__).with_name('libmx.so')))
        f=lib.mx
        f.argtypes=[c.c_void_p]*5+[c.c_int]*5+[c.c_void_p]
        f.restype=c.c_int
        _fn=f
    return _fn

def _mx89(x:torch.Tensor, xs:torch.Tensor|None, w:torch.Tensor, ws:torch.Tensor, split:int)->torch.Tensor:
    m,k=x.shape
    n=w.shape[1]
    assert 1<=m<=8 and SPLITS[k,n]==split and x.is_contiguous() and w.is_contiguous()
    assert w.shape[0]==k and ws.is_contiguous() and ws.shape==(n,k//32)
    assert w.dtype==torch.float8_e4m3fn and ws.dtype==torch.uint8
    assert x.device==w.device==ws.device and x.device.index==torch.cuda.current_device()
    if xs is not None:
        assert x.dtype==torch.float8_e4m3fn and xs.dtype==torch.uint8
        assert xs.is_contiguous() and xs.shape==(m,k//32) and xs.device==x.device
    else:assert x.dtype==torch.bfloat16
    y=torch.empty((m,n),dtype=torch.bfloat16,device=x.device)
    err=kernel()(x.data_ptr(),xs.data_ptr()if xs is not None else 0,
                 w.data_ptr(),ws.data_ptr(),y.data_ptr(),m,n,k,split,1,torch.cuda.current_stream(x.device).cuda_stream)
    if err:raise RuntimeError(f'p102 mx89 CUDA status {err}')
    return y

def _fake(x,xs,w,ws,split):
    return x.new_empty((x.shape[0],w.shape[1]),dtype=torch.bfloat16)

direct_register_custom_op('p102_mx89',op_func=_mx89,fake_impl=_fake)
