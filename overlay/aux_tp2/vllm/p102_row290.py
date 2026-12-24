"""Exact alternate work assignment for long-prompt Engram projection.
The same 32-column K tiles, FP32 order and final BF16 conversion are kept."""
from pathlib import Path
import os,hashlib,json,torch
from vllm.triton_utils import triton
from vllm.model_executor.kernels.linear.mxfp8 import ada,p102_k32
def quant290(x):
    m,k=x.shape
    assert x.dtype==torch.bfloat16 and 1<=m<=4096 and k==6144 and x.is_contiguous()
    v,s,_,_=ada.AdaMxfp8LinearKernel._quantize_input(x,k)
    assert v.shape==(m,k) and v.is_contiguous() and s.numel()==m*(k//32)
    return v,s.view(m,k//32)
def apply290(x,w,ws,cfg=(128,128,4,3,8)):
    m,k=x.shape;n=w.shape[0]
    assert k==6144 and w.shape==(n,k)and n in (3200,25600,12800)
    assert w.dtype==torch.float8_e4m3fn and ws.shape==(k//32,n)and ws.dtype==torch.uint8
    assert w.is_contiguous()and ws.is_contiguous()and x.device==w.device==ws.device and x.is_cuda
    bm,bn,warps,st,group=cfg
    assert bm in (32,64,128)and bn in (64,128,256)and warps in (4,8)and st in (2,3,4)and group in (1,2,4,8,16,32)
    v,s=quant290(x)
    out=torch.empty((m,n),dtype=torch.bfloat16,device=x.device)
    p102_k32.project[(triton.cdiv(m,bm)*triton.cdiv(n,bn),1)](v,w,s,ws,out,m,n,k,bm,bn,2,st,group,1,num_warps=warps)
    return out
def weights290(n,device):
    from safetensors import safe_open
    root=Path(os.environ.get('ULTRAFAST_MODEL_DIR', str(Path.home() / 'models/deepseek-v4.1-flash')))
    assert n in (1,14)
    paths=json.loads((root/'model.safetensors.index.json').read_bytes())['weight_map']
    def fetch(s):
        key=f'layers.{n}.engram.'+s
        p=root/paths[key]
        assert p.parent==root
        with safe_open(str(p),framework='pt',device='cpu')as f:
            a=f.get_tensor(key)
            return a.to(device=device,non_blocking=False)
    matrix=fetch('wkv.weight')
    packed=fetch('wkv.scale').view(torch.uint8)
    assert matrix.shape==(25600,6144)and packed.shape==(800,192)
    return matrix,packed.repeat_interleave(32,dim=0).T.contiguous()

