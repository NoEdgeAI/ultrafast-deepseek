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

# Test the selected integer magnitude implementation on every actual main
# projection. Shape guards leave unsupported and pre-quantized inputs native.

_pipeline68=None
_slots68={}
def _open68():
    import os,hashlib
    a=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/dense68/librange68.so')
    if (a.resolve()!=a or not a.is_file()or a.stat().st_nlink!=1 or a.stat().st_uid!=os.getuid()
        or a.stat().st_mode&0o022 or hashlib.sha256(a.read_bytes()).hexdigest()!='ecbc51d46d1fcfcac8e2cabafd3d38718f955a5db6b776c1cacf347619f34963'):
        raise RuntimeError('FP8 projection verification failed')
    op=c.CDLL(str(a)).matrix68
    op.argtypes=[c.c_void_p]*4+[c.c_int]*4+[c.c_void_p]
    op.restype=c.c_int
    return op
def _allow68(transformed,source,x,w,ws,n,k,m,mode):
    y=x.new_empty((m,n));ref=torch.empty_like(y)
    raw=(w.data_ptr(),ws.data_ptr())
    stream=torch.cuda.current_stream(x.device).cuda_stream
    err=source(x.data_ptr(),None,*raw,ref.data_ptr(),m,n,k,SPLITS[k,n],2,stream)
    if not err:err=transformed(x.data_ptr(),*raw,y.data_ptr(),m,k,n,mode,stream)
    if err:raise RuntimeError('dense candidate startup test failed')
    return (ref.view(torch.int16)==y.view(torch.int16)).all()&torch.isfinite(y).all()
def _boot68(model,device,source,log):
    global _pipeline68,_slots68
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    from vllm.distributed import get_tp_group
    import torch.distributed as dist
    usable={(5120, 1792): 58, (1280, 4096): 58, (1024, 5120): 58}
    generator=torch.Generator(device=device).manual_seed(28681)
    f=_open68()
    todo=[];bits=[]
    with gpu_sync_allowed(),torch.inference_mode():
        for layer in model.modules():
            split=getattr(layer,'_p102_split',0)
            if not split:continue
            w=layer.weight;ws=layer.weight_scale
            k,n=w.shape
            if (k,n)not in usable:continue
            if (split!=SPLITS[k,n]or not w.is_contiguous()or not ws.is_contiguous()or
                w.dtype!=torch.float8_e4m3fn or ws.dtype!=torch.uint8 or ws.numel()*32!=w.numel()
                or w.data_ptr()%16 or not w.is_cuda or ws.device!=w.device):continue
            opt=usable[k,n]
            slot=(w.data_ptr(),ws.data_ptr(),k,n)
            s=ws.view(n//32,2,k//32,16)
            ok=(s>=23).all()&(s<=133).all()&(s==s[:,:,:,:1]).all()
            if opt&32:ok=ok&(s[:,0]==s[:,1]).all()
            bits.append(ok);todo.append((slot,opt))
        allowed=torch.stack(bits).cpu().tolist()if bits else[]
        pairs=[]
        for ((slot,opt),yes) in zip(todo,allowed):
            if yes:pairs.append((slot,opt))
        # Recheck all accepted shapes with independent deterministic activations.
        tests=[];lut=dict(pairs)
        for layer in model.modules():
            if not getattr(layer,'_p102_split',0):continue
            w=layer.weight;ws=layer.weight_scale;k,n=w.shape
            opt=lut.get((w.data_ptr(),ws.data_ptr(),k,n))
            if opt is None:continue
            for m in range(4,9):
                x=torch.randn((m,k),device=device,dtype=torch.bfloat16,generator=generator)
                x[:,0:32]=1.75;x[:,32:64]=-0.
                tests.append(_allow68(f,source,x,w,ws,n,k,m,opt))
        successful=bool(tests)and bool(torch.stack(tests).all().item())
        group=get_tp_group()
        val=torch.tensor([int(successful)],dtype=torch.int32,device='cpu')
        dist.all_reduce(val,op=dist.ReduceOp.MIN,group=group.cpu_group)
        if not int(val.item()):
            log.warning('p102 dense68 native fallback')
            return
    _slots68=lut;_pipeline68=f
    log.info('p102 dense68 available=%d selected=%d tests=%d',len(bits),len(_slots68),len(tests))

_alt17=None
def select17(model,device):
    import os
    from vllm.logger import init_logger
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    from vllm.distributed import get_tp_group
    import torch.distributed as dist
    global _alt17
    if os.getenv('P102_INLINE17')!='1'or _alt17 is not None:return
    log=init_logger('vllm.mx17')
    group=get_tp_group()
    if group.world_size!=8 or torch.cuda.get_device_capability(device)!=(8,9):return
    lib=c.CDLL(str(Path(__file__).with_name('libmx9.so')))
    alternative=lib.mx9
    native=kernel()
    alternative.argtypes=native.argtypes
    alternative.restype=native.restype
    counts={};g=torch.Generator(device=device).manual_seed(170921)
    ok=True;flags=[]
    with gpu_sync_allowed(),torch.inference_mode():
        for _,layer in model.named_modules():
            p=getattr(layer,'_p102_split',0)
            if not p:continue
            w=layer.weight;s=layer.weight_scale
            k,n=w.shape
            if (k,n)not in SPLITS:continue
            assert SPLITS[k,n]==p and w.is_contiguous()and s.is_contiguous() and s.numel()*32==w.numel()
            assert w.dtype==torch.float8_e4m3fn and s.dtype==torch.uint8
            counts[k,n]=counts.get((k,n),0)+1
            for m in range(4,9):
                x=torch.randn((m,k),device=w.device,dtype=torch.bfloat16,generator=g)
                x[:,0]=1.75;x[:,32:64]=0.
                a=x.new_empty((m,n));b=torch.empty_like(a)
                stream=torch.cuda.current_stream(w.device).cuda_stream
                for dest,op,kind in [(a,native,1),(b,alternative,2)]:
                    error=op(x.data_ptr(),None,w.data_ptr(),s.data_ptr(),dest.data_ptr(),m,n,k,p,kind,stream)
                    if error:raise RuntimeError('MX17 projection test failed '+str(error))
                flags.append((a.view(torch.int16)==b.view(torch.int16)).all()&torch.isfinite(a).all())
        ok=set(counts)==set(SPLITS) and min(counts.values())>=40 and bool(torch.stack(flags).all().item())
        cpu=torch.tensor([int(ok)],device='cpu',dtype=torch.int32)
        dist.all_reduce(cpu,op=dist.ReduceOp.MIN,group=group.cpu_group)
        if not int(cpu.item()):
            log.warning('p102 inline17 no change counts=%s',counts)
            return
    _alt17=alternative
    _boot68(model,device,alternative,log)
    log.info('p102 inline17 verified projections=%d shapes=%s',len(flags),counts)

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
    alt=_alt17 is not None and xs is None and 4<=m<=8
    if alt and _pipeline68 is not None:
        opt=_slots68.get((w.data_ptr(),ws.data_ptr(),k,n))
        if opt is not None and x.data_ptr()%8==0:
            if k==1024 and n==5120 and opt==58 and m in (4,5,6):
                from vllm_sm80.distributed.p102_issue176 import post
                if post(x,w,ws,y,opt,m):return y
            err=_pipeline68(x.data_ptr(),w.data_ptr(),ws.data_ptr(),y.data_ptr(),m,k,n,opt,
                            torch.cuda.current_stream(x.device).cuda_stream)
            if err:raise RuntimeError('dense projection failed')
            return y
    call=_alt17 if alt else kernel()
    err=call(x.data_ptr(),xs.data_ptr()if xs is not None else 0,
                 w.data_ptr(),ws.data_ptr(),y.data_ptr(),m,n,k,split,2 if alt else 1,torch.cuda.current_stream(x.device).cuda_stream)
    if err:raise RuntimeError(f'p102 mx89 CUDA status {err}')
    return y

def _fake(x,xs,w,ws,split):
    return x.new_empty((x.shape[0],w.shape[1]),dtype=torch.bfloat16)

direct_register_custom_op('p102_mx89',op_func=_mx89,fake_impl=_fake)
