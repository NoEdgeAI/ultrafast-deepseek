"""Draft layers only. Verify the actual model's full E8M0 data at load
against native Marlin. Leave every other dispatch, sum and alias intact."""
import os,ctypes as c,hashlib,functools
from pathlib import Path
import torch
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.logger import init_logger
from .p102_fold177 import launch_fold
log=init_logger('vllm.draft177')
SHA='0abb980a6124a5891e200fb318ed33376caaae9cc412278bf62a181dfec29c76'
ready=set();seen=set()
@functools.lru_cache(maxsize=1)
def library():
    p=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80/libraw177.so')
    if (p.resolve()!=p or not p.is_file()or p.stat().st_uid!=os.getuid()or
        p.stat().st_mode&0o022 or p.stat().st_nlink!=1 or hashlib.sha256(p.read_bytes()).hexdigest()!=SHA):
        raise RuntimeError('unverified draft operation')
    x=c.CDLL(str(p))
    for name,count in [('up177',4),('down177',5)]:
        fn=getattr(x,name);fn.argtypes=[c.c_void_p]*7+[c.c_int]*count+[c.c_void_p];fn.restype=c.c_int
    return x
def key(w1,w2,s1,s2):
    return w1.data_ptr(),w2.data_ptr(),s1.data_ptr(),s2.data_ptr()
def qualified(w1,w2,s1,s2):
    return (w1.shape==(128,320,1280) and w2.shape==(128,20,10240)
       and s1.shape==(128,160,640) and s2.shape==(128,10,5120)
       and w1.dtype==w2.dtype==torch.int32 and s1.dtype==s2.dtype==torch.float8_e8m0fnu
       and all(v.device==w1.device and v.is_cuda and v.is_contiguous()
        and v.data_ptr()%16==0 for v in (w1,w2,s1,s2)))
def apply(q,w1,w2,s1,s2,p,slots,exp,count,mid,h):
    if (not qualified(w1,w2,s1,s2) or q.shape!=(7,5120) or q.dtype!=torch.bfloat16
        or h.shape!=(21,320)or mid.shape!=(21,640)or mid.dtype!=h.dtype or h.dtype!=q.dtype
        or p.dtype!=torch.float32 or p.shape!=(7,3) or slots.numel()<168 or exp.numel()<21
        or count.numel()!=1 or not slots.dtype==exp.dtype==count.dtype==torch.int32
        or q.data_ptr()%8 or h.data_ptr()%8 or any(not v.is_contiguous()or v.device!=q.device
          for v in (p,q,h,mid,exp,slots,count,w1))):
        raise RuntimeError('unexpected draft layout')
    temp=torch.empty(410000,dtype=torch.float32,device=q.device)
    out=q.new_empty((21,5120));seq=slots.data_ptr(),exp.data_ptr(),count.data_ptr()
    st=torch.cuda.current_stream(q.device).cuda_stream;lib=library()
    a=lib.up177(q.data_ptr(),w1.data_ptr(),s1.data_ptr(),temp.data_ptr(),*seq,7,1,2,2,st)
    if a:raise RuntimeError(('draft up',a))
    launch_fold(mid,h,temp,p,7,16,False)()
    b=lib.down177(h.data_ptr(),w2.data_ptr(),s2.data_ptr(),out.data_ptr(),*seq,7,2,2,1,1,st)
    if b:raise RuntimeError(('draft down',b))
    return out
def certify(w1,w2,s1,s2):
    if not qualified(w1,w2,s1,s2):return False
    k=key(w1,w2,s1,s2)
    if k in ready:return True
    from . import marlin_moe as M
    def reduce(y,dest,idx,e):
        M.ops.moe_sum(y,dest)
        return dest
    dev=w1.device
    if torch.cuda.is_current_stream_capturing():raise RuntimeError('late draft certificate')
    with gpu_sync_allowed(),torch.inference_mode():
        for s in (s1,s2):
            x=s.view(torch.uint8)
            if not bool(((x==0)|((x>=111)&(x<=127))).all()):return False
        gen=torch.Generator(device=dev).manual_seed(1814519+len(ready)*2818)
        for n in (3,11,21):
            x=torch.randn((7,5120),device=dev,dtype=torch.bfloat16,generator=gen)
            p=torch.rand((7,3),device=dev,dtype=torch.float32,generator=gen)
            p*=1.5/p.sum(-1,keepdim=True)
            keys=torch.randperm(128,device=dev,dtype=torch.int32,generator=gen)
            ids=keys[(torch.arange(21,device=dev)%n).view(7,3)].contiguous()
            ref=M.fused_marlin_moe(x,w1,w2,None,None,s1,s2,p,ids,M.scalar_types.float4_e2m1f.id,
                global_num_experts=128,moe_sum=reduce,mxfp8_activation=True,router_weight_before_fc2_quant=True,
                activation_config=M.ApplyMoEActivationConfig(clamp_limit=10.))
            slots,exp,count=M.moe_align_block_size(ids,8,128,None,ignore_invalid_experts=True)
            q=M.mxfp8_quantize_dequantize(x);out=torch.empty_like(ref)
            u=apply(q,w1,w2,s1,s2,p,slots,exp,count,x.new_empty(21,640),x.new_empty(21,320))
            M.ops.moe_sum(u.view(7,3,5120),out)
            if not torch.equal(ref.view(torch.int16),out.view(torch.int16)):
                raise RuntimeError(('draft expert mismatch',n))
    ready.add(k)
    log.info('p102 experts177 certified layers=%d',len(ready))
    return True
def run(q,w1,w2,s1,s2,p,slots,exp,count,mid,h):
    if not torch.cuda.is_current_stream_capturing():return None
    from vllm_sm80.distributed.p102_draft157 import _scope
    if _scope.get()is None:return None
    k=key(w1,w2,s1,s2)
    if k not in ready:return None
    out=apply(q,w1,w2,s1,s2,p,slots,exp,count,mid,h)
    if k not in seen:
        seen.add(k)
        log.info('p102 experts177 captured layers=%d',len(seen))
    return out

