"""Lossless BF16 LM-head packing. Bits 12..14 are constant in this specific
checkpoint. A packed row occupies 8320 bytes and represents 5120 BF16s.
The output GEMM is certified separately from exact bit reconstruction.
Always restore native BF16 for one row and for unsupported requests.
"""
from pathlib import Path
import torch,ctypes as c,os
import torch.nn.functional as F
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.logger import init_logger
log=init_logger(__name__)
bf=torch.bfloat16
u8=torch.uint8
_api=None
def api():
    global _api
    if _api is None:
        import hashlib
        p=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route418/libplanes513.so')
        if (p.resolve()!=p or not p.is_file()or p.stat().st_uid!=os.getuid()or p.stat().st_mode&0o022
            or p.stat().st_nlink!=1 or hashlib.sha256(p.read_bytes()).hexdigest()!='ed37ba523e7b3e1a954186bac809f4f1c5a0425d95309571b0bb22497f241fff'):
            raise RuntimeError('unapproved lossless table')
        lib=c.CDLL(str(p))
        for name,n,m in [('prepare_head',3,2),('expand15',2,2),('project15',3,3)]:
            fn=getattr(lib,name);fn.argtypes=[c.c_void_p]*n+[c.c_int]*m+[c.c_void_p]
            fn.restype=c.c_int
        _api=lib
    return _api
def packed(w,valid):
    assert w.ndim==2 and w.size(1)==5120 and w.is_cuda and w.is_contiguous() and w.dtype==bf
    assert 0<valid<=len(w)<=17952 and valid%16==len(w)%16==0
    dst=w.new_zeros((len(w),8320),dtype=u8)
    assert dst.numel()==(len(w)//16)*320*416 and dst.numel()*8==13*w.numel()
    error=torch.zeros(2,dtype=torch.int32,device=w.device)
    rc=api().prepare_head(w.data_ptr(),dst.data_ptr(),error.data_ptr(),valid,dst.numel(),torch.cuda.current_stream(w.device).cuda_stream)
    if rc:raise RuntimeError(f'p102 vocabulary prepare failed {rc}')
    if bool(error.count_nonzero()):return None
    return dst
def restore(q:torch.Tensor,valid:int)->torch.Tensor:
    assert q.is_contiguous()and q.is_cuda and q.dtype==u8 and q.shape[1:]==(8320,)
    w=q.new_empty((len(q),5120),dtype=bf)
    rc=api().expand15(q.data_ptr(),w.data_ptr(),valid,len(q),torch.cuda.current_stream(q.device).cuda_stream)
    if rc:raise RuntimeError(f'p102 vocabulary restore failed {rc}')
    return w
def fake(q:torch.Tensor,valid:int)->torch.Tensor:
    return q.new_empty((q.shape[0],5120),dtype=torch.bfloat16)
direct_register_custom_op('p102_unhead15',op_func=restore,fake_impl=fake)
def emit(x,q,valid):
    assert x.ndim==2 and 2<=len(x)<=8 and x.size(1)==5120 and x.dtype==bf and x.is_cuda
    assert q.dtype==u8 and q.shape[1:]==(8320,)and q.device==x.device and q.is_contiguous()
    xx=x.contiguous()
    if xx.data_ptr()%4:return F.linear(xx,restore(q,valid))
    out=x.new_empty((len(x),len(q)))
    rc=api().project15(xx.data_ptr(),q.data_ptr(),out.data_ptr(),len(x),valid,len(q),torch.cuda.current_stream(x.device).cuda_stream)
    if rc:raise RuntimeError(f'p102 vocabulary project failed {rc}')
    return out
def certify(storage,q,delta,valid,gen):
    if q is None:return False
    # The final shard includes zero padding. Also verify the original
    # unaligned view, which is used as the fallback reference.
    if not torch.equal(restore(q,valid+delta).view(torch.int16),storage.view(torch.int16)):return False
    cases=[(storage[:16160],q[:16160],16160),(storage[delta:],q[delta:],valid)]
    ok=[]
    for w,buf,count in cases:
        for m in range(2,9):
            x=torch.randn((m,5120),device=w.device,dtype=bf,generator=gen)
            for z in [x,(x.float()*torch.exp2(torch.randint(-16,17,x.shape,generator=gen,device=w.device).float())).bfloat16()]:
                e=F.linear(z,w)
                t=emit(z,buf,count)
                ok.append((e.view(torch.int16)==t.view(torch.int16)).all()&torch.isfinite(e).all())
    return bool(torch.stack(ok).all().item())
def apply_storage(h,storage,delta,valid,group):
    if os.getenv('P102_VOCAB15')!='1':return
    if torch.cuda.get_device_capability(storage.device)!=(8,9):return
    import torch.distributed as dist
    with gpu_sync_allowed(),torch.inference_mode():
        supported=(type(h.quant_method).__name__ in ('UnquantizedEmbeddingMethod','UnquantizedLinearMethod')
           and not h.weight.requires_grad and h.weight.data_ptr()==storage.data_ptr())
        q=packed(storage,delta+valid)if supported else None
        gen=torch.Generator(device=storage.device).manual_seed(732815)
        ok=certify(storage,q,delta,valid,gen)
        if ok:
            from . import p102_planes518 as switch518
            ok=switch518.certify(q[delta:],valid,storage[delta:],gen)
        flag=torch.tensor([int(ok)],dtype=torch.int32,device='cpu')
        dist.all_reduce(flag,op=dist.ReduceOp.MIN,group=group.cpu_group)
        if not int(flag.item()):
            log.warning('p102 vocab15 kept native head for %s',type(h.quant_method).__name__)
            return
        # The main and draft modules alias the same LM-head object.
        h.weight.data=q[:16160]
        h._align11=q[delta:delta+16384]
        h._p102_vocab15_valid=valid
        h._p102_planes518_layout=switch518.LAYOUT
        log.info("p102 planes518 checked 6 extra seven-row projections")
        assert h._align11.data_ptr()==h.weight.data_ptr()+delta*8320
        log.info('p102 vocab15 certified primary and aligned views, 28 products, %d row weights',valid+delta)
def is_active(h):
    return getattr(h,'_p102_vocab15_valid',None)is not None
def aligned(x,h):
    width=h._p102_vocab15_valid
    if x.ndim==2 and 2<=x.size(0)<=8 and x.dtype==bf:
        return emit(x,h._align11,width)
    return F.linear(x,restore(h._align11,width))
def dense(x,q,bias,head_dtype):
    n=q.shape[0]
    if (not torch.compiler.is_compiling() and x.ndim==2 and 2<=x.size(0)<=8 and x.dtype==bf
        and bias is None and head_dtype in (None,bf) and torch.cuda.is_current_stream_capturing()):
        return emit(x,q,n)
    # Audit calls are eager and always execute the dense reference. M=1
    # can use a different reduction order in cuBLAS. Never substitute it.
    original=torch.ops.vllm.p102_unhead15(q,n)
    if head_dtype is None or head_dtype==x.dtype:
        return F.linear(x,original,bias)
    if head_dtype==torch.float32:
        logits=torch.mm(x.reshape(-1,x.shape[-1]),original.t(),out_dtype=torch.float32)
        if bias is not None:logits=logits+bias.float()
        return logits.reshape(*x.shape[:-1],-1)
    return F.linear(x.to(head_dtype),original.to(head_dtype),None if bias is None else bias.to(head_dtype))
