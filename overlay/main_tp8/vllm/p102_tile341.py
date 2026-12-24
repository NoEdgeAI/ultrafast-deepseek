"""SM89 prefill projections. Only the prevalidated K32 tile layouts run.
Original parameters and the smaller paths remain untouched. The comparison
mode always returns the original result after a bit-for-bit check."""
from pathlib import Path
from functools import lru_cache
import torch,os,ctypes as c,hashlib
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
AUX={
    (1280,16384):(34,34,34),(4096,5120):(34,34,34),
    (5120,2304):(4,4,34),(1152,5120):(4,34,34)}
AM={2048:0,2042:1,4090:2}
MAIN={(1920,5120,1792):4,(1920,1280,4096):4,(2170,1280,4096):4,
    (1920,1024,5120):4,(2170,1024,5120):4,(1920,5120,576):10,(2170,5120,576):22}
@lru_cache(None)
def library():
    f=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route310/libbulk339.so')
    if (f.resolve()!=f or not f.is_file()or f.stat().st_uid!=os.getuid()or f.stat().st_mode&0o022 or f.stat().st_nlink!=1
        or hashlib.sha256(f.read_bytes()).hexdigest()!='c6a550a80aad248b202976dcac6a3b0fce8a7ce6ad7d8eb82bbc156a2b6f4019'):
        raise RuntimeError('MXFP8 prefill module mismatch')
    op=c.CDLL(str(f)).bulk339
    op.argtypes=[c.c_void_p]*6+[c.c_int]*4+[c.c_void_p]
    op.restype=c.c_int
    return op
def roles(m,k,n,split):
    if not split and m in AM and (k,n)in AUX and os.getenv('P102_PEER_RUNTIME')=='1':
        from vllm.models.deepseek_v4_1.nvidia.p102_tower_probe import _peer
        w=_peer
        if (w is None or not w.active or w.depth305>=14 or w.seq>=w.limit or
            w.ctrl.get(47)!=341 or w.ch.strip308 not in (1,2)):return
        if getattr(w,'job341',0)!=w.id:
            w.job341=w.id;w.audit341=[0,0,0,0,0]
        return w,w.audit341,AUX[k,n][AM[m]],w.ch.strip308==2
    if split and (m,k,n)in MAIN and os.getenv('P102_PEER_RUNTIME')!='1':
        from vllm import p102_live
        w=p102_live.active
        if (w is None or not w.active or not w.text274 or w.failed or w.step>=w.limit or w.depth305>=14
            or not getattr(w,'mx341',False)):return
        return w,w.audit341,MAIN[m,k,n],w.check320
def weights(owner,layer,k,n,split,stat):
    a,b=layer.weight,layer.weight_scale
    if not(a.shape==(k,n)and b.shape==(n,k//32)and a.is_contiguous()and b.is_contiguous()and
           a.dtype==torch.float8_e4m3fn and b.dtype==torch.uint8):return
    if split:return a,b
    inp=(a.data_ptr(),b.data_ptr(),k,n)
    if hasattr(layer,'_mx341'):
        stored,w,s=layer._mx341
        if inp!=stored:return
        return w,s
    size=k*n+k//32*n
    if getattr(owner,'reserved341',0)+size>700<<20:return
    from vllm.model_executor.kernels.linear.mxfp8 import mxruntime
    with gpu_sync_allowed(),torch.no_grad():
        if torch.cuda.mem_get_info(a.device)[0]<max(2304<<20,size*6):return
        w,s=mxruntime.store_layout(a.t().contiguous(),b)
        # Round-trip the exact stored representation (including all exponent bytes).
        w0,s0=mxruntime.prefill_layout(w,s)
        if not torch.equal(w0.view(torch.uint8),a.view(torch.uint8))or not torch.equal(s0,b):return
    layer._mx341=(inp,w,s)
    owner.reserved341=getattr(owner,'reserved341',0)+size
    stat[4]+=size
    return w,s
def invoke(x,xs,layer,out,k,n,split):
    m=len(x)
    role=roles(m,k,n,split)
    if role is None:
        if split and (k,n)==(1024,5120) and m in (1920,2170):
            from vllm.p102_late460 import project as postproject460
            return postproject460(x,xs,layer,out)
        return
    owner,counters,arm,shadow=role
    if (torch.cuda.is_current_stream_capturing() or not x.is_cuda or x.shape!=(m,k)or
        xs.shape!=(m,k//32)or x.dtype!=torch.float8_e4m3fn or xs.dtype!=torch.uint8 or
        out.shape!=(m,n)or out.dtype!=torch.bfloat16 or torch.cuda.get_device_capability(x.device)!=(8,9)):
        counters[3]+=1;return
    formed=weights(owner,layer,k,n,split,counters)
    if formed is None:
        counters[3]+=1;return
    w,sw=formed
    if (any(t.device!=x.device or not t.is_contiguous()for t in (x,xs,w,sw,out))
        or x.data_ptr()%4 or w.data_ptr()%16 or sw.data_ptr()%4 or out.data_ptr()%4):
        counters[3]+=1;return
    if split and k==1024 and n==5120 and getattr(owner,"rows380",0):
        from vllm_sm80.distributed import p102_rows380
        if p102_rows380.capture(owner,x,xs,w,sw,layer,shadow):
            return True
    dst=torch.empty_like(out)if shadow else out
    scratch=torch.empty(((m+15)//16)*(k//32)*528,device=x.device,dtype=torch.uint8)
    err=library()(*(t.data_ptr()for t in (x,xs,w,sw,dst,scratch)),m,k,n,arm,torch.cuda.current_stream(x.device).cuda_stream)
    if err:raise RuntimeError(('MXFP8 K32 launch',err))
    counters[0]+=1
    return (dst,counters) if shadow else True
def compare(ticket,out):
    x,counts=ticket
    with gpu_sync_allowed():
        if not torch.equal(x.view(torch.int16),out.view(torch.int16)):raise RuntimeError('K32 projection mismatch')
    counts[1]+=1;counts[2]+=x.numel()
def finish(owner):
    if getattr(owner,'job341',0)==owner.id:
        print('tile341 peer',owner.rank,owner.id,*owner.audit341,getattr(owner,'reserved341',0),flush=True)

