"""Read the unchanged row-major BF16 router on short singleton decode graphs.
Use the same sixteen K partitions and nearest-even FP32 reduction as cuBLAS.
Every target router must pass the native comparison before capture."""
import os as _os23
_MIN23=2 if _os23.getenv('P102_NARROW23')=='trial' else 4
from pathlib import Path
import torch,ctypes as c,os,re
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.logger import init_logger
logger=init_logger(__name__)
state=None
class Kernel:
    def __init__(self,device):
        self.lib=c.CDLL(str(Path(__file__).with_name('libdirect.so')))
        self.gemm=self.lib.multi;self.output=self.lib.output14
        self.gemm.argtypes=[c.c_void_p]*4+[c.c_int]*4+[c.c_void_p]
        self.output.argtypes=[c.c_void_p]*2+[c.c_int]*3+[c.c_void_p]
        self.gemm.restype=self.output.restype=c.c_int
        self._row25={}
        self._gem25=None
        if os.getenv('P102_GATE25')=='packed':
            import hashlib
            path=Path(__file__).resolve().with_name('libgatepacked25.so')
            if (path.resolve()!=path or path.stat().st_uid!=os.getuid()or path.stat().st_mode&0o022 or
                hashlib.sha256(path.read_bytes()).hexdigest()!='af207e7cefb48c141a352a6521ac6f6dfc38e8c56798f7415c46f884925f569f'):
                raise RuntimeError('invalid packed gate object')
            self._gem25=c.CDLL(str(path)).multi
            self._gem25.argtypes=self.gemm.argtypes
            self._gem25.restype=c.c_int
        self.layers={};self.used=set();self.counters=[0]*9
        self.monitor=(5,36)
        self.flag=torch.zeros(1,dtype=torch.int32,device=device)
        self.saved=torch.zeros((2,98320),dtype=torch.uint8,device=device)
    def compute(self,w,x):
        m=x.size(0)
        assert _MIN23<=m<=8 and x.is_contiguous() and w.is_contiguous()and x.shape==(m,5120)
        assert w.shape==(384,5120) and x.device==w.device and w.dtype==x.dtype==torch.bfloat16
        stream=torch.cuda.current_stream(x.device).cuda_stream
        tmp=x.new_empty((61440,),dtype=torch.float32)
        out=x.new_empty((m,384),dtype=torch.float32)
        if self._gem25 is not None:
            y=self._row25[w.data_ptr()]
            assert y.shape==w.shape and y.is_contiguous()and y.dtype==w.dtype and y.device==w.device
            rc=self._gem25(x.data_ptr(),y.data_ptr(),None,tmp.data_ptr(),m,384,5120,32,stream)
        else:
            rc=self.gemm(x.data_ptr(),w.data_ptr(),None,tmp.data_ptr(),m,384,5120,16,stream)
        if rc:raise RuntimeError(f'P102 gate gemm code {rc}')
        rc=self.output(tmp.data_ptr(),out.data_ptr(),m,384,32,stream)
        if rc:raise RuntimeError(f'P102 gate output code {rc}')
        return out
    def save(self,i,x,y):
        from vllm.models.deepseek_v4_1.nvidia.p102_mat14 import api
        t=self.monitor.index(i)
        rc=api().snap14(self.flag.data_ptr(),self.saved[t].data_ptr(),x.data_ptr(),y.data_ptr(),
                        len(x),5120,torch.cuda.current_stream(x.device).cuda_stream)
        if rc:raise RuntimeError(f'P102 gate capture code {rc}')
    def validate(self,g):
        checks=[]
        for layer in self.layers.values():
            if not layer.allow_cublas_router_gemm or layer.weight.shape!=(384,5120)or layer.weight.dtype!=torch.bfloat16 or not layer.weight.is_contiguous():return False
            if self._gem25 is not None:
                w=layer.weight
                assert w.data_ptr()not in self._row25 and not w.requires_grad
                y=w.view(24,2,8,320,2,4,2).permute(0,3,2,5,4,1,6).contiguous().view(384,5120)
                inv=y.view(24,320,8,4,2,2,2).permute(0,5,2,1,4,3,6).reshape_as(w)
                checks.append((inv.view(torch.int16)==w.view(torch.int16)).all())
                self._row25[w.data_ptr()]=y
            for m in range(_MIN23,9):
                x=torch.randn((m,5120),device=layer.weight.device,generator=g,dtype=torch.bfloat16)
                for v in (x,(x.float()*torch.exp2(torch.randint(-8,9,x.shape,device=x.device,generator=g).float())).bfloat16()):
                    expected=torch.mm(v,layer.weight.T,out_dtype=torch.float32)
                    observed=self.compute(layer.weight,v)
                    if m>=4:
                        from vllm import p102_exec119 as branch
                        branch.check_gate(self,layer,v,observed)
                    checks.append((observed.view(torch.int32)==expected.view(torch.int32)).all())
        return bool(torch.stack(checks).all().item())
    def review(self,b):
        from vllm import p102_observe as obs
        m=b.num_tokens
        if b.has_prefill or not 4<=m<=8 or self.counters[m]>=16:return
        results=[]
        for t,i in enumerate(self.monitor):
            if (i,m)not in self.used:continue
            d=self.saved[t];hdr=d[:16].view(torch.int32)
            x=d[16:16+m*10240].view(torch.bfloat16).view(m,5120)
            y=d[81936:81936+m*1536].view(torch.float32).view(m,384)
            ref=torch.mm(x,self.layers[i].weight.T,out_dtype=torch.float32)
            results.append((ref.view(torch.int32)==y.view(torch.int32)).all()&(hdr[0]==m)&(hdr[1]==640*m)&(hdr[2]==96*m)&(hdr[3]==1))
            hdr.zero_()
        if results:
            with gpu_sync_allowed():ok=bool(torch.stack(results).all().item())
            if not ok:raise RuntimeError(f'p102 audit discrepancy gate15 m={m}')
            obs.audit_counts['gate15']=obs.audit_counts.get('gate15',0)+len(results)
            self.counters[m]+=1
def prepare(model,device):
    global state
    if os.getenv('P102_GATE15')!='1' or state is not None or torch.cuda.get_device_capability(device)!=(8,9):return
    from vllm.distributed import get_tp_group
    import torch.distributed as dist
    tp=get_tp_group()
    if tp.world_size!=8:return
    ctx=Kernel(device)
    for name,layer in model.named_modules():
        hit=re.search(r'(?:^|\.)layers\.(\d+)\.ffn\.gate$',name)
        if hit and int(hit[1])<40:ctx.layers[int(hit[1])]=layer
    gen=torch.Generator(device=device).manual_seed(15554)
    with gpu_sync_allowed(),torch.inference_mode():
        good=set(ctx.layers)==set(range(40))and ctx.validate(gen)
        status=torch.tensor([int(good)],dtype=torch.int32,device='cpu')
        dist.all_reduce(status,op=dist.ReduceOp.MIN,group=tp.cpu_group)
        if not status.item():
            logger.warning('p102 gate15 left native routers, detected %d',len(ctx.layers))
            return
        if ctx._gem25 is not None:
            assert len(ctx._row25)==40
            for layer in ctx.layers.values():
                layer._p102_gate25=ctx._row25[layer.weight.data_ptr()]
            logger.info('p102 gate25 verified layers=%d bytes=%d',len(ctx._row25),40*384*5120*2)
        for i,layer in ctx.layers.items():layer._p102_gate15=i
        state=ctx
        logger.info('p102 gate15 certified 40 routers and 400 projections')
def select(label):
    if state is not None:
        state.flag.fill_(int(label=='audit'))
        state.counters=[0]*9
def audit(batch):
    if state is not None:state.review(batch)
def apply(layer,x):
    if state is None or x.ndim!=2 or not x.is_cuda or not _MIN23<=x.size(0)<=8 or x.size(1)!=5120:return
    if x.dtype!=torch.bfloat16 or not x.is_contiguous()or x.data_ptr()%16:return
    from vllm import p102_clock
    if not p102_clock.track or not torch.cuda.is_current_stream_capturing():return
    from vllm.forward_context import get_forward_context
    if not get_forward_context().additional_kwargs.get('p102_decoder_capture'):return
    i=layer._p102_gate15
    assert state.layers[i] is layer
    from vllm import p102_exec119 as branch
    if branch.active():return branch.begin(state,layer,x,i)
    y=state.compute(layer.weight,x)
    if len(x)>=4 and i in state.monitor:state.save(i,x,y)
    key=(i,len(x))
    if key not in state.used:
        state.used.add(key)
        if len(state.used)in (1,40,80,120,160,200):
            logger.info('p102 gate15 captured pairs=%d',len(state.used))
    return y
