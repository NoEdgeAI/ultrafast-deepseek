"""TP8 DSv4.1 MXFP4 small verification path. The 288 effective columns
and all target scales stay unchanged. A layout is used only after an
on-device reference check on that expert tensor. Other models stay native.
"""
import os as _os23
_MIN23=2 if _os23.getenv('P102_NARROW23')=='trial' else 4
import ctypes as ct, os,torch
from pathlib import Path
from vllm import _custom_ops as ops
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.logger import init_logger
log=init_logger(__name__)
state=None

class Runner:
    def __init__(self,device):
        lib=ct.CDLL(str(Path(__file__).with_name('libshort.so')))
        self.gemm=lib.gemm
        self.gemm.argtypes=[ct.c_void_p]*10+[ct.c_int]*5+[ct.c_void_p]
        self.gemm.restype=ct.c_int
        self.init=lib.init8
        self.init.argtypes=[ct.c_void_p]*6+[ct.c_int]*2+[ct.c_void_p]
        self.init.restype=ct.c_int
        self.temp=torch.empty(2**21,device=device,dtype=torch.float32)
        self.locks=torch.zeros(512,device=device,dtype=torch.int32)
        self.ready=set()
        self.calls=0
        self.seen=set()
    def quantize(self,x,top,threads=256,w1=None,w2=None):
        tokens=len(x);q=torch.empty_like(x)
        count=6*tokens
        table=torch.empty((count*9+1,),device=x.device,dtype=torch.int32)
        sorted_ids=table[:count*8]
        experts=table[count*8:count*9]
        used=table[count*9:]
        from vllm_sm80.distributed import p102_history18
        args=(top.data_ptr(),sorted_ids.data_ptr(),experts.data_ptr(),used.data_ptr(),
                     x.data_ptr(),q.data_ptr(),tokens,threads,torch.cuda.current_stream(x.device).cuda_stream)
        rc=p102_history18.init_or_use(self.init,args,w1,w2)
        if rc:raise RuntimeError(f'MXFP8 route status {rc}')
        return q,sorted_ids,experts,used
    def compute(self,x,w1,w2,s1,s2,router,idx,target,sh,act,threads=256,side=5):
        from vllm.model_executor.layers.fused_moe.activation import deepseek_v41_swiglu_router_weight_mxfp8
        m=x.size(0)
        idx=idx.int().contiguous()
        assert 1<=m<=8 and idx.shape==(m,6) and x.shape==(m,5120)
        assert x.is_contiguous() and x.dtype==target.dtype==torch.bfloat16
        assert x.data_ptr()%16==0 and idx.data_ptr()%4==0
        sx,order,tile,used=self.quantize(x,idx,threads,w1,w2)
        intermediate=sh.flatten()[:m*6*640].view(m*6,640)
        hidden=act.flatten()[:m*6*320].view(m*6,320)
        outputs=sh.flatten()[:m*6*5120].view(m*6,5120)
        from .. import p102_joint
        outputs=p102_joint.route(target,outputs)
        stream=torch.cuda.current_stream(x.device).cuda_stream
        params=[p.data_ptr()for p in (self.temp,self.locks,order,tile,used,router)]
        if _MIN23==2 and m in (2,3):
            from vllm_sm80.distributed import p102_small23
            _up23=p102_small23.first(self,m)
        else:_up23=self.gemm
        from . import p102_scales24 as _scales24
        _up23,side,_dn24,_dmode24=_scales24.pick(w1,w2,s1,s2,m,_up23,self.gemm,side)
        from .p102_fold46 import maybe46
        if not maybe46(sx,w1,s1,intermediate,hidden,self.temp,router,params,m,side,stream,_up23,_scales24.control,s2):
            rc=_up23(sx.data_ptr(),w1.data_ptr(),s1.data_ptr(),intermediate.data_ptr(),*params,m,640,5120,6,side,stream)
            if rc:raise RuntimeError(f'Marlin gate status {rc}')
            deepseek_v41_swiglu_router_weight_mxfp8(hidden,intermediate,router,10.0)
        from vllm_sm80.distributed import p102_columns22 as _columns
        current=(hidden,w2,s2,self.temp,self.locks,order,tile,used,router)
        if not _columns.run(p102_joint.active,x,outputs,current):
            rc=_dn24(hidden.data_ptr(),w2.data_ptr(),s2.data_ptr(),outputs.data_ptr(),*params,m*6,5120,320,1,_dmode24,stream)
            if rc:raise RuntimeError(f'Marlin down status {rc}')
            _columns.certify(x,outputs,current)
        if p102_joint.needs_sum(outputs):
            ops.moe_sum(outputs.view(m,6,5120),target)
        return target
    def smoke(self,x,w1,w2,s1,s2,v,i,threads=256,side=5):
        return self.compute(x,w1,w2,s1,s2,v,i,torch.empty_like(x),x.new_empty((len(x)*6,5120)),
                          x.new_empty((len(x)*6,320)),threads,side)

def enable(w1,w2,s1,s2):
    global state
    if (os.getenv('P102_COMPACT')!='1' or w1.shape!=(384,320,1280) or w2.shape!=(384,20,10240)
        or s1.shape!=(384,160,640) or s2.shape!=(384,10,5120) or w1.dtype!=w2.dtype
        or w1.dtype!=torch.int32 or s1.dtype!=s2.dtype or s1.dtype!=torch.float8_e8m0fnu
        or not all(z.is_contiguous() and z.is_cuda for z in (w1,w2,s1,s2))):return
    from vllm.model_executor.layers.fused_moe.experts import marlin_moe as M
    if state is None:state=Runner(w1.device)
    key=(w1.data_ptr(),w2.data_ptr())
    if key in state.ready:return
    view=w1.view(384,320,2,5,32,4)
    with gpu_sync_allowed():
        # Detect any incompatible layout or genuine nonzero weights before editing.
        if bool(w2[:,18:].count_nonzero()) or bool(view[:,:,:,4,:,2:].count_nonzero()):
            log.warning('p102: skipping unrecognized expert padding')
            return
        seed=917903+len(state.ready)*33071
        gen=torch.Generator(device=w1.device).manual_seed(seed)
        def native(x,v,i):
            def reduce(y,dest,ids,emap):
                ops.moe_sum(y,dest)
                return dest
            return M.fused_marlin_moe(x,w1,w2,None,None,s1,s2,v,i,M.scalar_types.float4_e2m1f.id,
                global_num_experts=384,moe_sum=reduce,mxfp8_activation=True,router_weight_before_fc2_quant=True,
                activation_config=M.ApplyMoEActivationConfig(clamp_limit=10))
        tests=[]
        base_m=4090 if len(state.ready)%8==0 else 320
        for m in (1,2,3,4,5,6,7,8,base_m):
            x=torch.randn((m,5120),device=w1.device,dtype=torch.bfloat16,generator=gen)
            v=torch.rand((m,6),device=w1.device,dtype=torch.float32,generator=gen)
            i=torch.rand((m,384),device=w1.device,generator=gen,dtype=torch.float32).topk(6,dim=1).indices.int()
            tests.append((x,v,i,native(x,v,i)))
        view[:,:,0,4,:,2:].copy_(view[:,:,1,4,:,:2])
        for x,v,i,ref in tests:
            y=state.smoke(x,w1,w2,s1,s2,v,i)if _MIN23<=len(x)<=8 else native(x,v,i)
            if not torch.equal(ref.view(torch.int16),y.view(torch.int16)):
                view[:,:,0,4,:,2:].zero_()
                log.warning('p102: retained original expert path, validation m=%d failed',len(x))
                return
        state.ready.add(key)
        if len(state.ready)in (1,40):
            log.info('p102: checked and packed %d MXFP4 layers, nine exact cases each',len(state.ready))

def dispatch(layer,x,w1,w2,router,idx,target,cache13,cache2,expert_map,on_input,activation):
    if (state is None or not _MIN23<=x.size(0)<=8 or w1.shape!=(384,320,1280)
        or idx.shape!=(x.size(0),6) or expert_map is not None or on_input
        or not layer.router_weight_before_fc2_quant or layer._lora_context is not None
        or layer.w1_bias is not None or layer.w2_bias is not None
        or layer.activation_config is None or layer.activation_config.clamp_limit!=10.
        or activation.name!='SILU' or not x.is_contiguous() or x.dtype!=torch.bfloat16
        or idx.dtype not in (torch.int32,torch.int64,torch.uint32)
        or router.dtype!=torch.float32 or not router.is_contiguous()
        or target.shape!=x.shape or not target.is_contiguous()
        or cache13.numel()<x.size(0)*6*5120 or cache2.numel()<x.size(0)*6*320
        or not cache13.is_contiguous() or not cache2.is_contiguous()
        or cache13.dtype!=x.dtype or cache2.dtype!=x.dtype
        or (w1.data_ptr(),w2.data_ptr())not in state.ready):return False
    state.compute(x,w1,w2,layer.w1_scale,layer.w2_scale,router,idx,target,cache13,cache2)
    if x.size(0) not in state.seen:
        state.seen.add(x.size(0))
        log.info('p102: compact MXFP4 active for m=%d',x.size(0))
    return True
