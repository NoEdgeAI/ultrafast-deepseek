"""Fuse the 6-to-1 FP32 sum, BF16 shared add and staged host reduction.
Only the native TP8 DS411214 route is eligible. New call sites run the exact
reference once per layer and shape on all ranks before any captured shortcut.
"""
from __future__ import annotations
import os as _os23
_MIN23=2 if _os23.getenv('P102_NARROW23')=='trial' else 4
import torch,os,ctypes as c
from pathlib import Path
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.distributed import get_tp_group
from vllm import p102_clock as timing
from vllm_sm80.distributed.p102_wave import Plan
import torch.distributed as dist
log=init_logger(__name__)
# Per-process. One synchronous call stack at capture, one stream at replay.
active=None
scratch=None
checked=set()
disabled=set()
captured=set()
api=None
cfg=int(os.environ.get('P102_JOINT12','0'))
def opening(owner,x):
    global active,scratch,api
    if (cfg not in (1,6) or not timing.track or active is not None or x.ndim!=2 or x.dtype!=torch.bfloat16
        or not x.is_cuda or x.shape[1]!=5120 or not _MIN23<=len(x)<=8 or not x.is_contiguous()or
        owner.routed_scaling_factor!=1. or owner.routed_output_transform is not None
        or owner.shared_experts is None or owner._fused_output_is_reduced or owner.do_naive_dispatch_combine
        or owner.moe_config.skip_final_all_reduce or owner.moe_config.is_sequence_parallel
        or owner.moe_config.tp_size!=8 or owner.moe_config.pcp_size!=1):
        return None
    key=(id(owner),len(x))
    if key in disabled:return None
    graph=torch.cuda.is_current_stream_capturing()
    if graph and key not in checked:return None
    if not graph and key in checked:return None
    tp=get_tp_group()
    bus=getattr(tp.device_communicator,'ds1214_host_ar',None)
    if (tp.world_size!=8 or bus is None or not bus.should_host_ar(x)
        or x.numel()*2 not in getattr(bus,'staged',{})):return None
    if api is None:
        lib=c.CDLL(str(Path(__file__).with_name('libjoint.so')))
        api=lib.joint_reduce
        api.argtypes=[c.c_void_p]*6+[c.c_int,c.c_int,c.c_void_p,Plan,c.c_int]
        api.restype=c.c_int
        scratch=torch.empty((8,6,5120),device=x.device,dtype=torch.bfloat16)
    active=Ticket(key,tp,bus,graph)
    return active
class Ticket:
    def __init__(self,key,group,bus,graph):
        self.key,self.group,self.bus,self.graph=key,group,bus,graph
        self.dest=None
        self.tiles=None
        self.stream=torch.cuda.current_stream()
    def redirect(self,target,backup):
        if cfg!=6 or self.tiles is not None or tuple(target.shape)!=(self.key[1],5120) or target.data_ptr()%16:return backup
        if torch.cuda.current_stream()!=self.stream:return backup
        self.tiles=scratch[:len(target)].view(len(target)*6,5120)
        self.dest=target
        return self.tiles
def route(target,orig):
    if active is not None:return active.redirect(target,orig)
    return orig
def needs_sum(tiles):
    return active is None or not active.graph or active.tiles is not tiles
def launch(t,x,shared,k):
    bus=t.bus
    m=t.key[1];size=m*10240
    off,seq,plan=bus.staged[size]
    assert plan.algorithm in (41,44)
    out=getattr(t,'direct193',None)
    if out is None:out=torch.empty_like(shared)
    elif (k!=6 or not t.graph or t.tiles is not x or out.shape!=shared.shape or out.dtype!=shared.dtype
          or out.device!=shared.device or out.data_ptr() in (shared.data_ptr(),x.data_ptr())
          or not torch.cuda.is_current_stream_capturing()):
        raise RuntimeError('wrong direct reduction target')
    if timing.track:timing.arstart('joint'+str(k),m)
    from vllm_sm80.distributed import p102_look16
    result=0
    if not p102_look16.issue(x,shared,out,bus,bus.staged[size],k):
        if hasattr(t,'direct193'):raise RuntimeError('missing direct reduction consumer')
        result=api(x.data_ptr(),shared.data_ptr(),out.data_ptr(),bus.dev_base+off,bus.host_ptr+off,
               seq.data_ptr(),bus.rank,size,torch.cuda.current_stream(x.device).cuda_stream,plan,k)
    if hasattr(t,'direct193'):raise RuntimeError('unconsumed direct output')
    if result:raise RuntimeError(f'joint reduction status {result}')
    if timing.track:timing.arend()
    bus.calls+=1
    if bus.calls%bus.check_every==0:bus._check_error_flags()
    return out
def finish(t,shared,fused,already):
    global active
    assert t is active
    active=None
    valid=(not already and shared is not None and shared.shape==fused.shape==(t.key[1],5120)
        and fused.is_contiguous()and shared.is_contiguous()and shared.dtype==fused.dtype==torch.bfloat16
        and shared.data_ptr()%16==fused.data_ptr()%16==0 and torch.cuda.current_stream()==t.stream
        and (cfg==1 or (t.tiles is not None and t.dest.data_ptr()==fused.data_ptr())))
    if t.graph:
        if not valid:raise RuntimeError('R12 captured layout differs from its checked eager path')
        result=launch(t,t.tiles if cfg==6 else fused,shared,cfg)
        from vllm_sm80.distributed import p102_columns22 as _columns
        _columns.completed(t)
        first=t.key not in captured
        captured.add(t.key)
        if first and len(captured)in (1,40,80,120,160,200):
            log.info('p102 R12 joint captured count=%d mode=%d',len(captured),cfg)
        return result
    # For an eager warmup every rank still has the original materialized result.
    # A layout that differs on one rank must fall back everywhere.
    ready=torch.tensor([int(valid)],device='cpu',dtype=torch.int32)
    dist.all_reduce(ready,op=dist.ReduceOp.MIN,group=t.group.cpu_group)
    if not int(ready.item()):
        disabled.add(t.key)
        if len(disabled)in (1,40):log.warning('p102 R12 joint skipping layout count=%d',len(disabled))
        return None
    joint=launch(t,t.tiles if cfg==6 else fused,shared,cfg)
    original=t.bus.host_all_reduce(shared+fused)
    with gpu_sync_allowed():same=torch.equal(original.view(torch.int16),joint.view(torch.int16))
    ready.fill_(int(same))
    dist.all_reduce(ready,op=dist.ReduceOp.MIN,group=t.group.cpu_group)
    if not int(ready.item()):
        disabled.add(t.key)
        log.error('p102 joint numeric mismatch on warmup')
        return original
    checked.add(t.key)
    if len(checked)in (1,40,80,120,160,200):
        log.info('p102 R12 joint verified count=%d mode=%d',len(checked),cfg)
    return original
