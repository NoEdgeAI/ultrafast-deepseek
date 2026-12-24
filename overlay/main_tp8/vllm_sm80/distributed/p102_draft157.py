"""Scoped DSpark reads for captured one-request seven-row queries.
Use the identical 8-stripe legacy reduction and the same stream. The
only extra work in a qualified projection is a read of immutable tensors.
No branch reads tokens, predicted outputs, or target probabilities."""
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes as c
import torch
from vllm.logger import init_logger
from . import p102_look16 as look
from . import p102_lane22 as lane
log=init_logger("vllm.draft157")
_scope=ContextVar("p102_draft157",default=None)
_seen=set()
def address(block,following,device):
    try:
        material=look.weights16(block,following)
        dims=[(5120,1792),(1280,4096)]if following else[(128,5120),(5120,576),(288,5120)]
        tensors=[];keep=[]
        for index,(item,shape)in enumerate(zip(material,dims,strict=True)):
            router=not following and index==0
            x=getattr(item,'_p102_gate25',item.weight)if router else item.weight
            # Hints never access the numerical router's result. Skip an
            # unfamiliar representation and leave the old path available.
            if (not x.is_cuda or x.device!=device or x.requires_grad or
                not x.is_contiguous()or tuple(x.shape)!=shape or x.data_ptr()%128 or
                x.dtype!=(torch.bfloat16 if router else torch.float8_e4m3fn)):return None
            tensors.append(x)
            if not router and not following:
                s=item.weight_scale
                if (s is None or s.device!=device or not s.is_contiguous()or s.dtype!=torch.uint8 or
                    s.numel()*32!=x.numel()or s.data_ptr()%128):return None
                keep.append(s)
        state=tensors+keep
        view=look.group16(state)
        return view,tuple((t,t.data_ptr(),t.numel()*t.element_size())for t in state),48 if following else 128
    except (AttributeError,RuntimeError,TypeError,ValueError,AssertionError):return None
def table(net,device):
    layers=net.layers
    if len(layers)!=3:return None
    out=[]
    for idx,layer in enumerate(layers):
        out.append(address(layer,False,device))
        out.append(address(layers[idx+1],True,device)if idx<2 else None)
    return out
@contextmanager
def frame(spec,n,rows):
    chosen=getattr(spec,'_r11_active',None)
    bus=lane._registered22
    if (chosen is None or not getattr(chosen,'aligned',False) or n!=1 or rows!=7 or
         bus is None or getattr(bus,'device22',None)is not None or
         not torch.cuda.is_current_stream_capturing()):
        yield
        return
    if _scope.get()is not None:raise RuntimeError('nested draft query')
    if not hasattr(spec,'_p102_read157'):
        spec._p102_read157=table(spec.model.model,bus.device)
    data=spec._p102_read157
    if data is None:
        yield
        return
    current=torch.cuda.current_stream(bus.device)
    x=[data,0,current.cuda_stream,bus,0]
    mark=_scope.set(x)
    try:yield
    finally:_scope.reset(mark)
    if x[1] not in (0,6):raise RuntimeError(('unexpected draft reduction count',x[1]))
    sig=(x[1],x[4])
    if sig not in _seen:
        _seen.add(sig);log.info("p102 draft157 captured reductions=%d hints=%d",*sig)
def issue(bus,src,y,n):
    state=_scope.get()
    if state is None or n!=71680:return None
    data,i,st,owner,_=state
    if owner is not bus or i>=6:raise RuntimeError('invalid draft buffer')
    state[1]+=1
    if data[i]is None:return None
    h=look.state
    if h is None or not getattr(bus,'transport22',None)or not hasattr(h,'mode22'):return None
    off,seq,plan=bus.staged[n]
    # Plan 41, one unmodified GPU-local lookback fence per stripe.
    if (plan.nr,plan.nw,plan.send,plan.recv,plan.threads,plan.algorithm,plan.tuning)!=(8,0,8,1,256,41,1):return None
    if not torch.cuda.is_current_stream_capturing()or torch.cuda.current_stream(bus.device).cuda_stream!=st:
        raise RuntimeError('changed draft CUDA stream')
    view,tensors,blocks=data[i]
    if any(t.data_ptr()!=ptr or t.numel()*t.element_size()!=length for t,ptr,length in tensors):
        raise RuntimeError('stale draft read')
    if any(t.device!=bus.device or not t.is_contiguous()or t.dtype!=torch.bfloat16 or
            t.numel()!=35840 or t.data_ptr()%16 for t in (src,y)):return None
    offset,ticket=bus.extra22[n]
    control=lane.Control()
    control.host=bus.dev_base+offset
    control.epoch=ticket.data_ptr()
    control.enabled=h.mode22.data_ptr()
    state[4]+=1
    return bus.transport22(src.data_ptr(),None,y.data_ptr(),bus.dev_base+off,seq.data_ptr(),bus.rank,
             n,st,plan,0,c.byref(view),7,blocks,h.mode22.data_ptr(),None,c.byref(control))

