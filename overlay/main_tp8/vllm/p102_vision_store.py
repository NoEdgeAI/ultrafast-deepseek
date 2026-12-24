"""Retain original native encoder parameters on host between visual requests.
One device slab per dtype with aligned views. Does not modify the TP weights,
select any experts or emulate vision with text. CUDA operations use the same
native tower, same hardware device, precision and stream as the original."""
import torch,contextlib,logging
logger=logging.getLogger('vllm.image_storage')
def prepare(model, device):
    if not hasattr(model,'vision')or not hasattr(model,'aligner'):return
    tensors=[p for group in (model.vision,model.aligner)for p in group.parameters()]
    if not tensors or hasattr(model,'_vision_packed'):return
    with torch.no_grad():
        rows={};sizes={}
        for t in tensors:
            if not t.is_cuda or t.numel()==0:continue
            if t.device!=torch.device(device):raise ValueError('unexpected vision location')
            k=t.dtype
            index=sizes.get(k,0)
            rows.setdefault(k,[]).append((t,index,t.numel()))
            sizes[k]=index+(t.numel()+255)//256*256
        host={k:torch.empty(n,dtype=k,device='cpu',pin_memory=True)for k,n in sizes.items()}
        for k,entries in rows.items():
            for t,a,n in entries:
                host[k][a:a+n].view(t.shape).copy_(t.detach(),non_blocking=True)
        torch.cuda.current_stream(device).synchronize()
        for k,entries in rows.items():
            for t,a,n in entries:
                t.data=host[k][a:a+n].view(t.shape)
        model._vision_packed=(rows,host)
        logger.info('R18 host vision ready parameters=%d bytes=%d',sum(map(len,rows.values())),sum(x.nbytes for x in host.values()))

@contextlib.contextmanager
def active(model,device):
    book=getattr(model,'_vision_packed',None)
    if book is None:
        yield
        return
    assert not torch.cuda.is_current_stream_capturing()
    rows,host=book
    from vllm.p102_hold_visual import obtain
    gpu=obtain(book,device)
    try:
        for k,entries in rows.items():
            for t,a,n in entries:t.data=gpu[k][a:a+n].view(t.shape)
        yield
    finally:
        for k,entries in rows.items():
            for t,a,n in entries:t.data=host[k][a:a+n].view(t.shape)
        gpu.clear()
