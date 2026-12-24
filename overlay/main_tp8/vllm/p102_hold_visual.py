"""Keep one immutable vision weight slab for consecutive image encoder batches.
No image data, prompts, or hidden states are retained here. Release on a
non-encoder batch, request retirement, next admission or an inactive plan.
A stream or tensor-version change forces a new copy.
"""
import os
import torch
state=None
class Window:
    def __init__(self,request,number):
        self.key=request;self.count=number
        self.buffers=None
        self.source=None;self.stream=None
        self.loaded=0;self.hits=0
    def clear(self):
        self.buffers=None;self.source=None;self.stream=None
def plan(req):
    options=getattr(getattr(req,'sampling_params',None),'extra_args',None)or{}
    enabled=options.get('p102_keep_vit20')
    if enabled is None:enabled=int(os.path.isfile(os.environ.get('P102_KEEP_VISION_PLAN','')))
    if type(enabled)is not int or enabled not in(1,2)or 'p102_lab'in options:return None
    features=req.mm_features
    if not features or len(features)<2 or len(features)>384 or any(q.modality!='image'for q in features):return None
    if enabled==1 and req.prompt_len>327680:return None
    return Window(req.req_id,len(features))
def admit(req):
    global state
    if state is not None:state.clear();state=None
    state=plan(req)
def step(scheduled):
    if state is not None and not scheduled.get(state.key):
        state.clear()
def finish(key):
    global state
    if state is None or state.key!=key:return
    l,h=state.loaded,state.hits
    state.clear();state=None
    if h:
        from vllm.logger import init_logger
        init_logger('vllm.image_storage').info('R18 repeated native slabs uploads=%d reused=%d',l,h)
def obtain(book,device):
    buf=state
    stash=book[1]
    if buf is None:
        return {k:slab.to(device=device,non_blocking=True)for k,slab in stash.items()}
    stream=torch.cuda.current_stream(device)
    if (buf.buffers is not None and buf.source is book and
        buf.stream==stream.cuda_stream and all(t.device==device for t in buf.buffers.values())):
        buf.hits+=1
        return dict(buf.buffers)
    buf.clear()
    value={k:slab.to(device=device,non_blocking=True)for k,slab in stash.items()}
    buf.stream=stream.cuda_stream;buf.source=book;buf.buffers=dict(value)
    buf.loaded+=1
    return value
