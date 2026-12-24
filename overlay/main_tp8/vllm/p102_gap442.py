"""Only ordinary text spans of a cold image request, after the eight-card model
has already built the CED segments. No image processing, sharding, positions, KV,
token identity, scheduler decision or inter-rank collective is changed here.
"""
import os,hashlib,json
KEY='_internal_gap442'
CHOICES={'check':7,'dot':1,'mix':2,'both':3}
current=None
def select(x,family,level,ids,mode,salt):
    if level!=100 or family not in ('frames','visiontools')or not isinstance(ids,(list,tuple)):return salt
    n=len(ids)
    if (not 65536<=n<=1048576 or mode not in CHOICES or 129264 not in ids or
       any(k in x for k in ('p102_aux','p102_lab','p102_private21','p102_flow273','p102_full_prefill','p102_head_key'))
       or x.get('p102_segments',2)!=2 or x.get('p102_modal19',2)!=2 or x.get('p102_mm_reuse',1)!=1):return salt
    x[KEY]=CHOICES[mode]
    return hashlib.sha256(json.dumps(['text-segment-442',x[KEY],salt],ensure_ascii=True,separators=(',',':')).encode()).hexdigest()
def validate(entry,slot):
    params=getattr(entry,'sampling_params',None)
    opts=getattr(params,'extra_args',None)or{}
    mode=opts.get(KEY)
    if (type(mode)is not int or mode not in (1,2,3,7) or slot!=0 or entry.num_computed_tokens!=0 or
        not 65536<=entry.prompt_len<=1048576 or not entry.mm_features or len(entry.mm_features)>384
        or getattr(entry,'prompt_embeds',None)is not None or getattr(params,'temperature',None)!=1.
        or getattr(params,'top_p',None)!=1. or getattr(params,'prompt_logprobs',None)is not None
        or any(k in opts for k in ('p102_lab','p102_private21','p102_flow273','p102_aux','p102_full_prefill','p102_head_key'))
        or opts.get('p102_segments')!=2):return
    ids=entry.prefill_token_ids
    if not isinstance(ids,(tuple,list))or len(ids)!=entry.prompt_len:return
    from vllm.p102_effort416 import detect
    from vllm.p102_stable_choice25 import CONTROL,END
    if detect(ids,CONTROL,END)!=100:return
    # Validate sorted, non-overlapping spans independently of later segmentation.
    spans=[]
    for f in entry.mm_features:
        if getattr(f,'modality',None)!='image':return
        start=int(f.mm_position.offset)
        end=start+int(f.mm_position.length)
        if not 0<=start<end<=len(ids) or not 1<=end-start<=2048 or (spans and start<spans[-1][1]):return
        if ids[start]!=129264 or ids[end-1]!=129264:return
        spans.append((start,end))
    return mode,tuple(spans)
class State:
    def __init__(self,entry,value,rank):
        self.req=entry.req_id
        self.rank=rank
        self.mode,self.spans=value
        self.shadow=self.mode==7
        self.open=False
        self.windows=0;self.events=0;self.skips=0
        self.scores=0;self.checked=0;self.total=0
        self.ordered=[0,0,0,0]
        self.fault=0;self.reserved=0
        self.prompt=entry.prompt_len
    def qualify(self,ib,step):
        self.open=False
        if self.fault or len(step.plan.requests)!=1 or step.plan.num_decoder_tokens or ib.num_reqs!=1:return
        req=step.plan.requests[0]
        parts=getattr(step,'p102_parts',None)
        if (not parts or len(parts)!=2 or not ib.has_prefill or not req.is_prefilling or len(ib.req_ids)!=1
           or ib.req_ids[0]!=self.req or req.slot!=0 or not 3072<=req.query_len<=4090
           or req.start<0 or req.start%2 or req.query_len%2 or step.plan.num_input_tokens!=req.query_len
           or req.start+req.query_len>=req.prefill_len or req.prefill_len>self.prompt):return
        if not (parts[0].left==0 and 0<parts[0].right==parts[1].left<parts[1].right==req.query_len):return
        if any(a<req.start+req.query_len+8 and b>req.start-8 for a,b in self.spans):return
        self.open=True
        self.windows+=1
    def write(self,final=False):
        from vllm.logger import init_logger
        m=self.ordered
        init_logger('vllm.gap442').info("p102 spans442 rank=%d mode=%d final=%d windows=%d dots=%d checked=%d values=%d attention=%d compared=%d words=%d skips=%d errors=%d",
            self.rank,self.mode,int(final),self.windows,self.scores,self.checked,self.total,m[0],m[1],m[2],self.skips+m[3],self.fault)
def begin(entry,slot):
    global current
    current=None
    try:
        value=validate(entry,slot)
    except (TypeError,AttributeError,ValueError,IndexError,KeyError,OverflowError):return
    if value is None:return
    from vllm.distributed import get_tp_group
    g=get_tp_group()
    if g.world_size!=8 or not 0<=g.rank_in_group<8:return
    current=State(entry,value,g.rank_in_group)
    current.write()
def finish(req):
    global current
    if current is not None and current.req==req:
        z=current
        current=None
        z.write(True)
def reset():
    if current is not None:current.open=False
def segment(ib,step):
    if current is None:return
    from vllm import p102_live
    owner=p102_live.active
    if owner is not None and (owner.active or owner.failed):return
    current.qualify(ib,step)
def enabled(kind):
    st=current
    return st if st is not None and st.open and (st.mode&kind)and not st.fault else None
def mix():
    s=enabled(2)
    if s is None:return
    return s.ordered,s.shadow
def report(counts):
    st=current
    if st is None or not st.shadow or counts is not st.ordered:return False
    st.fault+=1
    st.write()
    return True
def suitable(tensors,width):
    import torch
    q,k,w,table,ends,start,cu,out=tensors
    m=len(q)
    if (not 64<=m<=1024 or not 65536<=width<=524288 or
        q.shape!=(m,32,128)or q.dtype!=torch.bfloat16 or not q.is_contiguous() or
        k.ndim!=3 or k.shape[1:]!=(64,68)or not len(k) or k.dtype!=torch.uint8 or
        k.stride(2)!=1 or k.stride(1)!=68 or k.stride(0)<4352 or k.stride(0)%16 or k.data_ptr()%16
        or len(k)*k.stride(0)>=1<<31 or table.ndim!=2 or table.shape[0]!=1 or not 0<table.shape[1]<(1<<27)
        or table.stride(1)!=1 or table.dtype!=torch.int32 or w.shape!=(m,32)or w.stride(1)!=1 or w.stride(0)<32
        or w.stride(0)*m>=1<<31 or w.dtype!=torch.float32 or out.shape!=(m,width)or out.stride(1)!=1 or
        out.stride(0)<width or out.stride(0)*m>=1<<31 or out.dtype!=torch.float32 or cu is None or
        cu.dtype!=torch.int32 or cu.numel()!=2 or not cu.is_contiguous()or not q.is_cuda or not all(
            u is not None and u.dtype==torch.int32 and u.shape==(m,)and u.is_contiguous()for u in (ends,start))):
        return False
    return (all(t.device==q.device for t in tensors)and not torch.cuda.is_current_stream_capturing()
            and torch.cuda.get_device_capability(q.device)==(8,9))
def attempt(tensors,width):
    st=enabled(1)
    if st is None:return None
    if not suitable(tensors,width):
        st.skips+=1
        return None
    if st.shadow:return (st,tensors,width)
    launch(st,tensors,width)
    return True
def launch(st,tensors,width):
    from vllm.p102_dispatch322 import entry
    import torch
    q,k,w,tab,ends,start,cu,out=tensors
    m=len(q)
    window=min(32768,((width+255)//256)*256)
    size=window*389+4228*m+4
    # No scratch survives a launch. All indexing and projection run on the caller's own stream.
    if size>18*1024**2:raise RuntimeError('unexpected index scratch')
    scratch=torch.empty(size,dtype=torch.uint8,device=q.device)
    params=(m,width,k.size(1),tab.size(1),k.size(0),k.stride(0),w.stride(0),out.stride(0),window,19)
    ret=entry()(*(v.data_ptr()for v in tensors),scratch.data_ptr(),None,*params,torch.cuda.current_stream(q.device).cuda_stream)
    if ret:raise RuntimeError(('signed row status',ret))
    st.scores+=1
def compare(ticket):
    st,tensors,width=ticket
    if st.fault:return
    import torch
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    q,k,w,tab,ends,start,cu,out=tensors
    # The shadow writes only bounded private rows and never feeds a model operation.
    # Group kernels have no reduction across rows. Compare the exact native bit pattern,
    # including forbidden cells. Preserve the original computation on every comparison.
    chunk=max(1,min(128,(24*1024**2)//(4*width)))
    temp=torch.empty((chunk,width),dtype=torch.float32,device=out.device)
    with gpu_sync_allowed():
        for first in range(0,len(q),chunk):
            end=min(len(q),first+chunk)
            s=slice(first,end);a=temp[:end-first]
            launch(st,(q[s],k,w[s],tab,ends[s],start[s],cu,a),width)
            if not torch.equal(a.view(torch.int32),out[s].view(torch.int32)):
                st.fault+=1;st.write();return
            st.checked+=1
            st.total+=a.numel()
