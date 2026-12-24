"""Qualify a *strictly visual-free* initial region, for two existing CED plans.
No changes in the choice of CED boundary, metadata, history or chunk lengths.
Never include an image or its guard region in an auxiliary text transfer.
"""
from pathlib import Path
import hashlib,json,os,stat
ROOT=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80')
REV='530'
KEY='_owner_leading445'
MARGIN=16384
def mode():
    path=ROOT/('before'+REV+'.mode')
    try:
        s=path.lstat()
        if (path.resolve()==path and s.st_uid==os.getuid() and not s.st_mode&0o077 and stat.S_ISREG(s.st_mode)
            and s.st_nlink==1 and 0<s.st_size<12):
            return {b'check\n':1,b'on\n':2}.get(path.read_bytes(),0)
    except (OSError,RuntimeError,ValueError):pass
    return 0
def plan(ids,pics,anchor,params):
    from vllm.p102_modal19 import cut
    n=len(ids)
    if (not 224128<=n<=1048576 or not pics or len(pics)>384 or type(anchor)is not int
        or not 0<=anchor<n or getattr(params,'prompt_logprobs',None)is not None or getattr(params,'skip_reading_prefix_cache',False)
        or params.temperature!=1. or params.top_p!=1. or params.n!=1):return
    opts=getattr(params,'extra_args',None)or{}
    if (opts.get('p102_segments')!=2 or opts.get('p102_gate')!=1 or opts.get('p102_modal19')!=2
       or opts.get('p102_mm_reuse')!=1 or any(k in opts for k in ('p102_lead20','p102_aux','p102_full_prefill',
       'p102_lab','p102_private21','_p102_approved316','p102_flow273','_p102_text_prefix338'))):return
    verified=opts.get('_p102_verified_anchor20',0)
    if type(verified)is not int or verified!=anchor:return
    from vllm.p102_effort416 import detect
    from vllm.p102_stable_choice25 import CONTROL,END
    if detect(ids,CONTROL,END)!=100:return
    first=None;end=0
    for f in pics:
        if f.modality!='image':return
        pos=f.mm_position
        a,b=int(pos.offset),int(pos.offset)+int(pos.length)
        if (not end<=a<b<=n or not 8<=b-a<=1024 or
            ids[a]!=129264 or ids[b-1]!=129264 or pos.extract_embeds_range()!=[(a,b-1)]):return
        if first is None:first=a
        end=b
    boundary=cut(pics,n,params)
    if type(boundary)is not int or not 224000<=boundary<=n-128:return
    if anchor:
        if boundary!=anchor:return
    else:
        # No history anchor. Only the original standalone all-text CED
        # prefix, ending before the first image, can be consumed by the peer.
        if boundary%4090 or boundary+256>first:return
    head=min(first,boundary)
    limit=(head-MARGIN)//4090
    if not 65536<=head<=boundary or limit<1 or limit>252 or 129264 in ids[:head]:return
    if not (limit+1)*4090<head:return
    return [head,boundary,n,anchor,limit]
def select(params,ids,pics,anchor,salt,implicit):
    if params is None:return salt
    opts=getattr(params,'extra_args',None)or{}
    if KEY in opts:
        opts=dict(opts);opts.pop(KEY,None);params.extra_args=opts
    if (not implicit or not pics or not isinstance(ids,(list,tuple))or len(ids)<224128):return salt
    active=mode()
    if not active:return salt
    try:data=plan(ids,pics,anchor,params)
    except (AttributeError,IndexError,TypeError,ValueError,OverflowError):return salt
    if data is None:return salt
    mark=data+[active]
    params.extra_args=dict(opts,**{KEY:mark})
    return hashlib.sha256(json.dumps(['before',REV,salt,mark[:2]+mark[3:]],ensure_ascii=True,separators=(',',':')).encode()).hexdigest()
def admit(meta,opts,ids,prompt,total,lead):
    if (not meta or meta.get('text274') or meta.get('flow273')or meta.get('first338')or 'depth305'in meta
        or not all(meta.get(k)for k in ('group315','wide305','lane333','ffn342'))
        or any(k in opts for k in ('_p102_text_prefix338','p102_aux','p102_full_prefill','p102_lab','p102_private21','p102_flow273'))
        or type(lead)not in (int,type(None))or type(prompt)is not int or type(total)is not int or not isinstance(ids,(tuple,list))
        or not 224000<=prompt<=total-128 or not 224128<=total<=1048576 or len(ids)!=prompt or total!=meta.get('total274')
        or opts.get('p102_segments')!=2 or opts.get('p102_modal19')!=2 or opts.get('p102_mm_reuse')!=1):return
    mark=opts.get(KEY)
    if not isinstance(mark,(list,tuple))or len(mark)!=6 or not all(type(i)is int for i in mark):return
    head=prompt if lead is None else lead
    if not 65536<=head<=prompt or 129264 in ids[:head]:return
    if lead is not None and lead>=prompt:return
    anchor=opts.get('_p102_verified_anchor20',0)
    if (type(anchor)is not int or anchor not in (0,prompt)
        or (not anchor and (lead is not None or prompt%4090))):return
    limit=(head-MARGIN)//4090
    if not 1<=limit<=252 or head-(limit*4090)<MARGIN:return
    config=mode()
    if not config or list(mark)!=[head,prompt,total,anchor,limit,config]:return
    from vllm.p102_selector316 import set316
    trial=dict(meta)
    # The pipeline drains four full text batches early. No phase334 tail
    # or row-parallel output change, and no transfer of any visual input.
    set316(trial,222907)
    if not (trial.get('depth305')==12 and trial.get('front320')and trial.get('signed322')
            and trial.get('stripe308')==1 and not trial.get('extra334')and trial['flow273']==187):return
    if config==1:
        trial['stripe308']=2;trial['check320']=True
    trial.update(text274=True,first338=head)
    meta.update(trial)
