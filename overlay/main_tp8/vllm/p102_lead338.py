"""Admit only the ordinary, continuous causal text BEFORE the first
image to the already verified encoder handoff. The main model always uses
the unmodified visual path for every placeholder and its safety margin."""
from pathlib import Path
import os,stat,json,hashlib
KEY='_p102_text_prefix338'
ROOT=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80')
GAP=16384
def active():
    try:
        f=ROOT/'lead338.mode';s=f.lstat()
        if(f.resolve()!=f or s.st_uid!=os.getuid()or s.st_nlink!=1 or s.st_mode&0o077 or
            not stat.S_ISREG(s.st_mode)or s.st_size>12):return False
        return f.read_bytes()in (b'enabled\n',b'enabled')
    except (OSError,ValueError,RuntimeError):return False
def original_mark(params,ids,pics,anchor,salt,implicit):
    if params is None:return salt
    opts=getattr(params,'extra_args',None)or{}
    if KEY in opts:
        opts=dict(opts);opts.pop(KEY,None);params.extra_args=opts
    if (not implicit or not pics or ids is None or type(anchor)is not int or not 224000<=anchor
        or not 224128<=len(ids)<=1048576 or anchor>len(ids)-128 or len(pics)>384
        or getattr(params,'prompt_logprobs',None)is not None or getattr(params,'skip_reading_prefix_cache',False)
        or any(k in opts for k in ('p102_lab','p102_aux','p102_private21','p102_flow273','p102_full_prefill',
                                    'p102_lead20','_p102_approved316'))
        or type(opts.get('p102_segments'))is not int or opts.get('p102_segments')!=2
        or opts.get('p102_mm_reuse')!=1 or opts.get('p102_modal19')!=2
        or opts.get('_p102_verified_anchor20')!=anchor or not active()):return salt
    try:
        loc=None;end=0
        for f in pics:
            if f.modality!='image':return salt
            p=f.mm_position;a=int(p.offset);b=a+int(p.length)
            if (not end<=a<b<=len(ids)or not 8<=b-a<=1024 or
                ids[a]!=129264 or ids[b-1]!=129264 or p.extract_embeds_range()!=[(a,b-1)]):return salt
            if loc is None:loc=a
            end=b
        head=min(anchor,loc)
        if not 65536<=head<=anchor or 129264 in ids[:head]:return salt
    except (IndexError,ValueError,TypeError,OverflowError,AttributeError):return salt
    # The digest salt always includes old namespace. Retain no content,
    # feature object or identifier. Reader checks length and layout again.
    params.extra_args=dict(opts,**{KEY:[head,anchor,len(ids)]})
    return hashlib.sha256(json.dumps(['prefix-338',salt,head,anchor],separators=(',',':')).encode()).hexdigest()
def original_admit(meta,opts,ids,prompt,total,lead):
    config=opts.get(KEY)
    if (not meta or not meta.get('group315')or not meta.get('wide305')or
        not meta.get('lane333')or meta.get('flow273')or meta.get('text274')or not active()
        or not isinstance(config,(tuple,list))or len(config)!=3 or any(type(t)is not int for t in config)
        or type(prompt)is not int or type(total)is not int or ids is None or len(ids)!=prompt
        or opts.get('_p102_verified_anchor20')!=prompt or opts.get('p102_segments')!=2
        or opts.get('p102_modal19')!=2 or opts.get('p102_mm_reuse')!=1):return
    if type(lead)not in (type(None),int):return
    head=prompt if lead is None else lead
    if (list(config)!=[head,prompt,total] or not 65536<=head<=prompt<=total-128 or prompt<224000
        or total>1048576 or 129264 in ids[:head]):return
    limit=(head-GAP)//4090
    if limit<1 or not 4090*(limit+1)<head or head-4090*limit<GAP:return
    from vllm.p102_selector316 import set316
    set316(meta,157371)
    meta['text274']=True
    meta['first338']=head
    return limit


def mark(params,ids,pics,anchor,salt,implicit):
    prior=original_mark(params,ids,pics,anchor,salt,implicit)
    from vllm.p102_textlead445 import select
    return select(params,ids,pics,anchor,prior,implicit)
def admit(meta,opts,ids,prompt,total,lead):
    original_admit(meta,opts,ids,prompt,total,lead)
    from vllm.p102_textlead445 import admit as choose
    choose(meta,opts,ids,prompt,total,lead)
