"""Narrow extension of the previously qualified TP2 policy for a cold Max text block.
This never changes admission to TP2 or tries to move a cached or visual prefix.
Both the server and rank zero use the same local switch. Absent settings fall back.
"""
from pathlib import Path
import hashlib,json,os,stat
KEY='_medium_text444'
REV='530'
RULE=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80')
LAYOUT=1271483
def setting():
    path=RULE/('medium'+REV+'.mode')
    try:
        t=path.lstat()
        if (t.st_uid==os.getuid()and not t.st_mode&0o077 and t.st_nlink==1 and
            stat.S_ISREG(t.st_mode) and path.resolve()==path and 1<=t.st_size<12):
            return {b'check\n':1,b'on\n':2}.get(path.read_bytes(),0)
    except (OSError,ValueError,RuntimeError):pass
    return 0
def enroll(ids,params,settings,salt,rule):
    if (not isinstance(ids,(list,tuple)) or not 131072<=len(ids)<224000 or
        settings.get('p102_segments')!=2 or settings.get('p102_gate')!=1 or
        any(k in settings for k in ('p102_aux','p102_full_prefill','p102_lab','p102_flow273','p102_private21',
                                    'p102_lead20','_p102_verified_anchor20','_p102_approved316','_internal_gap442'))
        or getattr(params,'prompt_logprobs',None)is not None or getattr(params,'skip_reading_prefix_cache',False)
        or getattr(params,'n',1)!=1 or getattr(params,'temperature',None)!=1.
        or getattr(params,'top_p',None)!=1. or rule!=(224000,LAYOUT)):return salt
    mode=setting()
    if not mode:return salt
    from vllm.p102_effort416 import detect
    from vllm.p102_stable_choice25 import CONTROL,END
    if detect(ids,CONTROL,END)!=100 or 129264 in ids:return salt
    mark=[mode,len(ids),LAYOUT]
    params.extra_args=dict(settings,**{KEY:mark})
    return hashlib.sha256(json.dumps(['text-range',REV,[mode,LAYOUT],salt],separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
def admit(meta,settings,total,rule,apply):
    info=settings.get(KEY)
    if (not isinstance(info,(list,tuple)) or len(info)!=3 or not all(type(n)is int for n in info)or
        type(total)is not int or not 131072<=total<224000 or meta.get('total274')!=total
        or rule!=(224000,LAYOUT) or not all(meta.get(k)for k in ('text274','wide305','group315','lane333','ffn342'))
        or meta.get('flow273')!=187 or meta.get('trace273')or meta.get('depth305')
        or settings.get('p102_segments')!=2 or '_p102_approved316'in settings):return
    value=setting()
    if not value or list(info)!=[value,total,LAYOUT]:return
    shadow=value==1
    chosen=dict(meta)
    apply(chosen,LAYOUT)
    if not(chosen.get('depth305')==12 and chosen.get('extra334')==2 and chosen.get('front320')
       and chosen.get('signed322')and chosen.get('stripe308')==1 and chosen.get('flow273')==187):return
    if shadow:
        chosen['check320']=True
        chosen['stripe308']=2
    meta.update(chosen)
