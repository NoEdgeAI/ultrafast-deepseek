"""Opt-in stable cut at the existing 224,000-token admission boundary.
Use the original end-of-prefix replay and complete suffix path, and only
for an already authorized, one-sequence Max request with no media. There
must be a full page of live tokens left. Never extend an incomplete cache.
"""
import os,stat
from pathlib import Path
REV='530'
ROOT=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80')
BASE=224000
def available():
    f=ROOT/('seam'+REV+'.mode')
    try:
        m=f.lstat()
        return bool(f.resolve()==f and stat.S_ISREG(m.st_mode)and m.st_uid==os.getuid()
            and not m.st_mode&0o077 and m.st_nlink==1 and m.st_size==3 and f.read_bytes()==b'on\n')
    except (OSError,ValueError,RuntimeError):return False
def approved(features,ids,params,opts):
    if (features or type(ids)not in (list,tuple)or not BASE<=len(ids)<=1048576 or type(opts)is not dict
        or opts.get('_p102_approved316')!=1271483 or type(opts.get('_p102_approved316'))is not int
        or type(opts.get('p102_segments'))is not int or opts.get('p102_segments')!=2 or
        opts.get('p102_gate')!=1 or type(opts.get('p102_gate'))is not int
        or not available()):return False
    if (getattr(params,'n',None)!=1 or getattr(params,'temperature',None)!=1. or getattr(params,'top_p',None)!=1.
        or getattr(params,'prompt_logprobs',None)is not None or getattr(params,'logprobs',None)is not None or
        getattr(params,'skip_reading_prefix_cache',False)or
        any(k in opts for k in ('p102_lab','p102_private21','p102_aux','p102_full_prefill','p102_flow273','p102_lead20',
                       '_p102_visual24_pivot','_internal_gap442','_owner_short463','_owner_suffix460'))):return False
    from vllm.p102_stable_choice25 import CONTROL,END
    from vllm.p102_effort416 import detect
    return detect(ids,CONTROL,END)==100 and 129264 not in ids
def newcut(n,reference):
    if type(n)is not int or type(reference)is not int:return reference
    if not BASE+128<=n<BASE+1024:return reference
    planned=(n-768)//128*128
    if 0<planned%4090<7:planned-=128
    if reference!=planned:return reference
    assert BASE%128==0 and BASE%4090>=7
    return BASE
