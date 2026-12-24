"""Use already complete, separately namespaced text pages for short Max
requests. This never changes retention, page eviction or the full decoder.
No CED boundary, image boundary or late-bound continuation participates.
"""
import hashlib,json,os,stat
from pathlib import Path
REV='530'
ROOT=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80')
KEY='_owner_short463'
TAG='p102-s463-'
MIN=256
MAX=8192
KEEP=64
def active():
    f=ROOT/('short'+REV+'.mode')
    try:
        q=f.lstat()
        return (q.st_uid==os.getuid()and not q.st_mode&0o077 and stat.S_ISREG(q.st_mode)
                and q.st_nlink==1 and q.st_size==3 and f.resolve()==f and f.read_bytes()==b'on\n')
    except (OSError,RuntimeError,ValueError):return False
def mark(x,level,family,flags,ids):
    if (level!=100 or (family,flags) not in (('serving','36'),('tools','30'),('tools','36'))
        or not MIN<=len(ids)<=MAX or not active()):return
    if x.get('_r18_private_window50')!=1 or x.get('_r18_internal_stage116')!=1 or x.get('_p102_dense232',0)!=int(flags=='36'and len(ids)<=7160):return
    if (family=='tools')!=(x.get('_r18_tool136')==3):return
    if any(s in x for s in ('p102_lab','p102_private21','p102_bulk','p102_full_prefill','_p102_verified_anchor20')):return
    x[KEY]=-len(ids)
def ok(p,n):
    if (p is None or type(n) is not int or not MIN<=n<=MAX or getattr(p,'n',1)!=1
        or any(getattr(p,f,None)is not None for f in ('logprobs','prompt_logprobs','thinking_token_budget','allowed_token_ids'))):return False
    x=getattr(p,'extra_args',None) or {}
    return (type(x.get(KEY))is int and x.get('_r18_private_window50')==1 and x.get('_r18_internal_stage116')==1
            and x.get('_p102_dense232',0) in ((0,)if n>7160 else (0,1)if x.get('_r18_tool136')==3 else (1,))
            and not x.get('_p102_verified_anchor20')and not x.get('p102_carry')
            and 'p102_lab'not in x and 'p102_full_prefill'not in x and not x.get('kv_transfer_params')
            and ((getattr(p,'structured_outputs',None)is not None)==(x.get('_r18_tool136')==3)))
def scope(p,ids,salt,blocked):
    x=getattr(p,'extra_args',None) or {}
    if KEY not in x:return salt
    n=len(ids) if isinstance(ids,(list,tuple))else 0
    mark=x.get(KEY)
    if (not blocked and isinstance(salt,str)and len(salt)==64 and ok(p,n)and mark==-n):
        p.extra_args={**x,KEY:n}
        return TAG+hashlib.sha256(json.dumps(['full-short',REV,salt],separators=(',',':')).encode()).hexdigest()
    p.extra_args={k:v for k,v in x.items()if k!=KEY}
    return salt
def full(r,n):
    p=getattr(r,'sampling_params',None)
    if not ok(p,n) or p.extra_args.get(KEY)!=n:return False
    ids=getattr(r,'prompt_token_ids',None)
    return (not r.mm_features and r.lora_request is None and r.prompt_embeds is None
            and isinstance(ids,(list,tuple))and len(ids)==n and not getattr(r,'resumable',False))
def bound(r):
    n=r.num_prompt_tokens
    # Only the very first admission on a local cache.
    if not full(r,n) or r.num_tokens!=n or r.num_computed_tokens or r.num_output_tokens or r.num_preemptions:return
    if (r.skip_reading_prefix_cache or r.kv_transfer_params or r.ec_transfer_params
        or not isinstance(r.cache_salt,str)or not r.cache_salt.startswith(TAG)
        or len(r.cache_salt)!=len(TAG)+64):return
    return n-KEEP
def complete(r):
    n=r.prompt_len
    return full(r,n) and 0<r.num_computed_tokens<=n-KEEP
