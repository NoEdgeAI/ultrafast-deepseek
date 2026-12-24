"""Bind an explicit owner-only local trace inference job to its exact token sequence.
Live requests do not have a permit or a known one-time nonce. They cannot record.
Numeric tap and short-lived permits are stored in a private tmpfs only.
"""
import os,re,stat,hmac,json,time,hashlib
from pathlib import Path
from array import array
def home():
    return Path('/dev/shm')/f'p102-private21-{os.getuid()}'
def digest(ids):
    return hashlib.sha256(array('I',ids).tobytes()).hexdigest()
def owned(file,directory):
    s=file.lstat()
    return bool(s.st_uid==os.getuid()and not s.st_mode&0o077 and
                (stat.S_ISDIR(s.st_mode)if directory else stat.S_ISREG(s.st_mode)and s.st_size<=4096 and s.st_nlink==1))
def check(data,params,n,ids):
    try:
        ext=params.extra_args
        return (type(data)is dict and data.get('purpose')=='local-trace-21'
        and data.get('mode')=='teach' and data.get('synthetic')==0 and data.get('contexts')==1
        and data.get('high19')==1 and data.get('effort')==75 and data.get('features')is False
        and n==len(ids)==data['n']and 100<=n<4096 and type(ids)in (list,tuple)
        and all(type(x)is int and 0<=x<129280 and x!=129264 for x in ids)
        and hmac.compare_digest(digest(ids),data['proof'])
        and time.time()<=data['until']<=time.time()+185
        and params.temperature==1. and params.top_p==1. and data['seed']==params.seed
        and 64<=params.max_tokens==data['cap']<=4096
        and type(data['limit'])is int and 16<=data['limit']<=2048
        and ext.get('p102_private21')==1 and ext.get('p102_draft_budget')=='k7'
        and ext.get('p102_carry')==0 and ext.get('p102_head_key')is None
        and not params.logprobs and not params.prompt_logprobs
        and getattr(params,'structured_outputs',None)is None)
    except (ValueError,KeyError,IndexError,TypeError,OverflowError,AttributeError):return False
def approved(tag,params,n,ids):
    try:
        if type(tag)is not str or not re.fullmatch('[a-f0-9]{32}',tag):return None
        parent=home();path=parent/'requests'/tag
        if not all(owned(item,True)for item in (parent,path.parent,path))or path.resolve()!=path:return None
        if not owned(path/'allow',False):return None
        data=json.loads((path/'allow').read_text())
        if not check(data,params,n,ids):return None
        from vllm.distributed import get_tensor_model_parallel_rank
        rank=get_tensor_model_parallel_rank()
        if rank not in range(8):return None
        with (path/f'used{rank}').open('xb')as f:os.fchmod(f.fileno(),0o600)
        info=dict(mode='teach',tile=True,contexts=1,synthetic=0,features=False,high19=1,limit=data['limit'],_verified_history21=True)
        return path,info
    except Exception:return None

