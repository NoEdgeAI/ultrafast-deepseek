"""Second-phase use of the verified all-rank row projector. The layer-0/1
branch owns its own short-lived weight copies. Image mode extends only the
plain text territory already approved for offload by the visual planner.
No new kernels, inter-GPU layout, extra blocks, cache slots or picture inputs.
"""
import os,stat
from pathlib import Path
from types import SimpleNamespace
REV='530'
TEXT='front'
MEDIA='leadrows'
MARK='_owner_row454'
ROOT=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80')
def policy(surface):
    if surface not in (TEXT,MEDIA):return 0
    f=ROOT/(surface+REV+'.mode')
    try:
        m=f.lstat()
        if (f.resolve()!=f or not stat.S_ISREG(m.st_mode)or m.st_uid!=os.getuid()
          or m.st_nlink!=1 or m.st_mode&0o077 or not 1<=m.st_size<=7):return 0
        return {b'check\n':1,b'on\n':2}.get(f.read_bytes(),0)
    except (OSError,RuntimeError,ValueError):return 0
def prime(x,family,level,ids):
    x.pop(MARK,None)
    if type(level)is not int or level!=100 or not isinstance(ids,(list,tuple))or not 131072<=len(ids)<=1048576:return
    if any(k in x for k in ('p102_lab','p102_private21','p102_flow273','p102_aux','p102_full_prefill','p102_lead20')):return
    if family in ('frames','visiontools'):
        if len(ids)<224128:return
        surface=MEDIA
    elif family in ('serving','tools','length'):surface=TEXT
    else:return
    m=policy(surface)
    if m:
        x[MARK]=[surface,m,len(ids)]
        if m==1:
            from vllm.logger import init_logger
            init_logger('vllm.gate467').info('p102 stage467 select %d',int(surface==TEXT))
def mark(meta,opts,pure,lead,prompt,total):
    code=_include467(meta,opts,pure,lead,prompt,total)
    value=opts.get(MARK)
    if value and isinstance(value,(tuple,list))and len(value)==3 and value[1]==1:
        from vllm.logger import init_logger
        fields=('text274','group315','wide305','lane333','ffn342','front320','signed322',
                'trace273','chunk350','check320','vote313','narrow312','shadow312','first338')
        bits=sum(int(bool(meta.get(k)))<<j for j,k in enumerate(fields))
        init_logger('vllm.gate467').info('p102 stage467 choose %d %d %d %d %d %d %d',
            int(code or 0),bits,int(bool(pure)),int(lead is not None),int(meta.get('extra334',0)),
            int(meta.get('rows380',0)),int(nsafe467(meta,prompt,total,value[2])))
def nsafe467(meta,prompt,total,n):
    return int(n==total)+2*int(prompt==n)+4*int(total==meta.get('total274'))
def _include467(meta,opts,pure,lead,prompt,total):
    arg=opts.get(MARK)
    if not (isinstance(arg,(list,tuple))and len(arg)==3 and type(arg[1])is type(arg[2])is int):return -1
    key,m,n=arg
    if type(key)is not str or type(total)is not int or type(prompt)is not int or not 131072<=prompt<=n==total<=1048576:return -2
    if not m or policy(key)!=m:return -3
    if not (meta.get('text274')and meta.get('group315')and meta.get('wide305')and meta.get('lane333')
        and meta.get('ffn342')and meta.get('total274')==total and meta.get('flow273')==187
        and meta.get('depth305')==12 and meta.get('front320')and meta.get('signed322')
        and meta.get('stripe308')==1 and not meta.get('trace273')and not meta.get('chunk350')
        and not meta.get('check320') and meta.get('vote313') and meta.get('narrow312') and not meta.get('shadow312')):return -4
    if key==TEXT:
        if (not pure or lead is not None or not full_span(opts,prompt,n) or meta.get('first338')is not None
             or meta.get('extra334')!=2 or meta.get('rows380')!=10):return -5
    elif key==MEDIA:
        if pure or n<224128 or not 224000<=prompt<n or meta.get('extra334')or meta.get('rows380'):return -6
        h=meta.get('first338')
        if not (type(h)is int and 65536<=h<=prompt and (lead is None or type(lead)is int and h<=lead<prompt)):return -7
        # The already-qualified visual path fixes the stop before the first
        # actual image. A valid request must be of the new explicit form.
        q=opts.get('_owner_leading445')
        if not(isinstance(q,(list,tuple))and len(q)==6 and all(type(v)is int for v in q)and
            list(q[:3])==[h,prompt,total]and q[-1]==2 and q[-2]==(h-16384)//4090):return -8
    else:return -9
    meta['option454']=(key,m)
def room(trace=False):
    import torch
    try:
        stats=torch.cuda.memory_stats()
        if stats.get('num_ooms') or stats.get('num_alloc_retries'):return False
        free,total=torch.cuda.mem_get_info()
        if trace:
            from vllm.logger import init_logger
            init_logger('vllm.gate467').info('p102 stage467 space %d %d',int(free>>20),int(total>>20))
        # The additional two layers require 82.5 MiB. Reserve room for the
        # ten regular row copies and a first scratch buffer if still cold.
        return total>=47<<30 and free>=592<<20
    except (ValueError,AttributeError,KeyError):return False
def configure(info,group,agree):
    if 'option454'not in info:return
    trial=info['option454'][1]==1
    accepted=agree(room(True)if trial else room(),group)
    if trial:
        from vllm.logger import init_logger
        init_logger('vllm.gate467').info('p102 stage467 vote %d',int(accepted))
    if not accepted:
        info.pop('option454',None);return
    surface,m=info['option454']
    if surface==MEDIA:info['rows380']=10
    if m==1:
        info['check320']=True
        info['stripe308']=2
def begin(owner,meta):
    option=meta.get('option454')
    if not option:return
    surface,m=option
    assert owner.depth305==12 and owner.strip308 in (1,2) and owner.rows380==10 and not owner.chunk350
    assert owner.check320==(m==1)and owner.mixed328 and owner.signed322
    owner.tag454=(surface,m)
    if surface==TEXT:
        owner.front454=SimpleNamespace(chunk350=0,rows380=2,rank=owner.rank,check320=owner.check320,
             mx341=True,signed322=True,count380=0,compared380=0,used380=set(),layers=[SimpleNamespace(),SimpleNamespace()])
def finish(owner,log):
    if not getattr(owner,'tag454',None):return
    surface,m=owner.tag454
    item=getattr(owner,'front454',None)
    if surface==TEXT:
        assert item is not None
        goal=(owner.limit-1)*2
        if item.count380!=goal*2 or item.compared380!=(goal*4090*5120 if m==1 else 0)or item.used380!={0,1}:
            raise RuntimeError('unexpected front projection counts')
        log.info('p102 more454 %d 1 %d %d %d %d',owner.rank,m,owner.limit,item.count380,item.compared380)
    else:
        assert item is None and surface==MEDIA
        log.info('p102 more454 %d 2 %d %d %d %d',owner.rank,m,owner.limit,owner.count380,owner.compared380)


def full_span(opts,prompt,n):
    if type(prompt)is not int or type(n)is not int or not 131072<=prompt<=n<=1048576:return False
    key='_p102_verified_anchor20'
    if prompt==n:return key not in opts
    anchor=opts.get(key)
    if type(anchor)is not int or anchor!=prompt or prompt%128:return False
    if (opts.get('p102_segments')!=2 or opts.get('p102_gate')!=1 or opts.get('p102_incremental',1)!=1
        or n>=224000 and prompt<224000
        or any(v in opts for v in ('_owner_leading445','_p102_text_prefix338','_p102_visual24_pivot',
                                   '_owner_suffix460','p102_lab','p102_aux','p102_full_prefill','p102_flow273'))):return False
    fixed=(n-768)//128*128
    if 0<fixed%4090<7:fixed-=128
    return prompt==fixed and 768<=n-prompt<=1023
