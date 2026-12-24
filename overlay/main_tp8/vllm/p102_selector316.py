"""Enable only owner-selected, separately qualified text campaigns.
Never infer eligibility from a user field. Earlier cache namespaces remain
distinct and all stamps are checked a second time at worker admission."""
import json,hashlib,os,re,stat
from pathlib import Path
KEY316='_p102_approved316'
ROOT316=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80')
def rule316():
    path=ROOT316/'stage530.mode'
    try:
        u=path.lstat()
        if (path.resolve()!=path or u.st_uid!=os.getuid() or u.st_mode&0o077 or
            not stat.S_ISREG(u.st_mode)or u.st_nlink!=1 or not 1<=u.st_size<=64):return
        gate=path.read_text().strip()
        if not re.fullmatch('(?:224000|524288|917504) [0-9]{3,8}',gate):return
        n,k=map(int,gate.split())
        full=k
        if k>=524288 and (k>>19 not in (8, 16, 24, 32, 1, 9, 17, 25, 33, 2, 10, 18, 26, 34) or k&524287 not in (157371,222907)):return
        k=k&524287
        core=k&8191
        if (k>>13)&7 not in (0,1,2,3)or k>>16 not in (0,1,2,3):return
        if core not in (1467,1723,1979,5563,5819,6075):return
        return n,full
    except (OSError,ValueError,RuntimeError,UnicodeError,TypeError):return
def classify316(ids,images,params,salt,implicit=False):
    if params is None:return salt
    ext=getattr(params,'extra_args',None)or{}
    from vllm import p102_middle444 as middle444
    if middle444.KEY in ext:
        ext=dict(ext);ext.pop(middle444.KEY,None);params.extra_args=ext
    if KEY316 in ext:
        ext=dict(ext);ext.pop(KEY316,None);params.extra_args=ext
    if not implicit or type(ext.get('p102_segments'))is not int or ext.get('p102_segments')!=2:return salt
    if not images and isinstance(ids,(list,tuple)) and 131072<=len(ids)<224000:
        return middle444.enroll(ids,params,ext,salt,rule316())
    if (images or ids is None or not 224000<=len(ids)<=1048576 or getattr(params,'prompt_logprobs',None)is not None
            or any(k in ext for k in ('p102_lab','p102_aux','p102_full_prefill','p102_flow273'))):return salt
    active=rule316()
    if active is None or len(ids)<active[0]:return salt
    value=active[1]
    params.extra_args=dict(ext,**{KEY316:value})
    return hashlib.sha256(json.dumps(['p102-530',value,salt],ensure_ascii=True,separators=(',',':')).encode()).hexdigest()
def live316(meta,extra,prompt):
    if not meta.get('text274')or not meta.get('group315')or not meta.get('wide305')or meta['flow273']!=187:return
    if type(prompt)is int and 131072<=prompt<224000:
        from vllm import p102_middle444 as middle444
        middle444.admit(meta,extra,prompt,rule316(),set316)
        return
    opt=extra.get(KEY316)
    if type(opt)is not int:return
    chosen=rule316()
    if chosen is None or prompt<chosen[0]or opt!=chosen[1]:return
    set316(meta,opt)
def set316(meta,v):
    if v>=524288:
        if not meta.get('lane333'):return
        if v>>22 and not meta.get('ffn342'):return
        if v not in (4351675, 8545979, 12740283, 16934587, 681659, 4875963, 9070267, 13264571, 17458875, 1205947, 5400251, 9594555, 13788859, 17983163, 4417211, 8611515, 12805819, 17000123, 747195, 4941499, 9135803, 13330107, 17524411, 1271483, 5465787, 9660091, 13854395, 18048699, 4646587, 8840891, 13035195, 17229499, 976571, 5170875, 9365179, 13559483, 17753787, 1500859, 5695163, 9889467, 14083771, 18278075, 4712123, 8906427, 13100731, 17295035, 1042107, 5236411, 9430715, 13625019, 17819323, 1566395, 5760699, 9955003, 14149307, 18343611, 4197051, 8391355, 12585659, 16779963, 527035, 4721339, 8915643, 13109947, 17304251, 1051323, 5245627, 9439931, 13634235, 17828539):return
        meta['extra334']=v>>19
        v &= 524287
    meta['depth305']=14-((v>>8)&3)
    meta['stripe308']=(v>>10)&7
    meta['vote313']=bool(v&16384)
    meta['narrow312']=bool(v&8192)
    meta['shadow312']=bool(v&32768)
    meta['signed322']=bool(v&65536)
    meta['front320']=bool(v&131072)
    meta['check320']=bool(v&262144)
    meta['flow273']=v&255
