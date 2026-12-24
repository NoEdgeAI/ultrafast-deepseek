"""Owner-only selection for one request. No change to target probabilities or supported tokens."""
from pathlib import Path
import hashlib,os,stat,json
REV='530'
ROOT=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80')
HINT='_r18_prefetch_401'
KEY='_r18_max_budget418'
MASK='_r18_pool418'
# bit 0 predicts addresses. Bits 1..3 select cost only, before draw. No M7 extrapolation in the baseline.
COST=((0.,()),(.48,(6.46,6.92,7.52,8.00,8.40)),(.43,(6.46,6.92,7.52,8.00,8.40)),(.55,(6.46,6.92,7.52,8.00,8.40)),
      (.49,(6.20,6.66,7.22,7.82,8.15)),(.46,(6.46,6.92,7.52,7.84,8.40)),(.51,(6.46,6.92,7.52,8.12,8.40)))
def choice():
    f=ROOT/('schedule'+REV+'.mode')
    try:
        a=f.lstat()
        if not (a.st_uid==os.getuid()and not a.st_mode&0o077 and stat.S_ISREG(a.st_mode)and a.st_nlink==1 and 1<=a.st_size<=4 and f.resolve()==f):return 0
        s=f.read_bytes()
        if s not in tuple((str(x)+'\n').encode()for x in range(14)):return 0
        return int(s)
    except (OSError,ValueError,RuntimeError):return 0
def apply(options,family,flags,level,salt):
    if level!=100 or family not in ('length','serving','tools')or flags not in ('30','36','37'):
        return salt
    if any(options.get(k)for k in ('p102_lab','p102_carry','p102_qhead21','p102_private21','p102_head_key')):return salt
    if options.get('p102_r11',2)!=2 or options.get('p102_r12',7)!=7 or options.get('p102_draft_budget','marginal')!='marginal':
        return salt
    q=choice()
    if not q:return salt
    options[HINT]=q&1
    options[KEY]=q//2
    if family=='tools' and options.get('p102_limit15')!=0:raise ValueError("missing tool constraint")
    return hashlib.sha256(json.dumps(['budget'+REV,q,salt],separators=(',',':')).encode()).hexdigest()
def selected(x):
    value=x.get(KEY)
    if type(value)is int and 0<value<len(COST):return value
    return 0
