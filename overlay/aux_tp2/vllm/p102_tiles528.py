"""Reversible selection for the existing split prefill, not for decode.
Caller has already verified the cache layout and non-overlap, FP32 sinks,
RoPE widths, original activation dtype and the handoff epoch. A generation
path cannot use this dispatch function. Only a trusted file selects an arm.
"""
from pathlib import Path
import hashlib,stat,ctypes as c,os
from functools import lru_cache
HASH='b16f0519d6c7367f18cccccc33060059fd52b4f0a77f2e8386f76d2e7a52612c'
HERE=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19')
LIB=HERE/'route347/libmixed525.so'
FLAG=HERE/'route80/tiles528.mode'
def read():
    try:
        m=FLAG.lstat()
        if (FLAG.resolve()==FLAG and stat.S_ISREG(m.st_mode)and m.st_uid==os.getuid()and m.st_nlink==1
            and not m.st_mode&0o077 and 2<m.st_size<=8):
            r=FLAG.read_bytes()
            if r in (b'check\n',b'main\n',b'peer\n',b'both\n'):return r[:-1].decode('ascii')
    except (OSError,ValueError,RuntimeError,UnicodeError):pass
    return 'off'
@lru_cache(None)
def binary():
    p=LIB;t=p.lstat()
    if p.resolve()!=p or not stat.S_ISREG(t.st_mode)or t.st_uid!=os.getuid()or t.st_nlink!=1 or t.st_mode&0o022:
        raise RuntimeError('prefill528 library metadata')
    if hashlib.sha256(p.read_bytes()).hexdigest()!=HASH:raise RuntimeError('prefill528 library version')
    fn=c.CDLL(str(p)).global525
    fn.argtypes=[c.c_void_p]*10+[c.c_int64]*12+[c.c_int]*5+[c.c_float,c.c_void_p]
    fn.restype=c.c_int
    return fn
def allowed(mode,shadow,h):
    return ((mode=='check'and bool(shadow))or mode=='both'or
       (mode=='main'and h==8)or(mode=='peer'and h==32))
slot={}
def select(counts,shadow,h,m,q,si,gi,s,g,cs,out,off):
    if h not in (8,32):return None
    state=slot.get(h)
    if state is None or state[0]is not counts:
        role=read()
        enabled=allowed(role,shadow,h)
        if enabled:
            option=0 if h==8 else 9
            op=(binary(),option)
            print('p102 tiles528 selected',h,option,int(shadow),role,flush=True)
        else:op=None
        state=slot[h]=(counts,op,bool(shadow))
    if state[1]is None:return None
    if state[2]!=bool(shadow):raise RuntimeError('prefill528 inconsistent checks')
    if (not 33<=m<=4090 or not 0<=off<=4096 or not off+m<=out.size(1)<=32768 or
        len(cs)<1 or q.stride(0)>1<<30 or q.stride(1)>1<<25 or
        s.stride(1)>1<<24 or g.stride(1)>1<<24 or
        si.stride(0)>1<<28 or gi.stride(0)>1<<28 or
        si.data_ptr()%4 or gi.data_ptr()%4 or cs.data_ptr()%4):return None
    return state[1]
