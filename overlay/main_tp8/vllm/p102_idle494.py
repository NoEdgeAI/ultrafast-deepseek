"""One-shot idle release of *unoccupied* allocator blocks in a benchmark.
No automatic trimming. An owner request must specify the live process
and next readiness sequence independently for all eight serving ranks.
The gate runs only from the host request boundary before the Gloo barrier.
"""
import json,os,time,stat
from pathlib import Path
HERE=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route418/health')
REV='530'
SLOTS=(0,1,4,5,6,7,8,9)
INT=1<<20
def match(d,p,now):
    if type(d)is not dict or set(d)!={'rev','pid','slot','next','until','why'}:return False
    if d['rev']!=REV or d['why']!='lab' or type(d['until'])is not int or not now<=d['until']<=now+120:return False
    if type(d['slot'])is not list or tuple(d['slot'])!=SLOTS or any(type(t)is not int for t in d['slot']):return False
    if type(d['next'])is not int or d['next']!=p.n or p.n<2 or type(p.i)is not int or not 0<=p.i<8:return False
    ids=d['pid']
    return (type(ids)is list and len(ids)==8 and all(type(t)is int and 100<t<1<<31 for t in ids)
           and len(set(ids))==8 and ids[p.i]==p.pid)
def permit(p):
    path=HERE/('idle'+REV+'.json')
    try:
        s=path.lstat()
        if not(stat.S_ISREG(s.st_mode)and path.resolve()==path and s.st_uid==os.getuid()and s.st_nlink==1
                and not s.st_mode&0o077 and 45<s.st_size<=512 and p.pid==os.getpid()):return False
        return match(json.loads(path.read_bytes()),p,int(time.time()))
    except (OSError,KeyError,ValueError,TypeError,RecursionError,RuntimeError):return False
def sample(x):
    return tuple(int(x[k])for k in ('allocated_bytes.all.current','reserved_bytes.all.current',
         'active_bytes.all.current','inactive_split_bytes.all.current','num_alloc_retries','num_ooms'))
def pressure(q):
    a,r,active,inactive,bad,oom=q
    return (not bad and not oom and 0<=a==active<=r and inactive>=0 and
        r>=46400*INT and r-active-inactive>=800*INT)
def release(state,allocator,log):
    if not permit(state) or allocator.is_current_stream_capturing():return
    if getattr(state,'_pressure494',None)==state.n:return
    state._pressure494=state.n
    q=sample(allocator.memory_stats(state.dev))
    if not pressure(q):
        log.info('p102 idle494 declined rank=%d seq=%d',state.i,state.n)
        return
    begin=time.monotonic_ns()
    allocator.empty_cache()
    end=time.monotonic_ns()
    after=sample(allocator.memory_stats(state.dev))
    # No device tensor is created, modified or retired by this code.
    log.info('p102 idle494 rank=%d seq=%d us=%d prior=%d after=%d active=%d retries=%d oom=%d',
        state.i,state.n,(end-begin)//1000,q[1]//INT,after[1]//INT,(after[0]-q[0])//INT,after[4],after[5])
