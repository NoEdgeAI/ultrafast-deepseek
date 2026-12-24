"""Own-process host collective status. Read only documented fields of the
model's mapped control header. No payload, device call, hidden text, user
identifier, exception string, GPU kernel, poll thread, or automatic restart.
"""
import collections,os,stat,time,struct,weakref
from pathlib import Path
REV='530'
ROOT=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route418/health')
DEVICES=(0,1,4,5,6,7,8,9)
# Cell.value is at offset 0 of the 128-byte cell. A sample can span two
# counter generations. Store the second reading plus whether the two agreed.
HEADER=16384
ERROR=56*128
WORD=struct.Struct('<Q')
SAMPLES=32
DEPTH=24
WIDTH=8+8+24+1+DEPTH*4
FRAME=struct.Struct('<'+str(WIDTH)+'Q')
host=None
def word(buf,i):return WORD.unpack_from(buf,i*128)[0]
def sample(buf):
    if len(buf)<HEADER:raise ValueError()
    return tuple(word(buf,i)for i in range(32))+(word(buf,56),)
def flagged(v):
    # These two persistent error families are written only by the CPU
    # implementation. Never infer a fault from disparate ready values.
    return 0xdead0000<=v<0xdead0018 or 0xdead1000<=v<0xdead1018
def secure():
    t=ROOT.lstat()
    return ROOT.resolve()==ROOT and stat.S_ISDIR(t.st_mode)and t.st_uid==os.getuid() and not t.st_mode&0o077
class Book:
    def __init__(self,link):
        self.active=weakref.ref(link)
        self.i=link.rank
        self.pid=os.getpid()
        self.n=0;self.samples=0;self.count=0;self.fault=False
        self.recent=collections.deque(maxlen=DEPTH)
        self.last=0
    def valid(self,obj):
        return (obj is not None and obj is self.active() and 0<=obj.rank==self.i<8 and self.pid==os.getpid()
            and obj._registered and not obj.disabled and obj.kind=='sum' and obj.world_size==8 and obj.workers==24
            and obj.slot_bytes==4096*10240 and len(obj._mm)==obj.seg_bytes and obj.seg_bytes>=HEADER+9*obj.slot_bytes)
    def filename(self):
        return ROOT/('sum-'+REV+'-'+str(self.pid)+'-'+str(self.i)+'.bin')
    def save(self,link,why):
        if not self.valid(link)or not secure():return
        t0=time.monotonic_ns()
        fields=sample(link._mm)
        check=sample(link._mm)
        same=int(fields==check)
        self.samples+=1
        history=tuple(self.recent)
        base=(int(REV),self.pid,self.i,self.n,self.samples,t0,why,same)
        events=tuple(v for t in history for v in t)
        data=FRAME.pack(*base,*check,*events,*([0]*(DEPTH*4-len(events))))
        fd=os.open(self.filename(),os.O_WRONLY|os.O_CREAT|os.O_CLOEXEC|os.O_NOFOLLOW,0o600)
        try:
            info=os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode)or info.st_uid!=os.getuid()or info.st_nlink!=1
                or info.st_mode&0o077):return
            offset=(self.samples%SAMPLES)*FRAME.size
            if os.pwrite(fd,data,offset)!=len(data):raise OSError()
        finally:os.close(fd)
    def remember(self,link,nbytes):
        if link is not self.active():return
        self.count+=1
        # Only the host sequence and size are recorded. A queued operation
        # may not have started; this is deliberately not a completion tag.
        self.recent.append((time.monotonic_ns(),self.n,self.count,nbytes))
    def check(self,seq):
        self.n=seq
        link=self.active()
        if not self.valid(link):return False
        code=WORD.unpack_from(link._mm,ERROR)[0]
        blocked=flagged(code) and WORD.unpack_from(link._mm,ERROR)[0]==code
        now=time.monotonic_ns()
        if blocked or seq<=2 or now-self.last>=30000000000:
            self.last=now
            try:self.save(link,6 if blocked else 1)
            except Exception:pass
        return blocked
def attach(link):
    global host
    try:
        b=Book(link)
        if b.valid(link)and secure():
            host=b
            try:b.save(link,0)
            except Exception:pass
    except Exception:pass
def submit(link,nbytes):
    if host is not None:
        try:host.remember(link,nbytes)
        except Exception:pass
def entering(seq):
    if host is None:return
    try:blocked=host.check(seq)
    except Exception:return
    if blocked:raise RuntimeError('existing TP8 transport fault at request boundary')
def failure(where):
    if host is None or host.fault:return
    try:
        # Preserve the first exception in this worker. Never affect the
        # original error or invoke a CUDA API from this handler.
        host.fault=True
        host.save(host.active(),where)
    except Exception:pass
