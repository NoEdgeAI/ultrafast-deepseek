"""Bounded counters for worker allocations. CPU allocator state only.
No per-token hook, device allocation, launch, synchronization or cache release.
The caller supplies a CUDA allocator module after its existing readiness event.
"""
from pathlib import Path
import struct,os,time,stat
ROOT=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route418/health')
REV='530'
SLOT=struct.Struct('<20Q')
FREQUENCY=96
MAP=(0,1,4,5,6,7,8,9)
STAT=('allocated_bytes.all.current','reserved_bytes.all.current','active_bytes.all.current','inactive_split_bytes.all.current',
      'requested_bytes.all.current','allocated_bytes.all.peak','reserved_bytes.all.peak','active_bytes.all.peak',
      'num_alloc_retries','num_ooms','num_device_alloc','num_device_free','segment.all.current')
def enabled():
    f=ROOT/('memory'+REV+'.mode')
    try:
        t=f.lstat()
        return (f.resolve()==f and stat.S_ISREG(t.st_mode) and t.st_uid==os.getuid() and not t.st_mode&0o077
           and t.st_nlink==1 and t.st_size<10 and f.read_bytes()==b'on\n')
    except (OSError,ValueError,RuntimeError):return False
class Meter:
    def __init__(self,rank,pid):
        self.fd=None;self.rank=rank;self.pid=pid
        assert 0<=rank<8
    def create(self):
        q=ROOT;meta=q.lstat()
        assert q.resolve()==q and stat.S_ISDIR(meta.st_mode)and meta.st_uid==os.getuid()and not meta.st_mode&0o077
        file=q/('alloc'+REV+'-'+str(self.rank)+'.bin')
        fd=os.open(file,os.O_CREAT|os.O_RDWR|os.O_CLOEXEC|os.O_NOFOLLOW,0o600)
        try:
            meta=os.fstat(fd)
            assert stat.S_ISREG(meta.st_mode)and meta.st_nlink==1 and not meta.st_mode&0o077 and meta.st_uid==os.getuid()
            os.ftruncate(fd,0)
            os.ftruncate(fd,FREQUENCY*SLOT.size)
            self.fd=fd
        finally:
            if self.fd is None:os.close(fd)
    def observe(self,seq,device,allocator):
        if not enabled():return
        first=time.monotonic_ns()
        values=allocator.memory_stats(device)
        if self.fd is None:self.create()
        data=tuple(int(values.get(k,0))for k in STAT)
        if min(data)<0 or data[1]<data[0]:raise ValueError('invalid allocator counters')
        raw=SLOT.pack(int(REV),self.pid,self.rank,MAP[self.rank],seq,time.time_ns(),time.monotonic_ns()-first,*data)
        if os.pwrite(self.fd,raw,(seq%FREQUENCY)*SLOT.size)!=SLOT.size:raise OSError('short numeric record')
def observe(holder,allocator,log):
    if getattr(holder,'_alloc_unavailable444',False):return
    try:
        if not hasattr(holder,'_alloc444'):holder._alloc444=Meter(holder.i,holder.pid)
        holder._alloc444.observe(holder.n,holder.dev,allocator)
    except (OSError,AssertionError,ValueError,OverflowError,struct.error):
        holder._alloc_unavailable444=True
        log.warning('p102 numeric allocator counters disabled rank=%d',holder.i)
