"""Same-host, bounded copy of verified vision features, before H2D.
The CPU process group is the synchronizing authority. No file-backed
images, listening endpoints, credentials, or torch object serialization.
The anonymous pages are mlocked and not dumpable. Fail to native Gloo
if these conditions cannot be met. Clear before reuse and on shutdown."""
import atexit,ctypes as c,os,stat,secrets,mmap,logging
from pathlib import Path
import torch
import torch.distributed as dist
CAP=1024*5120*2
log=logging.getLogger('vllm.p102_fan58')
lib=c.CDLL(None,use_errno=True)
for f in ('mlock','munlock'):
    getattr(lib,f).argtypes=[c.c_void_p,c.c_size_t]
    getattr(lib,f).restype=c.c_int
lib.memcmp.argtypes=[c.c_void_p,c.c_void_p,c.c_size_t];lib.memcmp.restype=c.c_int
class Arena:
    def __init__(self,group,rank,root):
        self.group=group;self.rank=rank;self.root=root
        self.writer=rank==0;self.verify=True
        self.live=False;self.address=0;self.mapping=None;self.tag=0
        # Exchange only non-secret descriptor metadata. Map and validate
        # a same-owner anonymous RAM inode. Never name or map another file.
        fn=None;f=None
        ready=torch.zeros(5,dtype=torch.int64,device='cpu')
        try:
            if self.writer:
                try:
                    nonce=secrets.randbits(62)
                    name='p102-vision-'+str(nonce)
                    f=os.memfd_create(name,os.MFD_CLOEXEC)
                    os.fchmod(f,0o600);os.ftruncate(f,CAP)
                    info=os.fstat(f)
                    ready.copy_(torch.tensor((os.getpid(),f,info.st_dev,info.st_ino,nonce),dtype=torch.int64,device='cpu'))
                except (OSError,OverflowError,AttributeError):
                    ready.zero_()
            dist.broadcast(ready,src=root,group=group)
            pid,off,dev,inode,nonce=ready.tolist()
            failure=torch.zeros(1,dtype=torch.int32,device='cpu')
            try:
                if pid<=0 or off<0  :raise ValueError('unavailable')
                fn=Path('/proc')/str(pid)/'fd'/str(off)
                if not self.writer:
                    target=os.readlink(fn)
                    if target!='/memfd:p102-vision-'+str(nonce)+' (deleted)':raise ValueError('unexpected object')
                    f=os.open(fn,os.O_RDWR|os.O_CLOEXEC)
                info=os.fstat(f)
                if ((info.st_dev,info.st_ino)!=(dev,inode)or not stat.S_ISREG(info.st_mode)or info.st_uid!=os.getuid()or
                    info.st_mode&0o077 or info.st_nlink!=0 or info.st_size!=CAP):raise ValueError('invalid layout')
                self.mapping=mmap.mmap(f,CAP,flags=mmap.MAP_SHARED,prot=mmap.PROT_READ|mmap.PROT_WRITE)
                self.mapping.madvise(mmap.MADV_DONTDUMP)
                self.address=c.addressof(c.c_ubyte.from_buffer(self.mapping))
                if lib.mlock(self.address,CAP):raise OSError('no lock')
            except (OSError,ValueError,AttributeError,OverflowError):
                failure.fill_(1)
            dist.all_reduce(failure,op=dist.ReduceOp.MAX,group=group)
            self.live=not bool(failure.item())
        finally:
            if f is not None:os.close(f)
        if not self.live:self.close()
        else:
            self.signal=torch.zeros((2,),dtype=torch.int64,device='cpu')
            self.failed=torch.zeros((1,),dtype=torch.int32,device='cpu')
            if self.writer:c.memset(self.address,0,CAP)
            atexit.register(self.close)
    def close(self):
        self.live=False
        if self.mapping is not None:
            if self.address:
                if self.writer:c.memset(self.address,0,CAP)
                lib.munlock(self.address,CAP)
            self.address=0
            self.mapping.close()
            self.mapping=None
    def exchange(self,t):
        if not self.live:return False
        if (t.device.type!='cpu' or not t.is_contiguous()or t.dtype!=torch.bfloat16 or t.ndim!=2 or
            t.size(1)!=5120 or not 0<t.nbytes<=CAP):raise ValueError('bad CPU frame geometry')
        size=t.nbytes;ptr=t.data_ptr()
        assert ptr and self.address
        self.tag+=1
        try:
            if self.writer:
                c.memmove(self.address,ptr,size)
                self.signal[0]=self.tag;self.signal[1]=size
            dist.broadcast(self.signal,src=self.root,group=self.group)
            epoch,words=self.signal.tolist()
            fails=int(epoch!=self.tag or words!=size)
            if not self.writer and not fails:
                c.memmove(ptr,self.address,size)
            if self.verify and not fails:
                fails=int(lib.memcmp(ptr,self.address,size)!=0)
            self.failed.fill_(fails)
            dist.all_reduce(self.failed,op=dist.ReduceOp.MAX,group=self.group)
            if int(self.failed[0]):
                self.close()
                return False
            return True
        finally:
            if self.writer and self.address:c.memset(self.address,0,size)
_arena58=None
def broadcast58(t,tp,ordered):
    global _arena58
    if tp.world_size==8 and ordered:
        if _arena58 is None:
            _arena58=Arena(tp.cpu_group,tp.rank_in_group,tp.ranks[0])
            if tp.rank_in_group==0:log.info('p102 fan58 active=%d',int(_arena58.live))
        if _arena58.group is not tp.cpu_group:raise RuntimeError('changed CPU group')
        if _arena58.exchange(t):
            if tp.rank_in_group==0 and _arena58.tag in (1,16,128,256,512):log.info('p102 fan58 verified=%d',_arena58.tag)
            return
    dist.broadcast(t.view(torch.uint8),src=tp.ranks[0],group=tp.cpu_group)
