"""Test-only, bounded CUDA VMM workspace for a local, cooperating TP group.
No legacy global peer mappings. No model or KV allocation is exported.
The only file descriptors sent are dedicated local CUDA allocation handles.
"""
import ctypes as c,os,struct,stat,hashlib,socket,secrets,contextlib
from pathlib import Path
import torch
import torch.distributed as dist
class Map22:
 def __init__(self,library,rank,world,span):
    p=Path(library).resolve();meta=p.lstat()
    if not stat.S_ISREG(meta.st_mode)or meta.st_uid!=os.getuid()or meta.st_mode&0o022:raise PermissionError('invalid VMM test code')
    if hashlib.sha256(p.read_bytes()).hexdigest()!='652dc7f32fe5fd0c7e6b0129df99defff447cd3d46ccc0cba94069d3ddaac979':raise ValueError('unexpected VMM library')
    self.api=c.CDLL(str(p))
    self.rank=rank;self.n=world;self.size=span
    self.addr=[0]*world
    void=c.c_void_p;i=c.c_int;u=c.c_uint64;ptr=c.POINTER
    self.handle=void();self.fd=i(-1)
    bind=lambda name,args:setattr(getattr(self.api,name),'argtypes',args)
    bind('new22',[i,i,c.c_size_t,ptr(void),ptr(i),ptr(u)])
    bind('other22',[void,i,i,ptr(u)])
    bind('free22',[void])
    for what in ('verify_send22','verify_get22'):bind(what,[void,c.c_uint])
 def start(self):
    if self.rank!=torch.cuda.current_device()or torch.cuda.device_count()<self.n:raise RuntimeError('device visibility')
    x=c.c_uint64()
    code=self.api.new22(self.rank,self.n,self.size,c.byref(self.handle),c.byref(self.fd),c.byref(x))
    if code or not x.value or self.fd.value<0:raise RuntimeError(('VMM create',code))
    self.addr[self.rank]=x.value
    os.set_inheritable(self.fd.value,False)
 def register(self,k,descriptor):
    assert 0<=k<self.n and k!=self.rank
    x=c.c_uint64()
    code=self.api.other22(self.handle,k,descriptor,c.byref(x))
    if code or not x.value:raise RuntimeError(('VMM import',code))
    self.addr[k]=x.value
 def close_fd(self):
    if self.fd.value>=0:os.close(self.fd.value);self.fd.value=-1
 def close(self):
    self.close_fd()
    if self.handle:
        code=self.api.free22(self.handle);self.handle=c.c_void_p()
        if code:raise RuntimeError(('VMM teardown',code))
def peer_pid(client):
    pid,uid,gid=struct.unpack('3i',client.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
    if uid!=os.getuid()or pid<=0:raise PermissionError('check local GPU process')
    return pid
def connected(sock,registry,buf):
    # One exchange round per owner. Each participant can receive at most
    # one handle from each authenticated peer. Abstract names have no files.
    local=buf.rank;world=buf.n
    pids=[r[0]for r in registry]
    if len(pids)!=world or len(set(pids))!=world or pids[local]!=os.getpid():raise RuntimeError('unexpected group')
    for i in range(world):
        if local==i:
            missing=set(range(world))-{i}
            for other in range(world-1):
                s,_=sock.accept()
                with s:
                    s.settimeout(8.)
                    x=pids.index(peer_pid(s))
                    if x not in missing or s.recv(1)!=bytes([x]):raise RuntimeError('rank disagreement')
                    if socket.send_fds(s,[bytes([i])],[buf.fd.value])!=1:raise RuntimeError('descriptor failed')
                    if s.recv(1)!=b'+':raise RuntimeError('peer import')
                    missing.remove(x)
            buf.close_fd()
        else:
            with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)as s:
                s.settimeout(16.);s.connect(registry[i][1])
                if peer_pid(s)!=pids[i]:raise RuntimeError('wrong peer')
                s.sendall(bytes([local]))
                b,fds,flags,_=socket.recv_fds(s,1,1,flags=socket.MSG_CMSG_CLOEXEC)
                try:
                    if len(fds)!=1 or b!=bytes([i])or flags&socket.MSG_CTRUNC:raise RuntimeError('invalid CUDA descriptor')
                    buf.register(i,fds[0])
                finally:
                    for item in fds:os.close(item)
                s.sendall(b'+')
def consensus(group,status):
    all_status=[None]*dist.get_world_size(group)
    dist.all_gather_object(all_status,int(status),group=group)
    return all(x==0 for x in all_status)
def prove(buf,group):
    if len(set(buf.addr))!=buf.n or min(buf.addr)<=0:raise RuntimeError('window identity')
    for seed in (0x724019a3,0x8e1dc29f,0x4b357340):
        if not consensus(group,buf.api.verify_send22(buf.handle,seed)):raise RuntimeError('isolated transfer failed')
        if not consensus(group,buf.api.verify_get22(buf.handle,seed)):raise RuntimeError('owner or guard mismatch')
    return (buf.size//4//buf.n)*buf.n*buf.n*3
def initialize(group,library,span=8<<20):
    n=dist.get_world_size(group);r=dist.get_rank(group)
    if n>1 and os.getenv('P102_ISOLATED_PEER_CHECK')!='allocated-windows':raise RuntimeError('peer test disabled')
    if dist.get_backend(group)!='gloo' or not 1<=n<=8:raise RuntimeError('expected local CPU group')
    buf=Map22(library,r,n,span)
    try:
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)as listener:
            listener.settimeout(14.)
            name=b'\0r18-q-vmm-'+secrets.token_bytes(21)
            listener.bind(name);listener.listen(n)
            registry=[None]*n
            dist.all_gather_object(registry,(os.getpid(),name),group=group)
            buf.start()
            dist.barrier(group=group)
            connected(listener,registry,buf)
            dist.barrier(group=group)
        checks=prove(buf,group)
        return buf,checks
    except BaseException:
        buf.close()
        raise
def test(n,rank,sync):
    import datetime
    torch.set_num_threads(1);torch.cuda.set_device(rank)
    guard=torch.empty(64,device='cuda');guard.fill_(7.);torch.cuda.synchronize()
    dist.init_process_group('gloo',init_method=sync,world_size=n,rank=rank,timeout=datetime.timedelta(seconds=44))
    try:
        for span in (2<<20,8<<20):
            obj,nwords=initialize(dist.group.WORLD,Path(__file__).resolve().with_name('libmap22.so'),span)
            assert guard.eq(7.).all()
            if rank==0:print('verified',n,span,nwords,flush=True)
            dist.barrier()
            obj.close()
            dist.barrier()
    finally:
        dist.destroy_process_group()
def _entry(rank,n,uri):test(n,rank,uri)
if __name__=='__main__':
    import sys,tempfile,torch.multiprocessing as mp
    n=int(sys.argv[1]);assert n in (1,2,4,8)
    with tempfile.TemporaryDirectory(dir='/dev/shm')as td:
        start='file://'+td+'/rendezvous'
        if n==1:test(1,0,start)
        else:mp.spawn(_entry,nprocs=n,args=(n,start))

