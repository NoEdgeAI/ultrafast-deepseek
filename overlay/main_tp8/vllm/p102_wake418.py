"""At request admission confirm device and host round-trip on all eight TP ranks.
No new operation runs on the per-token path. Numeric phase records only.
"""
import datetime,os,stat,struct,time
from pathlib import Path
import torch
import torch.distributed as dist
from vllm.distributed import get_tp_group
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.logger import init_logger
log=init_logger("vllm.p102.wake418")
_ROOT=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route418')
_PHYSICAL=(0,1,4,5,6,7,8,9)
_state=None
class Ready:
    def __init__(self,device):
        tp=get_tp_group()
        self.cpu=tp.cpu_group
        self.i=tp.rank_in_group
        self.dev=device
        assert tp.world_size==8 and 0<=self.i<8 and dist.get_world_size(self.cpu)==8
        assert dist.get_rank(self.cpu)==self.i and dist.get_backend(self.cpu)=='gloo'
        assert tuple(map(int,os.environ["CUDA_VISIBLE_DEVICES"].split(',')))==_PHYSICAL
        # Structural controls never depend on the user's prompt.
        self.n=0
        q=_ROOT/'health'
        assert q.resolve()==q and q.stat().st_uid==os.getuid()and not q.stat().st_mode&0o077
        self.fd=os.open(q/('worker-%d.bin'%self.i),os.O_RDWR|os.O_CREAT|os.O_CLOEXEC|os.O_NOFOLLOW,0o600)
        meta=os.fstat(self.fd)
        if not (meta.st_uid==os.getuid() and not meta.st_mode&0o077 and meta.st_nlink==1 and stat.S_ISREG(meta.st_mode)):
            raise ValueError("unsafe status file")
        self.pid=os.getpid()
        os.ftruncate(self.fd,0)
        os.ftruncate(self.fd,128*64)
        self.note(0)
        self.signal=torch.empty((256,),dtype=torch.int32,device=device)
        self.copy=torch.empty((256,),dtype=torch.int32,device='cpu',pin_memory=True)
        self.event=torch.cuda.Event()
    def note(self,phase):
        now=time.monotonic_ns()
        data=struct.pack('<8Q',418,self.pid,self.i,_PHYSICAL[self.i],self.n,phase,now,time.time_ns())
        if os.pwrite(self.fd,data,64*((self.n%32)*4+min(phase,3)))!=len(data):
            raise IOError('incomplete readiness record')
        return now
    def check(self):
        self.n+=1
        start=self.note(0)
        try:
            from vllm import p102_status462 as status462
            status462.entering(self.n)
            # Only the current stream is probed. Do not change either RNG.
            if torch.cuda.is_current_stream_capturing():raise RuntimeError("no readiness check in graph")
            value=(self.n%10000000)*8+self.i
            self.signal.fill_(value)
            self.copy.copy_(self.signal,non_blocking=True)
            self.event.record()
            while not self.event.query():
                if time.monotonic_ns()-start>6000000000:raise TimeoutError("device readiness stalled")
                time.sleep(.0001)
            if self.copy[0].item()!=value or self.copy[-1].item()!=value:
                raise RuntimeError("unexpected readiness marker")
            from vllm.p102_idle494 import release as _idle494
            _idle494(self,torch.cuda,log)
            from vllm.p102_memory444 import observe as observe444
            observe444(self,torch.cuda,log)
            local=self.note(1)
            # Reaching it after a successful probe keeps any lagging rank out
            # of the GPU shared-memory handshakes until its peers are ready.
            dist.monitored_barrier(group=self.cpu,timeout=datetime.timedelta(seconds=10),wait_all_ranks=True)
            end=self.note(2)
            if self.n<=2 or end-start>150000000:
                log.info("p102 ready418 rank=%d seq=%d local_us=%d barrier_us=%d",self.i,self.n,(local-start)//1000,(end-local)//1000)
        except BaseException:
            self.note(3)
            raise
def ready418(device):
    global _state
    with gpu_sync_allowed():
        if _state is None:_state=Ready(device)
        if _state.dev!=device:raise RuntimeError("unexpected TP device change")
        _state.check()
