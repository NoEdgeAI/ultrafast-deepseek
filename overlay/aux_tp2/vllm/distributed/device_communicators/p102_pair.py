"""Offline pairwise BF16 SUM via two registered host buffers; no driver modifications."""
import ctypes as c
import os,sys,mmap,time,math
from pathlib import Path
import torch,torch.distributed as dist
class Pair:
 stride=4096*5120*2
 size=4096+2*stride
 def __init__(self,cpu_group,device):
    self.rank=dist.get_rank(cpu_group)
    assert dist.get_world_size(cpu_group)==2 and os.environ.get('P102_PAIR')=='1'
    assert 0<=self.rank<2
    self.chunk=int(os.getenv('P102_PAIR_CHUNK','1048576'))
    self.dev=device
    from vllm.p102_pair391 import library
    self.lib=library()
    V,I=c.c_void_p,c.c_int
    for name,types in [('create_peer',[V,I,I,c.POINTER(V)]),('transfer',[V,V,V,I,I,V]),('release_peer',[V])]:
        op=getattr(self.lib,name);op.argtypes=types;op.restype=I
    self.ctx=V()
    self.path=Path('/dev/shm')/('p102-pair-'+str(os.getuid())+'-'+os.environ['P102_PAIR_ID'])
    assert self.path.parent==Path('/dev/shm')
    if self.rank==0:
        with self.path.open('xb')as f:
            self.path.chmod(0o600);os.posix_fallocate(f.fileno(),0,self.size)
    dist.barrier(group=cpu_group)
    with self.path.open('r+b')as f:self.mm=mmap.mmap(f.fileno(),self.size)
    ptr=c.addressof(c.c_ubyte.from_buffer(self.mm))
    r=self.lib.create_peer(ptr,self.rank,self.stride,c.byref(self.ctx))
    if r:raise RuntimeError(('register pair',r))
    dist.barrier(group=cpu_group)
    if self.rank==0:self.path.unlink()
 def reduce(self,x):
    assert x.is_contiguous()and x.dtype==torch.bfloat16 and x.is_cuda and x.device.index==torch.cuda.current_device()
    assert 1<=x.numel()<=self.stride//2 and not torch.cuda.is_current_stream_capturing()
    t=torch.empty_like(x)
    rc=self.lib.transfer(self.ctx,x.data_ptr(),t.data_ptr(),x.numel()*x.element_size(),self.chunk,torch.cuda.current_stream(x.device).cuda_stream)
    if rc:raise RuntimeError(('TP2 transfer',rc))
    return t.add_(x)
 def close(self):
    if self.ctx:
        rc=self.lib.release_peer(self.ctx);self.ctx=None;self.mm.close()
        if rc:raise RuntimeError(('unregister pair',rc))
def worker(rank,path):
    import json,statistics
    torch.set_num_threads(1);torch.cuda.set_device(rank)
    torch.manual_seed(25+rank)
    dist.init_process_group('gloo',init_method='file://'+str(path),rank=rank,world_size=2)
    pg=dist.new_group([0,1],backend='nccl')
    a=Pair(dist.group.WORLD,torch.device('cuda',rank))
    def baseline(x):
        out=x.clone()
        dist.all_reduce(out,group=pg)
        return out
    for m in [1280,2048,4090,4096]:
        x=torch.randn((m,5120),device='cuda',dtype=torch.bfloat16)
        for size in (0,262144,524288,1048576,2097152,4194304,8388608,41943040):
            fn=a.reduce if size else baseline
            a.chunk=size
            for i in range(5):
                x.normal_();ref=baseline(x);z=fn(x)
                assert torch.equal(ref.view(torch.int16),z.view(torch.int16)),(rank,m,size,(ref!=z).sum().item())
            first,last=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            elapsed=[]
            for _ in range(17):
                first.record()
                for j in range(4):out=fn(x)
                last.record();last.synchronize()
                elapsed.append(first.elapsed_time(last)/4)
            rows=[None,None]
            dist.all_gather_object(rows,elapsed)
            if not rank:
                vals=list(map(max,zip(*rows)))
                print(json.dumps(dict(m=m,bytes=x.numel()*2,chunk=size,ms=statistics.median(vals),hi=max(vals),
                    gbs=x.numel()*2/1e6/statistics.median(vals),checks=5)),flush=True)
    a.close()
    dist.destroy_process_group(pg);dist.destroy_process_group()
if __name__=='__main__':
    import tempfile,secrets
    os.umask(0o077)
    os.environ['P102_PAIR']='1';os.environ['P102_PAIR_ID']=secrets.token_hex(8)
    with tempfile.TemporaryDirectory() as path:
        torch.multiprocessing.spawn(worker,(Path(path)/'rank_info',),nprocs=2,join=True)
