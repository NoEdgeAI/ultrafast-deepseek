"""An opt-in implementation of the two-segment transport on R344.

The CPU reduction sums in the original order. Individual ranks touch
disjoint pages before CUDA registration. Both inputs and results use the
same registered capacity and order as the original.
"""
from pathlib import Path
import ctypes as ct
import hashlib
import os

import torch
from vllm.logger import init_logger

log = init_logger("vllm.p102_joint350")
HERE = Path(__file__).resolve().parent
RECEIPT = "9977bf4f8be52436b8a2e8c17fc4626a8adbb3c11e6473a35f4d05b21da0a25d"
TILE = 5120 * 1024
BYTES = 4096 * 10240


def prepare(link):
    if link.kind != "sum":
        return
    path = HERE / "libpair357.so"
    info = path.lstat()
    if (path.resolve()!=path or not path.is_file() or info.st_uid!=os.getuid()
            or info.st_nlink!=1 or info.st_mode&0o022
            or hashlib.sha256(path.read_bytes()).hexdigest()!=RECEIPT):
        raise RuntimeError("TP8 reduction library mismatch")
    v,i=ct.c_void_p,ct.c_int
    lib=ct.CDLL(str(path))
    lib.create_pipe357.argtypes=[]
    lib.create_pipe357.restype=v
    lib.release_pipe357.argtypes=[v]
    lib.release_pipe357.restype=None
    lib.cpu_start357.argtypes=[v,i,i,i,i]
    lib.cpu_start357.restype=v
    lib.cpu_release357.argtypes=[v]
    lib.cpu_release357.restype=None
    lib.paired357.argtypes=[v]*5+[i]*4+[v,v,i,i,v]
    lib.paired357.restype=i
    if link.workers!=24 or link.gpu or link.slot_bytes!=BYTES:
        raise RuntimeError("incompatible host transport")
    link.combo348=lib
    link.completion348=None
    link.extra348=None
    link.pending348=None
    link.last366=[None,None]


def map_output(link,addr):
    # All mappings are shared. Alternating physical 4 KiB pages between
    # ranks on socket 0 and socket 1 distributes the output read traffic.
    if link.rank in (0,2):
        begin = 0 if link.rank==0 else 4096
        for offset in range(begin,BYTES,8192):
            ct.memset(addr+offset,0,4096)


def allocate(link):
    with torch.cuda.device(link.device):
        link.extra348=link.combo348.create_pipe357()
        if not link.extra348:
            raise RuntimeError("TP8 segment initialization")
    if link.rank==2:
        link.crew=link.combo348.cpu_start357(link.host_ptr,link.slot_bytes,link.workers,-7,1)
        if not link.crew:
            raise RuntimeError("TP8 host worker initialization")


def close(link):
    if link.crew:
        link.combo348.cpu_release357(link.crew)
        link.crew=None
    if getattr(link,"extra348",None):
        link.combo348.release_pipe357(link.extra348)
        link.extra348=None


def flush(link):
    for complete in link.last366:
        if complete is not None:
            torch.cuda.current_stream(link.device).wait_event(complete)
    link.last366=[None,None]
    link.pending348=None


def combine(link, x, y, work, main):
    from vllm import p102_live
    job=p102_live.active
    if (job is None or not job.active or job.failed or not job.chunk350 or
        not job.text274 or job.depth305!=12 or job.step>=job.limit or
        len(x) not in (1920,2170) or x.shape[1:]!=(5120,) or x.dtype!=torch.bfloat16 or
        not link._registered or link.disabled or torch.cuda.is_current_stream_capturing()):
        return None
    if not (x.is_contiguous() and y.is_contiguous() and x.device==y.device==link.device
            and x.data_ptr()%16==0 and y.data_ptr()%16==0 and x.shape==y.shape
            and y.dtype==x.dtype and link.slot_bytes==BYTES):
        raise RuntimeError("unexpected two-segment tensors")
    part=1 if len(x)==1920 else 2
    if part==1:
        if link.pending348 is not None:
            raise RuntimeError("a segment is missing its partner")
        if link.completion348 is None:
            for _ in range(5):
                candidate=torch.cuda.Stream(device=x.device)
                if candidate.cuda_stream not in (main.cuda_stream,work.cuda_stream):
                    link.completion348=candidate
                    break
        done=link.completion348
        if done is None or done.cuda_stream in (main.cuda_stream,work.cuda_stream):
            raise RuntimeError("no independent completion stream")
    else:
        if link.pending348 is None:
            return None
        done=link.completion348
    previous=link.last366[part-1]
    if previous is not None:
        work.wait_event(previous)
    rc=link.combo348.paired357(x.data_ptr(),y.data_ptr(),link.dev_base,link.host_ptr,
        link.seq.data_ptr(),link.rank,x.numel()*2,link.slot_bytes,link.workers,
        work.cuda_stream,link.extra348,job.chunk350,part,done.cuda_stream)
    if rc:
        raise RuntimeError(("paired TP8 submission",rc))
    event=done.record_event()
    link.pending348=event if part==1 else None
    link.last366[part-1]=event
    job.issued350[part-1]+=1
    return event


def audit(owner,states):
    """Join both receives before the synchronous reference reuses the slots."""
    from vllm.distributed import get_tp_group
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    link=get_tp_group().device_communicator.p102_link.large
    if len(states)!=2 or link.pending348 is not None:
        raise RuntimeError("unbalanced segments")
    results = [s[0] for s in states]
    with gpu_sync_allowed():
        for y,desc in results:
            if desc is None:
                raise RuntimeError("missing output reduction")
            torch.cuda.current_stream(y.device).wait_event(desc[0])
        for y,desc in results:
            z=link.apply(desc[1])
            if not torch.equal(z.view(torch.int16),y.view(torch.int16)):
                raise RuntimeError("two-segment reference mismatch")
            owner.compared350+=y.numel()
