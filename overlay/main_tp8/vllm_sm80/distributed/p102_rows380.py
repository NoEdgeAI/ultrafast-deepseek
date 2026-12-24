"""Single-sequence WO_B exchange. Restrict this to the segmented encoder.
The quantized activations and all eight weights are in the original layout.
"""
import ctypes as ct
import hashlib
import os
from pathlib import Path

import torch
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

LIBRARY = "e6cb83ab565fe894f1424d8101774b5f11fdcf1d7e044eb3d9ac5b157a905cbe"
HEADER = 16384
STRIDE = 3 << 20
MAX_ROWS = 2170
_abi = None


def library():
    global _abi
    if _abi is None:
        path = Path(__file__).with_name("librow380.so")
        st = path.lstat()
        if (path.resolve()!=path or not path.is_file() or st.st_uid!=os.getuid()
                or st.st_nlink!=1 or st.st_mode & 0o022 or
                hashlib.sha256(path.read_bytes()).hexdigest()!=LIBRARY):
            raise RuntimeError("unverified WO_B library")
        mod = ct.CDLL(str(path))
        v,i = ct.c_void_p,ct.c_int
        mod.rows380.argtypes=[v]*6+[ct.c_size_t]+[v]*3+[i]*4+[v]
        mod.rows380.restype=i
        mod.scratch380.argtypes=[i]
        mod.scratch380.restype=ct.c_size_t
        _abi=mod
    return _abi


def reserve(link, header):
    # The generic all-gather uses only slots 0..7. The original shared
    # allocation already includes one spare slot after those eight.
    if link.kind!="gather":
        return
    assert link.world_size==8 and link.slot_bytes==4096*6400
    offset=header+8*link.slot_bytes
    assert header>=HEADER and offset+HEADER+8*STRIDE<=link.seg_bytes
    assert (MAX_ROWS+7)//8*10240<=STRIDE
    link.row_offset380=offset
    begin=link.host_ptr+offset
    if link.rank==0:
        ct.memset(begin,0,HEADER)
    ct.memset(begin+HEADER+link.rank*STRIDE,0,STRIDE)


def select(meta, path, safe):
    if not meta.get("signed322") or meta.get("chunk350") or not safe(path):
        return
    rule=path.read_text().strip()
    options={"probe2":2,"probe6":6,"probe10":10,"live2":2,"live6":6,"live10":10}
    if rule in options and (rule.startswith("live") or meta.get("trace273")):
        meta["rows380"]=options[rule]


def capture(owner,x,xs,w,ws,layer,shadow):
    from . import p102link
    pending=getattr(p102link._defer,"active",None)
    if pending is None or len(pending)!=5:
        return False
    index=pending[3]
    if index in (0,1) and getattr(owner,'front454',None)is not None:
        # The two extra copies belong to the current request, not to
        # the weight layer, and cannot replace the persistent table.
        owner=owner.front454
        layer=owner.layers[index]
    elif not (2<=index<2+owner.rows380):
        return False
    from vllm.p102_late460 import certified as after460
    if not after460(owner,index,shadow):
        assert not owner.chunk350 and owner.signed322 and owner.mx341
    assert w.shape==(1024,5120) and ws.shape==(5120,32) and w.dtype==torch.float8_e4m3fn
    assert xs.shape==(len(x),32) and ws.dtype==xs.dtype==torch.uint8
    assert len(x) in (1920,2170) and len(x)==pending[0] and pending[4] is None
    from vllm.distributed import get_tp_group
    ag=get_tp_group().device_communicator.p102_link.ag
    assert ag._registered and not ag.disabled and x.device==ag.device and owner.rank==ag.rank
    stamp=(w.data_ptr(),ws.data_ptr(),index)
    if not hasattr(layer,"_replicas380"):
        all_w=ag.apply(w.view(torch.uint8))
        all_ws=ag.apply(ws)
        assert all_w.shape==(8,1024,5120) and all_ws.shape==(8,5120,32)
        with gpu_sync_allowed():
            if (not torch.equal(w.view(torch.uint8),all_w[ag.rank]) or
                    not torch.equal(ws,all_ws[ag.rank])):
                raise RuntimeError("WO_B shard transfer mismatch")
        layer._replicas380=(stamp,all_w,all_ws)
    stored,all_w,all_ws=layer._replicas380
    if stamp!=stored:
        raise RuntimeError("WO_B tensor changed after transfer")
    if not hasattr(ag,"_work380"):
        amount=library().scratch380(MAX_ROWS)
        assert 0<amount<32<<20
        scratch=torch.empty(amount,dtype=torch.uint8,device=x.device)
        seq=torch.zeros(1,dtype=torch.int32,device=x.device)
        ag._work380=(scratch,seq)
    owner.used380.add(index)
    pending[4]=(x,xs,all_w,all_ws,ag,owner)
    assert shadow==owner.check320
    return not shadow


def bypass(pending):
    return len(pending)==5 and pending[4] is not None and not pending[4][-1].check320


def submit(kernel, y):
    x,xs,w,ws,ag,owner=kernel
    work=torch.cuda.current_stream(y.device)
    scratch,seq=ag._work380
    args=[t.data_ptr() for t in (x,xs,w,ws,y,scratch)]
    status=library().rows380(*args,scratch.numel(),ag.dev_base+ag.row_offset380,
               ag.host_ptr+ag.row_offset380,seq.data_ptr(),ag.rank,len(x),STRIDE,0,work.cuda_stream)
    if status:
        raise RuntimeError(("row projection",status))
    owner.count380+=1


def launch(state,y):
    kernel=state[4]
    owner=kernel[-1]
    host=state[1]
    assert host is not None and y.data_ptr()==state[2].data_ptr() and y.shape==(state[0],5120)
    if owner.check320:
        candidate=torch.empty_like(y)
        submit(kernel,candidate)
        reference,descriptor=host.launch(y,False)
        with gpu_sync_allowed():
            torch.cuda.current_stream(y.device).wait_event(descriptor[0])
            if not torch.equal(candidate.view(torch.int16),reference.view(torch.int16)):
                from vllm.p102_late460 import certified as after460
                if after460(owner,state[3],True):
                    owner.drift+=1
                else:
                    raise RuntimeError("row projection differs from ordered BF16")
        owner.compared380+=y.numel()
        return reference,None
    main=torch.cuda.current_stream(y.device)
    stream=getattr(host,"ar_side",None)
    if stream is None or stream.cuda_stream==main.cuda_stream:
        submit(kernel,y)
        return y,None
    stream.wait_stream(main)
    with torch.cuda.stream(stream):
        submit(kernel,y)
        finished=stream.record_event()
    # The ordinary stream consumes this result only after ready(). Keep
    # activation inputs alive to that point, even during a canceled request.
    # Temporary gathered weights must outlive reads on the auxiliary
    # CUDA stream, even if the request is cancelled before ready().
    tracked=4 if hasattr(owner,'layers')else 2
    for tensor in (*kernel[:tracked],y):
        tensor.record_stream(stream)
    return y,(finished,kernel)


def finish(owner, log):
    if not owner.rows380:
        return
    if (owner.count380!=owner.limit*owner.rows380*2 or
            owner.compared380!=(owner.limit*owner.rows380*4090*5120 if owner.check320 else 0) or
            owner.used380!=set(range(2,2+owner.rows380))):
        raise RuntimeError(("row counters",owner.count380,owner.compared380,owner.used380))
    log.info("p102 row380 %d %d %d %d %d",owner.rank,owner.limit,owner.rows380,owner.count380,owner.compared380)
