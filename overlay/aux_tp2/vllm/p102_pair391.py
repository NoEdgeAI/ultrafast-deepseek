"""BF16 peer DMA with host memory events and a pre-publication health gate."""
import ctypes as ct
import hashlib
import os
from pathlib import Path

import torch

LIB="727b2aad4734730e1835fd0077ba9e129e554c5922ea1404a1777ade84383979"


def library():
    path=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route347/libpair391.so')
    st=path.lstat()
    if (path.resolve()!=path or st.st_uid!=os.getuid() or not path.is_file() or st.st_nlink!=1
            or st.st_mode&0o022 or hashlib.sha256(path.read_bytes()).hexdigest()!=LIB):
        raise RuntimeError("unapproved stream transfer library")
    lib=ct.CDLL(str(path))
    lib.raw391.argtypes=[ct.c_void_p]*3+[ct.c_int]*2+[ct.c_void_p]
    lib.raw391.restype=ct.c_int
    lib.healthy391.argtypes=[ct.c_void_p]
    lib.healthy391.restype=ct.c_int
    return lib


def send(pair,y,dst,stream):
    from vllm.models.deepseek_v4_1.nvidia.p102_tower_probe import _peer as peer
    n=len(y)
    if (peer is None or not peer.active or peer.depth305!=12 or peer.extra342
            or peer.ch.strip308 not in (1,2) or peer.ctrl.get(47)!=341 or not peer.id):
        return pair.lib.transfer(pair.ctx,y.data_ptr(),dst.data_ptr(),y.numel()*2,pair.chunk,stream.cuda_stream)
    assert n in (2048,2042) and y.shape==dst.shape==(n,5120)
    assert y.dtype==dst.dtype==torch.bfloat16 and y.is_contiguous() and dst.is_contiguous()
    assert peer.ctrl.get(41)==peer.id and pair.rank==peer.rank and pair.stride==4096*10240
    assert not torch.cuda.is_current_stream_capturing() and stream==torch.cuda.current_stream(y.device)
    if getattr(peer,"epoch391",-1)!=peer.id:
        peer.epoch391=peer.id
        peer.link391=pair
        peer.count391=[0,0]
    segment=int(n==2042)
    assert peer.count391[0]-peer.count391[1]==segment and peer.link391 is pair
    peer.count391[segment]+=1
    return pair.lib.raw391(pair.ctx,y.data_ptr(),dst.data_ptr(),y.numel()*2,2<<20,stream.cuda_stream)


def validate(peer):
    if getattr(peer,"epoch391",-1)!=peer.id:
        return
    pair=peer.link391
    if not pair.lib.healthy391(pair.ctx):
        raise RuntimeError("TP2 peer transfer timed out")
    if peer.ctrl.get(57)==peer.id:
        return
    left,right=peer.count391
    assert left==right==(peer.seq+1)*14
    if peer.seq+1==peer.limit:
        print("raw391",peer.rank,peer.id,left,right,flush=True)
