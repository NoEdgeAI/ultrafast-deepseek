"""Sparse GPU timeline for decoder layers. Reads only a bounded stream of
device clock values, never prompt, hidden, routing or generated tokens.
"""
import ctypes as c,os,torch,json,statistics
from collections import Counter,defaultdict
from pathlib import Path
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
log=init_logger(__name__)
# Per-layer diagnostic markers require 36 launches per decode step.
# Keep tracking topology and full-step events; opt into the detailed markers at boot.
fine17=os.getenv('P102_FINE17','0')=='1'
pick={5:0,14:1,25:2,36:3}if fine17 else{}
_buf=None
mark=None
rank=-1
slot=None
section=0
width=0
track=False
regs=Counter()
seen=set()
keep=[]
def enable(device):
    global _buf,mark,rank
    if _buf is not None:return
    from vllm.distributed import get_tp_group
    rank=get_tp_group().rank_in_group
    _buf=torch.zeros(64,device=device,dtype=torch.int64)
    op=c.CDLL(str(Path(__file__).with_name('libblade.so'))).marker
    op.restype=c.c_int
    op.argtypes=[c.c_void_p,c.c_int,c.c_void_p]
    mark=op
    if mark(_buf.data_ptr(),0,torch.cuda.current_stream().cuda_stream):raise RuntimeError('GPU timer unavailable')
    _buf.zero_()

def tick(i):
    if slot is None:return
    rc=mark(_buf.data_ptr(),slot*16+i,torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError('Error marking device time')
def enter(idx,n):
    global layer16
    layer16=idx
    global slot,width,section,track
    track=bool(_buf is not None and 2<=n<=8)
    slot=pick.get(idx) if track else None
    section=0
    if track and idx==0:
        width=n
        regs.clear()
    tick(0)
def mlp():
    global section
    section=1
    tick(5)
def arstart(what,m):
    if track:regs[(section,what,m)]+=1
    tick(2 if section==0 else 6)
def arend():
    tick(3 if section==0 else 7)
def exit(idx):
    global slot,track
    tick(8)
    slot=None
    if track and idx==39 and width not in seen and torch.cuda.is_current_stream_capturing():
        seen.add(width)
        log.info('p102 bus_route rank=%d m=%d %s',rank,width,
          json.dumps([list(k)+[v]for k,v in regs.items()],separators=(',',':')))
    track=False
def snapshot(m):
    if fine17 and _buf is not None and 2<=m<=8 and len(keep)<328:keep.append((m,_buf.clone()))
def done():
    if not keep:return
    groups=defaultdict(list)
    with gpu_sync_allowed():raw=torch.stack([t for m,t in keep]).view(-1,4,16).cpu().tolist()
    for (m,_),times in zip(keep[6:],raw[6:]):
        for layer,pos in pick.items():
            z=times[pos][:9]
            if not z[0]or any(b<a for a,b in zip(z,z[1:]))or z[-1]-z[0]>2.e7:continue
            groups[(m,layer)].append([(b-a)*.001 for a,b in zip(z,z[1:])]+[(z[-1]-z[0])*.001])
    keep.clear()
    for (m,i),group in sorted(groups.items()):
        a=[len(group)]
        for col in zip(*group):
            a.append([round(statistics.median(col),3),round(statistics.mean(col),3),
                   round(sorted(col)[int(.95*(len(col)-1))],3)])
        log.info('p102 layer_us rank=%d m=%d layer=%d %s',rank,m,i,json.dumps(a,separators=(',',':')))

