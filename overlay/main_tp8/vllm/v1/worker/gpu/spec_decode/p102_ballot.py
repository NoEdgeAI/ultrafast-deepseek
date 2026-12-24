"""Exchange the exact draft local maximum in one 64-bit ticket.
The score is carried as all 32 original bits. Block order breaks ties.
The target head and correction path do not invoke this specialization.
"""
from pathlib import Path
import os,ctypes as c,torch
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
log=init_logger(__name__)
transport=None
class Transport:
    def __init__(self,bus,rank):
        assert bus._registered and not bus.disabled and bus.rank==rank
        self.address=bus.dev_base+bus._p102_word_offset
        assert self.address%128==0
        self.rank=rank
        self.seq=bus._p102_word_count
        self.lib=c.CDLL(str(Path(__file__).with_name('libpick14.so')))
        self.op=self.lib.ballot14
        self.op.argtypes=[c.c_void_p]*5+[c.c_int]*5+[c.c_void_p]
        self.op.restype=c.c_int
        self.first=True
    def apply(self,vec,ids,out):
        assert vec.device==ids.device==out.device==self.seq.device
        assert vec.dtype==torch.float32 and vec.shape==(1,2,32)and vec.is_contiguous()
        assert out.numel()==ids.numel()==1 and out.dtype in (torch.int64,torch.int32)
        # A singleton request has only slot 0 and sentinel -1.
        assert ids.dtype in (torch.int32,torch.int64)
        rc=self.op(vec.data_ptr(),ids.data_ptr(),out.data_ptr(),self.address,self.seq.data_ptr(),
                   self.rank,8,16,out.element_size(),0,torch.cuda.current_stream(vec.device).cuda_stream)
        if rc:raise RuntimeError(f'word exchange {rc}')
        return out
    def qualify(self,group):
        from .p102_full import _resolve
        device=self.seq.device;rank=group.rank_in_group
        cols=torch.arange(32,dtype=torch.int32,device=device)
        ok=[]
        for width in (torch.int32,torch.int64):
            for j in range(27):
                scores=(cols*257+rank*6007+j*7681)%301
                ids=rank*16384+cols*512+(97*j)%512
                if j%3==0:scores=scores//51
                if j%7==0:scores=scores*0
                scores=scores.float()
                scores.masked_fill_((ids>=129280)|(j%11==0),float('-inf'))
                vec=torch.stack((scores,ids.float()))[None].contiguous()
                slot=torch.full((1,),-1 if j%5==1 else 0,dtype=torch.int32,device=device)
                observed=torch.empty(1,dtype=width,device=device)
                actual=torch.empty_like(observed)
                all_rows=group.all_gather(vec,dim=0)
                _resolve[(1,)](all_rows,actual,slot,32,num_warps=2)
                self.apply(vec,slot,observed)
                ok.append(actual.eq(observed))
        with gpu_sync_allowed():
            if not bool(torch.stack(ok).all()):raise RuntimeError('P102 ballot order did not match')
        log.info('p102 packet15 exact positions=%d',len(ok))
def prepare():
    global transport
    if os.getenv('P102_WORD15')!='1' or transport is not None:return
    from vllm.distributed import get_tp_group
    group=get_tp_group()
    link=getattr(group.device_communicator,'p102_link',None)
    if group.world_size!=8 or link is None:return
    bus=link.ag_small
    if not getattr(bus,'_p102_word_offset',0):return
    t=Transport(bus,group.rank_in_group)
    t.qualify(group)
    transport=t
def draw(group,vec,ids,out):
    t=transport
    if t is None or group is None or vec.shape!=(1,2,32)or out.numel()!=1:return False
    if ids.numel()!=1 or ids.dtype not in (torch.int32,torch.int64)or out.dtype not in (torch.int32,torch.int64):return False
    assert group.world_size==8 and group.rank_in_group==t.rank
    t.apply(vec,ids,out)
    if t.first:
        log.info('p102 packet15 active intwidth=%d slotbytes=%d',out.element_size(),ids.element_size())
        t.first=False
    return True
