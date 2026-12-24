"""M5/M6/M8 only. Three 4-byte device selectors, updated before a serial request.
No code in this module supplies tokens, routing IDs, masks, probabilities,
or arithmetic activations. Nonstandard inputs remain on the original policy.
"""
from pathlib import Path
import ctypes as c,os,hashlib,stat,json,functools
REV='530'
ROOT=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19')
MARK='_owner_address469'
LIB_SHA='52285fa8e37dd57f6ee5a5ab7305ee725da47f055cc0139f21a5c537b4c5f9d5'
WIDTHS=(5,6,8)
seen={(a,t):set()for a in WIDTHS for t in (0,1)}
def knob():
    f=ROOT/'route80'/('tails'+REV+'.mode')
    try:
        u=f.lstat()
        if (f.resolve()!=f or u.st_nlink!=1 or u.st_uid!=os.getuid()or u.st_mode&0o077 or not stat.S_ISREG(u.st_mode)
                or not 6<=u.st_size<=9):return
        raw=f.read_bytes()
        fields=tuple(int(a)for a in raw.split())
        if (len(fields)==3 and all(0<=a<=36 for a in fields)and any(fields)and
            raw==(' '.join(map(str,fields))+'\n').encode()):return fields
    except (OSError,RuntimeError,ValueError,OverflowError):pass
def note(x,family,flags,level):
    x.pop(MARK,None)
    if (type(level)is not int or level!=100 or family not in ('serving','tools','length') or
        flags not in ('30','36') or x.get('p102_proposal','full')!='full' or
        x.get('p102_r11',2)!=2 or x.get('p102_r12',7)!=7 or
        x.get('p102_draft_budget','marginal')!='marginal' or
        any(x.get(k)for k in ('p102_lab','p102_carry','p102_qhead21','p102_private21','p102_head_key','p102_aux'))):return
    v=knob()
    if v:x[MARK]=list(v)
@functools.lru_cache(None)
def library():
    p=ROOT/'route418/libread469.so'
    info=p.lstat()
    if (p.resolve()!=p or not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid()or info.st_nlink!=1 or
       info.st_mode&0o022 or hashlib.sha256(p.read_bytes()).hexdigest()!=LIB_SHA):
        raise RuntimeError('unverified read-only hint module')
    f=c.CDLL(str(p)).serve469
    f.argtypes=[c.c_void_p]*7+[c.c_int]*3+[c.c_void_p]
    f.restype=c.c_int
    return f
class State:
    def __init__(self,owner):
        import torch
        self.op=library()
        self.profile=torch.zeros(3,dtype=torch.int32,device=owner.device)
        self.ptr=self.profile.data_ptr()
        self.number=(0,0,0)
        self.bank=owner.order.data_ptr()
        if self.ptr%4 or self.bank%64 or owner.order.shape!=(40,16) or not owner.order.is_contiguous()or owner.order.dtype!=torch.int32:
            raise RuntimeError('unrecognized predictor hint extent')
    def select(self,table,params,logger):
        n=(getattr(params,'extra_args',None)or{}).get(MARK,0)
        if not (isinstance(n,(tuple,list))and len(n)==3 and all(type(v)is int and 0<=v<=36 for v in n)):n=(0,0,0)
        n=tuple(n)
        if n==self.number:return
        import torch
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed
        if (table.flight is not None or self.ptr!=self.profile.data_ptr()or table.order.data_ptr()!=self.bank or
            torch.cuda.is_current_stream_capturing()or self.profile.device!=table.device):
            raise RuntimeError('cannot change active read policy')
        with gpu_sync_allowed():
            stream=torch.cuda.current_stream(table.device)
            stream.synchronize()
            for j,v in enumerate(n):
                self.profile[j:j+1].fill_(v)
            stream.synchronize()
        self.number=n
        logger.info('p102 hint469 selected %d %d %d',*n)
def launch(m,second,up,down,u,v,order,flag,base,n,style,blocks,layout,kind,a,b,stream):
    from vllm_sm80.distributed.p102_history18 import state
    if m not in WIDTHS or state is None:return
    edge=13 if m==8 else 11
    # Baseline semantics are layout3 small W1 in M5/6, and layout4 in M8.
    # Entry-only. Order is 16-wide even when some predicted IDs are absent.
    num=3 if second else edge-5
    beg=edge if second else 5
    expected=(beg,num,0 if m==8 and not second else 1,32 if m==8 and not second else 48,
              4 if m==8 else 3,3 if second else -1,0 if second else 5,
              (16 if m==8 else 14)if second else edge)
    if second not in (0,1)or (base,n,style,blocks,layout,kind,a,b)!=expected:
        raise RuntimeError('read-only hint geometry changed')
    import torch
    table=state.forecast83
    cache=table.hints401.fan469
    if (not torch.cuda.is_current_stream_capturing()or stream!=torch.cuda.current_stream(table.device).cuda_stream
        or table.order.shape!=(40,16)or not table.order.is_contiguous()or table.order.dtype!=torch.int32
        or table.order.data_ptr()!=cache.bank or (order-cache.bank)%64 or cache.ptr!=cache.profile.data_ptr()
        or cache.profile.dtype!=torch.int32 or cache.profile.numel()!=3 or not cache.profile.is_contiguous()):
        raise RuntimeError('unexpected prefetch selection')
    layer=(order-cache.bank)//64
    if layer not in table.bank or layer in (0,1,14) or not 2<=layer<40:
        raise RuntimeError('invalid forecast owner')
    w1,w2=state.sources[layer]
    live=state.extra26.switch
    if (w1.data_ptr()!=up or w2.data_ptr()!=down or order!=table.order[layer].data_ptr()
        or w1.shape!=(384,320,1280)or w2.shape!=(384,20,10240)
        or w1.element_size()!=4 or w2.element_size()!=4 or live.data_ptr()!=flag or live.dtype!=torch.int32
        or live.numel()!=1 or any(z.device!=table.device or not z.is_contiguous()or not z.is_cuda for z in
          (cache.profile,live,w1,w2,table.order)) or min(u,v)<=0 or (u|v)&127):
        raise RuntimeError('unapproved hint offset')
    r=cache.op(up,down,u,v,order,flag,cache.ptr+4*WIDTHS.index(m),second,m,blocks,stream)
    if r:raise RuntimeError('prefetch dispatch rejected')
    book=seen[m,second]
    if layer not in book:
        book.add(layer)
        if len(book)==37:
            from vllm.logger import init_logger
            init_logger('vllm.read469').info('p102 read469 position=%d width=%d layers=37',second,m)
    return 0
