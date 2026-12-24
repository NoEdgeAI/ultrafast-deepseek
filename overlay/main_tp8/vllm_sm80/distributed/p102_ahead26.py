"""Additional history slots for read hints only. Past counts and the previous
layer's complete route are never exposed to actual expert selection."""
from pathlib import Path
import ctypes as c,hashlib,os,stat
import torch
from vllm.logger import init_logger
logger=init_logger('vllm.read26')
DIGEST='f40be692a029584218411ba1493f6fbd3552a29ef78e7c7fc04fe9176a2a9fe7'
def active():
    return os.getenv('P102_EXTRA26')=='verified'
def requested():
    s=os.getenv('P102_EXTRA26_SELECT','')
    if not s:return False
    p=Path(s)
    try:
        a=p.lstat()
        return (p.resolve()==p and stat.S_ISREG(a.st_mode)and a.st_uid==os.getuid()and a.st_nlink==1
                and not a.st_mode&0o077 and a.st_size<12 and p.read_text().strip()=='on')
    except (OSError,ValueError):return False
class Add:
    def __init__(self,book):
        p=Path(__file__).resolve().with_name('libhistory26.so')
        if p.is_symlink()or p.stat().st_uid!=os.getuid()or p.stat().st_mode&0o022 or hashlib.sha256(p.read_bytes()).hexdigest()!=DIGEST:
            raise RuntimeError('unverified read hint kernel')
        self.lib=c.CDLL(str(p));self.read=self.lib.ahead25
        self.read.argtypes=[c.c_void_p]*4+[c.c_int]*5+[c.c_void_p];self.read.restype=c.c_int
        assert book.live.is_contiguous()and book.live.dtype==torch.int32 and book.live.shape==(40,8)
        assert book.live.stride()==(8,1)and all(t.order==book.live[l].data_ptr()for l,t in enumerate(book.refresh))
        for (layer,m),(entry,ctas)in book.tables.items():
            assert entry.order==book.live[layer].data_ptr()
            assert entry.want in (4,5)and entry.down==entry.want and 32<=ctas<=192
        level=self.lib.top26
        level.argtypes=book.quant.argtypes;level.restype=book.quant.restype
        book.quant=level
        if book.prior24 is not None:
            prev=self.lib.cross26
            prev.argtypes=book.prior24.call.argtypes;prev.restype=book.prior24.call.restype
            book.prior24.call=prev
        self.switch=torch.zeros(1,dtype=torch.int32,device=book.device)
        self.intent=0
        self.called=set()
        logger.info('p102 verified extra expert slots 26')
    def select(self,book):
        self.intent=int(bool(book.current)and requested())
        self.switch.fill_(self.intent)
    def preload(self,book,layer,m):
        # Seven rows lost most of the margin in the new attention graph.
        from .p102_forecast83 import active
        more95=active() is not None
        if not more95 and m==7:return
        if m not in (4,5,6,7,8)or (layer,m)not in book.tables:return
        desc,_=book.tables[layer,m]
        dw,dd=book.sources[layer]
        base=desc.want
        n=3 if m==4 else 8-base
        assert base+n<=8 and 1<=n<=4
        if (dw.data_ptr()!=desc.up or dd.data_ptr()!=desc.dn or
            dw.shape!=(384,320,1280)or dd.shape!=(384,20,10240)or
            dw.element_size()!=4 or dd.element_size()!=4 or
            not dw.is_contiguous()or not dd.is_contiguous()or
            desc.order!=book.live[layer].data_ptr()or self.switch.device!=dw.device):
            raise RuntimeError('changed expert prefetch layout')
        from .p102_forecast83 import early83
        order83=early83(book,layer,m,desc.order)
        if more95:
            # Address lists are frozen by the graph capture, with all
            # actual addresses obtained at replay after predictor completion.
            intervals={4:(4,1,48),5:(6,1,48),6:(6,1,48),7:(6,1,48),8:(8,0,32)}
            nr,style,ctas=intervals[m]
            # The installed prior changes the 4 and 5 row cases from
            # four to five late reads, independent of its selection bit.
            required95={4:9,5:11,6:11,7:11,8:13}
            if (book.prior24 is None or base!=5 or desc.down!=5 or base+nr!=required95[m]
                or nr<=0 or base+nr>16 or order83==desc.order
                or order83!=book.forecast83.order[layer].data_ptr()):
                raise RuntimeError('invalid expanded address range')
            from .p102_pre164 import warm
            rc=warm(book.forecast83.read95,m,0,desc.up,desc.dn,order83,self.switch.data_ptr(),base,nr,style,ctas,
                         torch.cuda.current_stream(dw.device).cuda_stream)
        else:
            rc=self.read(desc.up,desc.dn,order83,self.switch.data_ptr(),1,base,n,1,32,
                         torch.cuda.current_stream(dw.device).cuda_stream)
        if rc:raise RuntimeError('early expert read '+str(rc))
        self.called.add((layer,m))
        if len(self.called)in (1,37,74,111,148):
            logger.info('p102 early expert reads captured=%d',len(self.called))
    def audit(self,book,m):
        if self.intent!=int(self.switch.item()):raise RuntimeError('p102 audit discrepancy feed26')
        if self.intent and m in (4,5,6,8)and sum(v==m for _,v in self.called)!=37:
            raise RuntimeError('p102 audit discrepancy feed26 count')
def attach(book):
    return Add(book)if active()else None
def preload(layer,m):
    if not active():return
    from . import p102_history18
    b=p102_history18.state
    if b is None or b.extra26 is None:raise RuntimeError('no history for early reads')
    b.extra26.preload(b,layer,m)
