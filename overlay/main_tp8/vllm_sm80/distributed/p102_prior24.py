"""Opt-in isolated cache hints. All W13/W2, BF16 and actual routing
addresses and arithmetic are the original ones. Never supplies route IDs
to either of the two expert projections: only the warm order is changed.
"""
from pathlib import Path
import os,ctypes as c,hashlib,stat
import torch
from vllm.logger import init_logger
log=init_logger('vllm.hints24')
P=Path(__file__).resolve().parent
class Prior(c.Structure):
    _fields_=[(k,c.c_void_p)for k in ('coeff','offset','count','prior','target','choice')]+[('first',c.c_int),('last',c.c_int)]
def source(name,expected):
    x=P/name;s=x.lstat()
    if not(stat.S_ISREG(s.st_mode)and s.st_uid==os.getuid()and not s.st_mode&0o022 and s.st_nlink==1 and x.resolve()==x):
        raise ValueError('invalid hint asset')
    if hashlib.sha256(x.read_bytes()).hexdigest()!=expected:raise ValueError('unexpected hint data')
    return x
def setting():
    if os.environ.get('P102_PREDICT24')!='crossover' or os.getenv('P102_ISOLATED_PEER_CHECK'):return False
    return True
def enabled():
    v=os.getenv('P102_CROSSOVER24_CHOICE')
    if not v:return False
    try:
        f=Path(v);s=f.lstat()
        return stat.S_ISREG(s.st_mode)and s.st_uid==os.getuid()and not s.st_mode&0o077 and s.st_size<=8 and f.read_text().strip()=='on'
    except (OSError,UnicodeError):return False
class Cross24:
    def __init__(self,book):
        assert c.sizeof(Prior)==56
        self.lib=c.CDLL(str(source('libquant24.so','201dfe80ef7f90e1c5d5bd8ea01662075c6406d93a31a2181a4cce16101c1ef5')))
        w=torch.load(source('hints24.pt','812c015ee2f0f77d249aeda45ec556eacb5f27125ee31ccb2ea9f5e5d1c767ac'),map_location='cpu',weights_only=True)
        assert set(w)=={'coeff','offset'}and w['coeff'].shape==(39,384,128)and w['offset'].shape==(39,384)
        assert all(x.dtype==torch.int32 and x.is_contiguous()for x in w.values())
        assert int(w['coeff'].min())>=0 and int(w['coeff'].max())<1<<30 and w['offset'].abs().max()<4096
        self.table=w['coeff'].to(book.device);self.bias=w['offset'].to(book.device)
        self.use=torch.zeros(1,device=book.device,dtype=torch.int32)
        self.on=0
        self.call=self.lib.recent24
        self.call.argtypes=book.quant.argtypes+[c.POINTER(Prior),c.c_int]
        self.call.restype=c.c_int
        assert book.mem.shape==(40,384)and book.live.shape==(40,8)
        self.params=[]
        self.seen=set()
        for i in range(40):
            j=min(i,38);d=j+1
            # Keep a valid same-layer ordered list after *every* activation
            # so a later step at another graph width can reuse stock data.
            self.params.append(Prior(self.table[j].data_ptr(),self.bias[j].data_ptr(),
                book.mem[d].data_ptr(),book.prior[d].data_ptr(),book.live[d].data_ptr(),self.use.data_ptr(),1,int(i==39)))
            old=book.refresh[i]
            assert old.decay==2 and old.amount==3
            for m in (4,5):
                arg,blocks=book.tables[i,m]
                assert arg.want==4 and arg.down==4 and blocks==128
                arg.want=5;arg.down=5
        log.info('p102 hints24 loaded %d active-position descriptors',len(self.params))
    def choose(self,book):
        self.on=int(bool(book.current)and enabled())
        self.use.fill_(self.on)
    def apply(self,book,layer,args):
        self.seen.add((layer,args[6]))
        return self.call(*args,c.byref(book.refresh[layer]),c.byref(self.params[layer]),2)
    def audit(self,book,width):
        if width not in (4,5):return
        if self.on!=int(self.use.item())or not all((l,width)in self.seen for l in range(40)):
            raise RuntimeError('p102 audit discrepancy cross24')
def attach(book):
    return Cross24(book)if setting()else None
