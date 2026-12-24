"""Asynchronous cache hints only. Captured exclusively in the alternative
graph. The input belongs to the existing, long-lived mHC ping-pong
buffer. No write touches the numerical router, weights, previous counts
or channel controls. Both readers join the producer stream before use."""
import torch,os,hashlib,ctypes as c
from pathlib import Path
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
log=init_logger('vllm.hint83')
FINGERPRINT='4181a47a0b241aa281a519174d02b290f29d3b1696a3c93d8cab8478f76dce8e'
DIM=5120
EXPERTS=384
WIDTHS=frozenset(range(4,9))
def fn83():
    p=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80/libforecast80.so')
    if (p.resolve()!=p or not p.is_file()or p.stat().st_mode&0o022 or p.stat().st_uid!=os.getuid()or
        p.stat().st_nlink!=1 or hashlib.sha256(p.read_bytes()).hexdigest()!=FINGERPRINT):
        raise RuntimeError('not the verified hint helper')
    op=c.CDLL(str(p)).forecast80
    op.argtypes=[c.c_void_p]*9+[c.c_int,c.c_int,c.c_float,c.c_void_p]
    op.restype=c.c_int
    return op

def variants95():
    lib=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80/libextra85.so')
    if (lib.resolve()!=lib or not lib.is_file()or lib.stat().st_mode&0o022 or
        lib.stat().st_uid!=os.getuid()or lib.stat().st_nlink!=1 or
        hashlib.sha256(lib.read_bytes()).hexdigest()!='3ecba7e1b51c09420131d1cc99f5f0b6ee5e035e89ce494e7402af7c1e20b82f'):
        raise ValueError('invalid read kernel')
    api=c.CDLL(str(lib))
    a=api.forecast85;b=api.preload85
    a.argtypes=[c.c_void_p]*9+[c.c_int,c.c_int,c.c_float,c.c_void_p]
    b.argtypes=[c.c_void_p]*4+[c.c_int]*5+[c.c_void_p]
    a.restype=c.c_int;b.restype=c.c_int
    return a,b
def layout(gate,bias,wa,wf):
    assert gate.shape==(384,5120)and bias.shape==(384,) and wa.shape==wf.shape==(5120,)
    # Preserve the original tensors; this copy is never substituted for the router.
    amp=gate.float()*(wf.float()/wa.float())[None,:]*4
    packed=amp.clamp(-448.,448.).to(torch.float8_e4m3fn).view(torch.uint8)
    raw=packed.view(24,2,8,160,2,4,4).permute(0,3,2,5,4,1,6).contiguous()
    return raw,bias.detach().float().contiguous().clone(),torch.isfinite(amp).all()&torch.isfinite(bias).all()
def active():
    from vllm.p102_window49 import _state49
    return _state49.get()
class Prefetch:
    def __init__(self,book,layers):
        dev=book.device
        if (book.live.shape!=(40,8)or book.mem.shape!=(40,EXPERTS)or book.prior.shape!=(40,EXPERTS)
            or book.enabled.shape!=(1,)or any(v.dtype!=torch.int32 or not v.is_contiguous()
                    or v.device!=dev for v in (book.mem,book.prior,book.live,book.enabled))):
            raise ValueError('unexpected address-predictor input')
        self.device=dev
        self.fn=fn83();self.bank={};self.flight=None
        self.queues=[torch.cuda.Stream(device=dev)for j in range(5)]
        assert len(set(q.cuda_stream for q in self.queues))==len(self.queues)
        # Preserve the original 8-word operation for isolated diagnostics.
        # The active helper owns 16 output words. The route itself is untouched.
        self.next95,self.read95=variants95()
        self.order=torch.full((40,16),-1,device=dev,dtype=torch.int32)
        self.tmp=torch.empty(12*8*384,device=dev,dtype=torch.float32)
        flags=[]
        for l,block in sorted(layers.items()):
            # Layer zero has no preceding delayed pre-mix. Layers with
            # Engram use a different input path and do not request hints.
            if l==0 or getattr(block,'engram',None)is not None:continue
            gate=block.ffn.gate
            g=gate.weight.detach();b=gate.e_score_correction_bias.detach()
            wa=block.attn_norm.weight.detach();wf=block.ffn_norm.weight.detach()
            assert g.dtype==torch.bfloat16 and b.dtype==torch.float32
            assert all(t.device==dev and t.is_contiguous()and not t.requires_grad for t in (g,b,wa,wf))
            a,b,valid=layout(g,b,wa,wf)
            assert a.data_ptr()%128==0 and a.numel()==384*5120
            self.bank[l]=(a,b)
            flags.append(valid)
        with gpu_sync_allowed():
            if set(self.bank)!=(set(range(40))-{0,1,14}) or not bool(torch.stack(flags).all().item()):
                raise ValueError('unsupported non-Engram group or normalization')
        from vllm.p102_predict401 import Views
        self.hints401=Views(self)
        self.controls=(book.mem.data_ptr(),book.prior.data_ptr(),book.live.data_ptr(),book.enabled.data_ptr())
        log.info('p102 forecast83 held layers=%d resident=%d',len(self.bank),sum(t.nbytes+b.nbytes for t,b in self.bank.values()))
    def begin(self,book,token,h,main,stage,ahead,record):
        l,m=token
        if (self.flight is not None or l not in self.bank or m not in WIDTHS or
                h is None or h.shape!=(m,DIM)or h.dtype!=torch.bfloat16 or h.device!=self.device or
                not h.is_contiguous()or h.data_ptr()%8 or (book.mem.data_ptr(),book.prior.data_ptr(),
                book.live.data_ptr(),book.enabled.data_ptr())!=self.controls):
            raise RuntimeError('invalid hint binding')
        blocked={z.cuda_stream for z in (main,stage,ahead) if z is not None}
        side=next(z for z in self.queues if z.cuda_stream not in blocked)
        assert side.device==self.device and torch.cuda.is_current_stream_capturing()
        inp=self.bank[l]
        keys=(h,inp[0],self.tmp,inp[1],book.mem[l],book.prior[l],book.enabled,book.live[l],self.order[l])
        side.wait_stream(main)
        with torch.cuda.stream(side):
            if self.next95(*(v.data_ptr()for v in keys),m,12,.003,side.cuda_stream):
                raise RuntimeError('forecast launch failed')
        record.append((l,m,1))
        self.flight=token,side,main.cuda_stream,ahead.cuda_stream
    def read(self,book,l,m,before,late,record):
        if self.flight is None:
            if l in self.bank and m in WIDTHS:raise RuntimeError('hint has no producer')
            return before
        token,stream,master,q=self.flight
        current=torch.cuda.current_stream(self.device)
        if (token!=(l,m)or before!=book.live[l].data_ptr() or
                current.cuda_stream!=(master if late else q)):
            raise RuntimeError('hint used out of phase')
        current.wait_stream(stream)
        record.append((l,m,3 if late else 2))
        if late:self.flight=None
        return self.order[l].data_ptr()
def start83(token,h,main,stage,ahead):
    record=active()
    if record is None:return
    from vllm_sm80.distributed import p102_history18 as hist
    book=hist.state
    book.forecast83.begin(book,token,h,main,stage,ahead,record)
def early83(book,layer,m,original):
    record=active()
    if record is None:return original
    return book.forecast83.read(book,layer,m,original,False,record)
def late83(book,layer,m,tbl):
    record=active()
    if record is None:return tbl
    addr=book.forecast83.read(book,layer,m,tbl.order,True,record)
    if addr==tbl.order:return tbl
    return type(tbl)(tbl.up,tbl.dn,addr,tbl.enabled,tbl.want,tbl.down)
