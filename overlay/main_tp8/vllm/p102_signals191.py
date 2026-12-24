"""Narrow opt-in descriptions of public synthetic short replay jobs only.
Runs after the normal single-request prompt proof; never runs at decode.
All consumer outputs are independent of these diagnostic checksums."""
from pathlib import Path
import torch,hashlib,ctypes as c,os,functools
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
NAMES=('attention_in','qkv','query','key','context','before_output','attention_partial','attention',
       'ffn_in','gate','weights','indices','quantized','experts','ffn_partial','ffn')
@functools.lru_cache(maxsize=1)
def library():
    path=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80/libspot191.so')
    if (path.resolve()!=path or not path.is_file()or path.stat().st_uid!=os.getuid()
        or path.stat().st_mode&0o022 or path.stat().st_nlink!=1 or
        hashlib.sha256(path.read_bytes()).hexdigest()!='c6b3f398addf7e57c954da91ff03616d798b92a1f3fdba4455daabc38bfc2486'):
        raise RuntimeError('unexpected numeric monitor module')
    f=c.CDLL(str(path)).stage191
    f.argtypes=[c.c_void_p,c.c_void_p,c.c_int,c.c_int,c.c_int,c.c_void_p];f.restype=c.c_int
    return f
class Signals:
    def __init__(self,holder):
        exp=holder.exp;opts=exp.opts
        if (not exp.master or exp.mode!='probe19' or opts.get('purpose')!='public19'
            or opts.get('trace191')!=1 or opts.get('from_pos')!=1 or opts.get('synthetic')!=1
            or not 127<=exp.prompt<=1024):raise ValueError('invalid diagnostic scope')
        self.n=exp.prompt
        self.store=torch.zeros((40,len(NAMES),self.n,4),device='cuda',dtype=torch.int32)
        self.seen=set();self.failed=False;self.op=library()
    def stamp(self,name,x):
        from vllm import p102_clock as clock
        i=getattr(clock,'layer16',None)
        if self.failed or i is None or not (0<=i<40):return
        if name=='fragment':name='ffn_partial' if clock.section else 'attention_partial'
        if (i,name)in self.seen:return
        if (not isinstance(x,torch.Tensor)or x.ndim<2 or not x.is_cuda or
            x.device!=self.store.device or x.shape[0]<self.n or
            torch.cuda.is_current_stream_capturing()):return
        # Admit row-contiguous views only. Nothing to materialize or normalize.
        if not x[0].is_contiguous():return
        stride=x.stride(0)*x.element_size();size=x[0].numel()*x.element_size()
        if size%4 or stride%4 or not 4<=size<=262144 or not size<=stride<=524288:return
        rc=self.op(x.data_ptr(),self.store[i,NAMES.index(name)].data_ptr(),self.n,
                   size,stride,torch.cuda.current_stream(x.device).cuda_stream)
        if rc:self.failed=True;return
        self.seen.add((i,name))
    def write(self,owner):
        if self.failed or not self.seen:return
        with gpu_sync_allowed():
            table=self.store.cpu()
            bundle={f'{layer}.{key}':table[layer,NAMES.index(key)].clone()for layer,key in sorted(self.seen)}
        dest=owner.root/'trace191.pt'
        with dest.open('xb')as f:
            os.fchmod(f.fileno(),0o600)
            torch.save(bundle,f)
        owner.cfg['count191']=len(bundle)
def observe(exp,name,x):
    if exp is None or exp.mode!='probe19' or not exp.master:return
    holder=getattr(exp,'layer_probe',None)
    if (holder is None or not holder.good or holder.take!=exp.prompt or holder.cursor!=exp.prompt
        or holder.original is None or holder.left!=1 or not getattr(holder,'signals191',None)):return
    holder.signals191.stamp(name,x)

