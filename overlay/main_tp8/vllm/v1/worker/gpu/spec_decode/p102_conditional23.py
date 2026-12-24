"""Optional DSpark-only causal residual for the single-session laboratory.
The unmodified confidence and main target see the original embeddings. Only
the distribution used for both proposal sampling and Q verification changes.
"""
import os,hashlib,json,re,ctypes as c,stat
from pathlib import Path
import torch
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.logger import init_logger
log=init_logger('vllm.p102_conditional23')
V=129280;H=5120;E=256
state=None
CNAME='_r18_internal_aux23'
def seal(p,h):
    z=p.lstat()
    if (p.resolve()!=p or not stat.S_ISREG(z.st_mode)or z.st_uid!=os.getuid()
        or z.st_mode&0o022 or hashlib.sha256(p.read_bytes()).hexdigest()!=h):
        raise PermissionError('invalid conditional parameter file')
class Policy:
 def __init__(self,device,root,binary,spec):
    from safetensors.torch import load_file
    assert set(spec)=={'tag','sha'}and re.fullmatch('[a-zA-Z0-9]+',spec['tag'])
    folder=Path(root)/(spec['tag']+'-affine');file=folder/'weights.safetensors'
    assert folder.resolve()==folder and folder.stat().st_uid==os.getuid()and not folder.stat().st_mode&0o077
    seal(file,spec['sha'])
    assert file.stat().st_size<=4096 and not file.stat().st_mode&0o077
    z=load_file(str(file),device='cpu')
    assert set(z)=={'head','history'}and z['head'].shape==(5,7)and z['history'].shape==(5,5)
    assert all(v.dtype==torch.float32 and v.is_contiguous()and v.isfinite().all()and v.abs().max()<.5 for v in z.values())
    assert torch.equal(z['history'].tril(),z['history'])
    seal(binary,'085681df83db57234bb56db6ac85e5d2ee8324161319490a7f36913639a12b4f')
    self.lib=c.CDLL(str(binary));u=c.c_void_p;i=c.c_int
    self.lib.head23.argtypes=[u]*7+[i,u]
    self.lib.embed23.argtypes=[u]*7+[i,i,i,u]
    self.lib.head23.restype=self.lib.embed23.restype=i
    self.device=device;self.a=z['head'].to(device);self.b=z['history'].to(device)
    self.flag=torch.zeros(1,device=device,dtype=torch.int32)
    self.bad=torch.zeros_like(self.flag)
    self.replay=False
    self.active=0
    self.checked=0
 def select(self,n):
    if self.active or n:
        with gpu_sync_allowed():
            if int(self.bad[0].item())!=0:raise RuntimeError('conditional index invalid')
    if n!=self.active:
        self.flag.fill_(n)
        self.active=n
        log.info('p102 draft conditional active=%d',n)
 def head(self,h,first):
    assert h.shape==(7,H)and first.shape==(1,E)and h.dtype==first.dtype==torch.bfloat16
    assert h.is_contiguous()and first.is_contiguous()
    assert h.device==first.device==self.flag.device
    y=torch.empty_like(h);a=torch.empty_like(first)
    args=(h,first,y,a,self.a,self.b,self.flag)
    r=self.lib.head23(*(v.data_ptr()for v in args),0,torch.cuda.current_stream(h.device).cuda_stream)
    if r:raise RuntimeError(('conditional head',r))
    if not self.replay and torch.cuda.is_current_stream_capturing():
        log.info('p102 draft conditional captured')
        self.replay=True
    return y,a
 def embedding(self,table,anchor,tokens,pos):
    assert table.is_contiguous()and table.dtype==torch.bfloat16 and table.shape==(V,E)
    assert 1<=pos<=4 and tokens.is_contiguous()and anchor.is_contiguous()
    assert anchor.dtype in (torch.int32,torch.int64)and tokens.dtype in (torch.int32,torch.int64)
    assert anchor.numel()==1 and tokens.numel()>=pos
    assert table.device==anchor.device==tokens.device==self.flag.device
    y=table.new_empty((2,E))
    args=(table,anchor,tokens,y,self.b,self.flag,self.bad)
    r=self.lib.embed23(*(v.data_ptr()for v in args),pos,tokens.element_size(),anchor.element_size(),torch.cuda.current_stream(table.device).cuda_stream)
    if r:raise RuntimeError(('conditional embedding',r))
    return y[:1],y[1:]
 @staticmethod
 def ref(h,a):
    # A mask row never reads a subsequent token in the Markov reference.
    out=h.clone()
    for j in range(len(a)):
        accum=torch.zeros_like(h[0],dtype=torch.float32)
        for k in range(a.shape[1]):accum=torch.addcmul(accum,h[k].float(),a[j,k])
        out[j].copy_(h[j].float()+accum)
    return out
 def reference_head(self,h):
    return self.ref(h,self.a)
 def reference_embedding(self,model,anchor,ids,i):
    if i>=5:return model.markov_embed(ids[i-1:i])
    tokens=torch.cat((anchor.to(torch.long),ids[:i].long()))
    r=model.markov_embed(tokens)
    return self.ref(r,self.b[:i+1,:i+1])[i:i+1]
 @torch.no_grad()
 def qualify(self,model):
    table=model.model.markov_head.markov_w1.weight
    assert table.shape==(V,E)
    # Verify manual forward and every token-prefix length without any
    # access to a private request. Check the ordinary path separately.
    g=torch.Generator(device=table.device).manual_seed(1214822)
    for n in (1,0):
        self.flag.fill_(n)
        for width in (torch.int32,torch.int64):
            for i in range(4):
                h=torch.randn((7,H),device=table.device,dtype=table.dtype,generator=g)
                ids=torch.randint(V,(7,),device=table.device,dtype=width,generator=g)
                anchor=torch.randint(V,(1,),device=table.device,dtype=torch.int64,generator=g)
                if i==0:ids[0]=V-1;anchor.fill_(0)
                first=model.markov_embed(anchor)
                a,b=self.head(h,first)
                ref=self.reference_head(h)if n else h
                assert torch.equal(a.view(torch.int16),ref.view(torch.int16))
                assert torch.equal(b,self.reference_embedding(model,anchor,ids,0)if n else first)
                for j in range(1,5):
                    unused=ids.clone();unused[j:]=-1
                    q,original=self.embedding(table,anchor,unused,j)
                    expected=self.reference_embedding(model,anchor,ids,j)if n else original
                    assert torch.equal(q.view(torch.int16),expected.view(torch.int16))
                    assert torch.equal(original.view(torch.int16),table[ids[j-1:j].long()].view(torch.int16))
                self.checked+=1
    assert not self.bad.item() and self.flag.item()==0
    log.info('p102 draft conditional math verified cases=%d',self.checked)
def attach(sp):
    global state
    if not os.environ.get('P102_AFFINE23_SPEC'):return None
    if state is None:
        with gpu_sync_allowed():
            state=Policy(sp.device,os.environ['P102_Q21_DIRECTORY'],Path(__file__).with_name('libaffine23.so'),json.loads(os.environ['P102_AFFINE23_SPEC']))
            state.qualify(sp.model)
    return state
def select(params):
    code=(getattr(params,'extra_args',None)or{}).get(CNAME,0)
    if type(code)is not int or code not in (0,1):raise ValueError('bad conditional trial')
    if state is not None:state.select(code)
    elif code:raise RuntimeError('conditional draft not loaded')

