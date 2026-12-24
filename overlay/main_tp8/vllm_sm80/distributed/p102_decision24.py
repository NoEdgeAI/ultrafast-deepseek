"""Optional authenticated guide for variable verification width.
Uses only exchanged rank-zero confidence from the original pre-draw event.
Keeps the ordinary path disabled by default for unmarked requests.
"""
from pathlib import Path
import ctypes as c,os,json,re,hashlib,stat,struct,math,logging
import torch,numpy as np
D=Path(__file__).resolve().parent
log=logging.getLogger('vllm.p102_curve24')
pin={'libcurve24.so':'3a0f6397ac2b8c6a69d3d80718c9e33376d708b9764e6a60843859e51926d896',
 'libpolicy24.so':'44ca3af5dfb215fab05e69abee1dd9796f1fbeb8e760849318e0e178da4390a5'}
def trusted(p,want,private=False):
    s=p.lstat()
    if p.resolve()!=p or not stat.S_ISREG(s.st_mode)or s.st_uid!=os.getuid()or s.st_nlink!=1 or s.st_mode&(0o077 if private else 0o022):
        raise RuntimeError('untrusted cost asset')
    if hashlib.sha256(p.read_bytes()).hexdigest()!=want:raise ValueError('cost asset updated')
    return p
def module(name):
    return c.CDLL(str(trusted(D/name,pin[name])))
def table(root,spec):
    config=json.loads(spec)
    key=config['tag'];digest=config['sha']
    if not re.fullmatch('[A-Za-z0-9]{3,36}',key)or not re.fullmatch('[a-f0-9]{64}',digest):raise ValueError('invalid cost registration')
    target=trusted(Path(root)/(key+'-cost')/'curve.bin',digest,True)
    if target.stat().st_size!=5984:raise ValueError('unexpected guide size')
    data=struct.unpack('<748d',target.read_bytes())
    if not(all(math.isfinite(v)and abs(v)<256 for v in data)and all(.15<=v<=.7 for v in data[-6:])):raise ValueError('bad cost table')
    return np.array(data,dtype=np.float64)
class Rule:
    def __init__(self,device,root,spec):
        self.a=table(root,spec)
        self.device=torch.device(device)
        self.w=torch.tensor(self.a,dtype=torch.float64,device=device)
        self.action=torch.zeros(1,dtype=torch.int32,device=device)
        self.ignore=torch.zeros_like(self.action)
        self.device_op=module('libcurve24.so').dispatch24
        self.device_op.argtypes=[c.c_void_p]*5+[c.c_int,c.c_void_p]
        self.device_op.restype=c.c_int
        self.host_op=module('libpolicy24.so').narrow24
        self.host_op.argtypes=[c.c_void_p]*3+[c.c_double,c.c_int,c.c_int];self.host_op.restype=c.c_int
        self.prices=[np.array([8.483684-2*t,8.483684-t,8.483684,8.929495,9.448351,10.239172,10.900448],dtype=np.float64)for t in (.30,.45,.60,.75,.90,1.05)]
        self.current=0;self.ordinary=0;self.tie=0
        self.counts=[0]*8
    def choose(self,action):
        if self.current:
            log.info('p102 pre24 former=%d calls=%d fallback=%d widths=%s',self.current,self.ordinary,self.tie,self.counts[1:])
        code=action if action>10 else 0
        if code and not 11<=code<=16:raise ValueError('unsupported preproposal selection')
        self.current=code;self.ordinary=0;self.tie=0;self.counts=[0]*8
        self.action.fill_(code)
    def stage(self,ready,bound):
        if ready.device!=self.device or not ready.is_contiguous()or ready.shape!=(8,)or ready.dtype!=torch.float32:
            raise ValueError('incompatible preproposal vector')
        limit=bound.limit if bound is not None else self.ignore
        armed=bound.armed if bound is not None else self.ignore
        if any(v.numel()!=1 or v.device!=self.device or v.dtype!=torch.int32 for v in (limit,armed)):
            raise ValueError('incompatible proposal limit')
        status=self.device_op(ready.data_ptr(),self.w.data_ptr(),self.action.data_ptr(),limit.data_ptr(),
            armed.data_ptr(),1,torch.cuda.current_stream(ready.device).cuda_stream)
        if status:raise RuntimeError(('preproposal decision error',status))
    def resolve(self,guide,style,cap,normal,mode,audit):
        if not mode or self.current!=mode or style!='marginal'or not guide.available or not 3<=cap<=7:
            raise RuntimeError('invalid variable verification plan')
        packet=guide.checked15
        if packet is None:raise RuntimeError('unconfirmed host vector')
        self.ordinary+=1
        if 0<=packet<=7:
            self.tie+=1;return normal
        word=packet-2048-mode*100
        limit,selection=divmod(word,10)
        if not 3<=limit<=7 or not 1<=selection<=limit or limit not in (7,max(3,selection)):
            raise RuntimeError('mismatched host probability price')
        if audit:
            answer=self.host_op(guide.arg12[0],self.a.ctypes.data,self.prices[mode-11].ctypes.data,float(self.a[742+mode-11]),7,1)
            if answer!=selection:raise RuntimeError('p102 audit discrepancy width projection')
        guide.checked15=limit
        chosen=min(selection,cap)
        self.counts[chosen]+=1
        return chosen
active=None
def attach(device):
    global active
    spec=os.environ.get('P102_CURVE24_SPEC')
    if os.environ.get('P102_NARROW23')!='trial'or not spec or os.environ.get('P102_ISOLATED_PEER_CHECK'):return None
    if active is None:
        active=Rule(device,os.environ['P102_Q21_DIRECTORY'],spec)
        log.info('p102 pre24 feature coefficients ready')
    if active.device!=torch.device(device):raise RuntimeError('unexpected guide device')
    return active
def select(mode):
    if active is None:
        if mode>10:raise RuntimeError('calibration not loaded')
    else:active.choose(mode)
