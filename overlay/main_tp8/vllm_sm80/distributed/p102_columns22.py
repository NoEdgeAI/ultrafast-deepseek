"""Experimental graph-only MXFP4 down projection for the physical TP8 study.
Direct device transfer modes stay separate. A tested weight/schedule pair
and unchanged joint ticket are both required to start column dispatch.
"""
from pathlib import Path
import hashlib,os,ctypes as c
import torch
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.logger import init_logger
log=init_logger('vllm.p102_columns22')
ROOT=Path(__file__).resolve().parent
LIBS={'libscaledown24.so':'14637655af4b029a845a083a9ad8a34d5a0f9c4e51185b3e3a0de77e90a1662c',
  'libscaleend24.so':'164e493b11ba67f3d1f7b2a76d3e51bc462984eb8dc49f62fe93ac20f2709b61',
  'libdown22.so':'920dc84d208e6e6da84dea51329337b48d5c469bd3830cfcb998055effa952f9',
  'libenddown22.so':'2987a11f3b8075d0e221bce18c7a4c947e043e300403a882e048f2077c234573',
  'libendbus22.so':'2c1f02243221f1745fae21275b4154380944ebb3d2158d8159010d8cf6d50236'}
class Packet(c.Structure):
    _fields_=[(k,c.c_void_p)for k in ('side','local','arrivals','epochs','tx','extra','error')]+[('mode',c.c_int),('pad',c.c_int)]
def setting():return os.getenv('P102_COLUMN22','')
def opening(bus):
    if not setting():return
    if setting()not in ('down','full')or os.getenv('P102_ISOLATED_PEER_CHECK')or os.getenv('P102_REDUCE22')!='study':
        raise RuntimeError('unsupported projection study mode')
    if setting()=='full':
        bus.column_regions={}
        for m in range(4,9):
            bus.column_regions[m]=bus.seg_bytes
            bus.seg_bytes+=4*1024*1024
def buffers(bus):
    return list(getattr(bus,'column_regions',{}).values())
def loaded(name):
    path=ROOT/name
    if path.resolve()!=path or not path.is_file()or path.stat().st_uid!=os.getuid()or path.stat().st_mode&0o022:
        raise PermissionError('invalid expert module')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=LIBS[name]:raise ValueError('unapproved expert kernel')
    return c.CDLL(str(path))
class Book:
 def __init__(self,bus):
    from .p102_look16 import WarmList
    self.bus=bus;self.widths={};self.checked=set();self.called=set();self.ticket=None;self.last=None
    self.mode=setting()
    self.nibble=os.getenv('P102_SCALE24')=='both'
    self.down=loaded('libscaledown24.so'if self.nibble else'libdown22.so').down22
    self.send=loaded('libscaleend24.so'if self.nibble else'libenddown22.so').enddown22
    self.receiver=loaded('libendbus22.so')
    self.finish=self.receiver.endbus22
    p=c.c_void_p;i=c.c_int
    self.down.argtypes=[p]*10+[i]*5+[p]
    self.send.argtypes=self.down.argtypes+[c.POINTER(Packet)]
    self.finish.argtypes=[p]*4+[i,i,c.POINTER(WarmList),p,i,i,p]
    self.finish57=bus.module57.column57
    self.finish57.argtypes=list(self.finish.argtypes)
    self.finish57.restype=c.c_int
    self.proven57=set()
    self.proven148=set()
    lib=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/latency22/libbeam148.so')
    if lib.resolve()!=lib or not lib.is_file() or lib.stat().st_uid!=os.getuid() or lib.stat().st_mode&0o022 or lib.stat().st_nlink!=1:
        raise PermissionError("invalid projection delivery")
    if hashlib.sha256(lib.read_bytes()).hexdigest()!='6343af65aa3568e28a153f0c4f444c570af9bce4e11c307709497eaec6889315':
        raise ValueError("unverified column library")
    self.beam148=c.CDLL(str(lib))
    if self.beam148.size148()!=bus.size22 or c.sizeof(WarmList)!=136:
        raise RuntimeError('invalid column ABI')
    self.send148=self.beam148.push148
    self.send148.argtypes=[p]*7+[i]*7+[p,c.POINTER(Packet),p,c.POINTER(WarmList),p]
    self.send148.restype=i
    self.copy148=self.beam148.take148
    self.copy148.argtypes=list(self.finish.argtypes)
    self.copy148.restype=i
    trial=lib.with_name('libdirect193.so')
    if trial.resolve()!=trial or not trial.is_file()or trial.stat().st_uid!=os.getuid()or trial.stat().st_mode&0o022 or trial.stat().st_nlink!=1:
        raise ValueError('invalid result placement library')
    if hashlib.sha256(trial.read_bytes()).hexdigest()!='214727faedea2940155e052ebe7040a071f9cb0ee66ce90e6009c20c8ba2cd72':raise ValueError('unverified final column reduction')
    self.combined193=c.CDLL(str(trial))
    if self.combined193.size193()!=bus.size22:raise ValueError('direct region size')
    self.call193=self.combined193.send193
    self.call193.argtypes=list(self.send148.argtypes)+[p,i]
    self.call193.restype=i
    trial=lib.with_name('libdirect201.so')
    if trial.resolve()!=trial or not trial.is_file()or trial.stat().st_uid!=os.getuid()or trial.stat().st_mode&0o022 or trial.stat().st_nlink!=1:
        raise ValueError('invalid result placement library')
    if hashlib.sha256(trial.read_bytes()).hexdigest()!='33610465be2b7c9f8c7d93e9814a47ccc9980c6cce7a34cf62c71ec3b81476c7':raise ValueError('unverified final column reduction')
    self.combined201=c.CDLL(str(trial))
    if self.combined201.size201()!=bus.size22:raise ValueError('direct region size')
    self.call201=self.combined201.send201
    self.call201.argtypes=list(self.send148.argtypes)+[p,i]
    self.call201.restype=i
    self.done193=set()

    assert self.receiver.roomend22()==bus.size22 and c.sizeof(Packet)==64
    for m in range(4,9):
        self.widths[m]=(torch.zeros(40,device=bus.device,dtype=torch.int32),
             torch.zeros(40,device=bus.device,dtype=torch.int64),torch.zeros(16,device=bus.device,dtype=torch.int64),
             torch.zeros(1,device=bus.device,dtype=torch.int32),torch.empty((m,5120),device=bus.device,dtype=torch.bfloat16))
    log.info('p102 columns22 initialized rank=%d mode=%s',bus.rank,self.mode)
 def sample(self,args,m,x,route):
    # Hardware checks use only self-owned scratch and a private packet area.
    if torch.cuda.is_current_stream_capturing():raise RuntimeError('unexpected warmup graph')
    if (args[1].data_ptr(),m)in self.checked:return
    assert 4<=m<=8 and route.is_contiguous()and route.dtype==torch.bfloat16
    assert x.is_contiguous()and x.shape==(m,5120)and x.dtype==route.dtype
    comp=torch.empty_like(route)
    call=self.arguments(args,m,comp)
    if self.down(*call):raise RuntimeError('down probe')
    from vllm import p102_exec119 as exact119
    if self.nibble:
        if not torch.equal(route.view(torch.int16),comp.view(torch.int16)):raise RuntimeError('down control')
        comp.fill_(float('nan'))
        exact119.column(call,m,None,True)
    if not torch.equal(route.view(torch.int16),comp.view(torch.int16)):raise RuntimeError('down probe mismatch')
    if m<8 and self.mode=='full':
        ready,seq,_,fault,out=self.widths[m]
        tx=torch.zeros((40,m,32),device=x.device,dtype=torch.int64)
        extra=torch.zeros_like(tx)
        box=Packet(x.data_ptr(),out.data_ptr(),ready.data_ptr(),seq.data_ptr(),tx.data_ptr(),extra.data_ptr(),fault.data_ptr(),2,0)
        comp.fill_(float('nan'))
        if self.send(*call,c.byref(box)):raise RuntimeError('column probe')
        if self.nibble:
            if not torch.equal(route.view(torch.int16),comp.view(torch.int16)):raise RuntimeError('column control')
            if ready.count_nonzero().item()or fault.item()or not seq.eq(1).all().item():raise RuntimeError('invalid control packet')
            originals=[v.clone()for v in (out,tx,extra)]
            ready.zero_();seq.zero_();tx.zero_();extra.zero_();out.fill_(float('nan'));comp.fill_(float('nan'))
            exact119.column(call,m,c.byref(box),True)
            if not all(torch.equal(a.view(torch.uint8),b.view(torch.uint8))for a,b in zip(originals,(out,tx,extra))):
                raise RuntimeError('different column packets')
        raw=route.view(m,6,5120)
        oracle=torch.zeros_like(x,dtype=torch.float32)
        for j in range(6):oracle+=raw[:,j].float()
        reference=(x+oracle.bfloat16()).view(torch.int16)
        if not torch.equal(route.view(torch.int16),comp.view(torch.int16))or not torch.equal(out.view(torch.int16),reference):
            raise RuntimeError('column combination mismatch')
        assert not ready.count_nonzero().item() and not fault.item()and seq.eq(1).all().item()
        assert ((tx>>56)&127).eq(1).all().item()
        escape=tx<0
        assert ((extra>>8)==1)[escape].all().item()
        raw=torch.where(escape,(tx&((1<<56)-1))|(extra<<56),0)
        for j in range(4):
            h=(tx>>(j*14))&16383
            e=(h>>7)&63
            v=(h&127)|((h&8192)<<2)|(torch.where(e==63,0,e+96)<<7)
            raw=torch.where(escape,raw,raw|(v<<(16*j)))
        assert torch.equal(raw.view(torch.int16).transpose(0,1).reshape(m,5120),reference)
        seq.zero_()
    if self.nibble:exact119.permit_column(call,m)
    self.checked.add((args[1].data_ptr(),m))
    if len(self.checked)in (1,10,100,200)and self.bus.rank==0:
        log.info('p102 columns22 verified matrices=%d',len(self.checked))
 def arguments(self,args,m,dest):
    h,w,s,temp,lock,order,ids,count,router=args
    if h.shape!=(m*6,320)or w.shape!=(384,20,10240)or s.shape!=(384,10,2560 if self.nibble else 5120)or dest.shape!=(m*6,5120):
        raise RuntimeError('invalid down inputs')
    if h.dtype!=torch.bfloat16 or dest.dtype!=h.dtype or w.dtype!=torch.int32 or s.dtype!=(torch.uint8 if self.nibble else torch.float8_e8m0fnu):
        raise RuntimeError('invalid grouped dtype')
    if not all(y.is_contiguous()and y.is_cuda and y.device==w.device for y in (h,w,s,dest,temp,lock,order,ids,count,router)):
        raise RuntimeError('invalid grouped input')
    return tuple(y.data_ptr()for y in (h,w,s,dest,temp,lock,order,ids,count,router))+(m*6,5120,320,1,1,torch.cuda.current_stream(w.device).cuda_stream)
def init(bus):
    global state
    if setting():state=Book(bus)
state=None
def note_shared(ticket,owner,overlap):
    if state is None or state.mode!='full'or ticket is None or not ticket.graph:return
    if ticket.key[1]==8:
        from vllm import p102_exec119 as branch
        if not state.nibble or not branch.active():return
    if owner is None or type(overlap)is not bool:raise RuntimeError('missing shared expert')
    side=owner._output[owner._output_idx]
    if side is None:return
    ticket.source22=(owner,overlap,side)

GEOM148={4:(1,5,650,2,192),5:(2,5,0,3,192),6:(2,5,0,3,128),7:(2,5,0,3,128),8:(2,4,0,3,128)}
DIRECT193={4: (1, 650), 5: (1, 650), 6: (1, 0), 8: (1, 0)}
def launch148(branch,st,key,call,packet):
    layer,side,m=key
    bus=state.bus
    tab,mode,ctas=st.table[key]
    if (side!=1 or not 0<=layer<39 or m not in GEOM148 or mode!=7 or
        st.device!=bus.device or not state.nibble or state.mode!='full' or
        not 0<=bus.rank<8 or not branch.active() or len(call)!=16 or
        call[10:15]!=(m*6,5120,320,1,1) or call[-1]!=branch.thread()):
        raise RuntimeError('incorrect projected column context')
    if (st.second.device!=bus.device or st.second.dtype!=torch.int32
        or st.second.numel()!=1 or not st.second.is_contiguous()):
        raise RuntimeError('invalid prefetch gate')
    expected=(96 if m<=5 else 64)
    actual=st.cadence.get((m,6),(ctas,))[0]
    if actual!=expected or not all(t.data_ptr()==ptr and t.numel()*t.element_size()==n
                for t,ptr,n in st.guard[key]):
        raise RuntimeError('stale next-layer weights')
    branch.note("down",m,(call[1],call[2],m),call[-1])
    addr=bus.dev_base+bus.column_regions[m]
    fn=state.send148;geom=GEOM148[m];aux=()
    if m in DIRECT193:
        flags,lag=DIRECT193[m]
        geom=geom[:2]+(lag,)+geom[3:]
        clock=state.widths[m][2]
        if (clock.dtype!=torch.int64 or clock.numel()<8 or clock.device!=bus.device or
            not clock.is_contiguous()or packet.local==state.widths[m][-1].data_ptr()):
            raise RuntimeError('result lifetime guard')
        fn=state.call201 if m==8 else state.call193;aux=(clock.data_ptr(),flags)
        state.done193.add(key)
        if len(state.done193)%39==0:log.info('p102 final193 captured=%d m=%d',len(state.done193),m)
    status=fn(*call[:4],*call[6:9],m,*geom,bus.rank,
                call[-1],c.byref(packet),addr,c.byref(tab),st.second.data_ptr(),*aux)
    if status:raise RuntimeError(("early projection",status))
    return (c.addressof(tab),mode,actual,st.second.data_ptr(),addr,call[-1])
def accept148(lock,bus,key,arguments):
    ptr=c.cast(arguments[10],c.c_void_p).value
    if lock!=(ptr,arguments[11],arguments[12],arguments[13],
            bus.dev_base+bus.column_regions[key[2]],arguments[7]):
        raise RuntimeError('unmatched projected delivery')
    if key not in state.proven148:
        state.proven148.add(key)
        if len(state.proven148)%39==0:
            log.info('p102 delivery148 captured=%d m=%d',len(state.proven148),key[2])
    return state.copy148

def run(ticket,x,route,params):
    if state is None:return False
    m=len(x)
    if not 4<=m<=8:return False
    if not torch.cuda.is_current_stream_capturing():return False
    if ticket is None or not ticket.graph or ticket.tiles is not route:return False
    if ticket.bus is not state.bus or ticket.stream!=torch.cuda.current_stream(x.device):
        raise RuntimeError('misidentified stream')
    key=(params[1].data_ptr(),m)
    if key not in state.checked:raise RuntimeError('unchecked expert projection')
    call=state.arguments(params,m,route)
    from vllm import p102_exec119 as branch
    use119=state.nibble and branch.active()
    if state.mode=='full'and (m<8 or (m==8 and use119)) and hasattr(ticket,'source22'):
        from . import p102_look16
        from vllm import p102_clock as tick
        from vllm.forward_context import get_forward_context
        layer=tick.layer16
        key22=(layer,1,m)
        if (p102_look16.state is not None and key22 in p102_look16.state.table
            and get_forward_context().additional_kwargs.get('p102_decoder_capture')):
            if state.ticket is not None:raise RuntimeError('overlapping expert experiment')
            owner,wait,shared=ticket.source22
            assert shared.is_cuda and shared.device==route.device and shared.shape==(m,5120)
            assert shared.dtype==torch.bfloat16 and shared.is_contiguous()
            if wait:owner.wait()
            ready,seq,epoch,fault,local=state.widths[m]
            if use119 and m in DIRECT193:
                if hasattr(ticket,'direct193'):raise RuntimeError('duplicate final output')
                local=torch.empty_like(shared)
                ticket.direct193=local
            bus=state.bus
            base=bus.dev_base+bus.column_regions[m]+bus.tx_in+131072*bus.rank
            cfg=Packet(shared.data_ptr(),local.data_ptr(),ready.data_ptr(),seq.data_ptr(),base,base+bus.size22,fault.data_ptr(),2,0)
            lock148=None
            if use119:
                lock148=launch148(branch,p102_look16.state,key22,call,cfg)
                r=0
            else:r=state.send(*call,c.byref(cfg))
            if r:raise RuntimeError('grouped column launch status '+str(r))
            state.ticket=(ticket,key22,shared,route,local,epoch,lock148)
            return True
    if use119:branch.column(call,m,None)
    elif state.down(*call):raise RuntimeError('expert projection launch')
    return True
def certify(x,route,args):
    if state is None or torch.cuda.is_current_stream_capturing()or not 4<=len(x)<=8:return
    # At initial packing both the untouched and coded controls are run.
    # Certify only the representation this column receiver will use.
    if state.nibble and args[2].dtype!=torch.uint8:return
    with gpu_sync_allowed():state.sample(args,len(x),x,route)
def deliver(bus,arguments,key):
    if state is None or state.ticket is None:return None
    ticket,expected,shared,route,x,seq,lock148=state.ticket
    assert key==expected and state.bus is bus and ticket.stream==torch.cuda.current_stream(bus.device) and arguments[9]==6
    assert int(arguments[0])==route.data_ptr()and int(arguments[1])==shared.data_ptr()and arguments[6]==key[2]*10240
    assert arguments[2] and arguments[10] and arguments[13]
    send=state.finish
    if lock148 is not None:
        send=accept148(lock148,bus,key,arguments)
    elif key[2] in (4,6):
        if seq.numel()<8 or state.bus is not bus or not state.nibble:raise RuntimeError('column geometry mismatch')
        if key[2]not in state.proven57:
            state.proven57.add(key[2]);log.info('p102 column57 capture m=%d',key[2])
        send=state.finish57
    direct=getattr(ticket,'direct193',None)
    if direct is not None:
        if (direct is not x or x.data_ptr()!=arguments[2]or lock148 is None or key[2]not in DIRECT193
            or key not in state.done193 or not x.is_contiguous()or x.device!=bus.device):
            raise RuntimeError('mismatched final output')
        del ticket.direct193
        code=0
    else:
        if x.data_ptr()==arguments[2]:raise RuntimeError('aliased staged result')
        code=send(x.data_ptr(),arguments[2],bus.dev_base+bus.column_regions[key[2]],seq.data_ptr(),bus.rank,key[2],
                 arguments[10],arguments[13],arguments[11],arguments[12],arguments[7])
    if code:raise RuntimeError('column completion status '+str(code))
    state.ticket=None
    if key not in state.called:
        state.called.add(key)
        if len(state.called)in (1,39,78,117,156,195)and bus.rank==0:log.info('p102 columns22 captured=%d',len(state.called))
    return 0
def completed(ticket):
    if state is not None and state.ticket is not None:raise RuntimeError('unconsumed column ticket')
def report():
    if state is None or state.mode!='full':return
    if state.ticket is not None:raise RuntimeError('incomplete column handshake')
    with gpu_sync_allowed():
        counters=[]
        for m,(ready,seq,epoch,fault,local)in sorted(state.widths.items()):
            if (ready.count_nonzero().item()or fault.item()or not seq.eq(epoch[0]).all().item()
                or not epoch[:6 if m==6 else 8].eq(epoch[0]).all().item()):
                raise RuntimeError('invalid completion counters')
            counters.append(int(epoch[0].item()))
    if state.bus.rank==0 and counters!=state.last:
        log.info('p102 verified early FFN packets by width=%s',counters)
        state.last=counters

