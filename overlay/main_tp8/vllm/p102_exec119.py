"""Qualified short verification kernels. The original graph, prefill,
long prompts, multimodal path and all probability kernels stay intact.
Checks run only at model load against this worker's own tensors."""
from pathlib import Path
import os
import ctypes as c
import hashlib
from collections import Counter
import torch
from vllm.logger import init_logger
from vllm.p102_window49 import _state49

log=init_logger("vllm.projection119")
ROOT=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80')
LIBS={
    "direct105":("e350181db9b221fa769bfef5cc01667c01f85823da8ff57f3db2e03da28ada66","up105",7,4,0),
    "down115":("a23a83deec5b4fb15a290a250e3e452ff6ed4ec49b0f8e246cebef84e898b666","down115",7,5,1),
    "first103":("37ca84485f75563e465eeca9afa48a015024721a02b8b6ccfd38499a46550690","first103",3,3,0),
}
PLANS={4:(2,2,1,8),5:(2,2,1,2),6:(2,2,1,8),7:(2,2,1,4),8:(2,2,1,4)}
calls={}
approved={"up":set(),"down":set(),"router":set()}
book=Counter()
ticket=None
def load(name):
    if name not in calls:
        path=ROOT/("lib"+name+".so")
        digest,symbol,a,b,d=LIBS[name]
        info=path.lstat()
        if (path.resolve()!=path or not path.is_file()or info.st_uid!=os.getuid()
                or info.st_mode&0o022 or info.st_nlink!=1
                or hashlib.sha256(path.read_bytes()).hexdigest()!=digest):
            raise RuntimeError("unchecked projection library "+name)
        item=getattr(c.CDLL(str(path)),symbol)
        item.argtypes=[c.c_void_p]*a+[c.c_int]*b+[c.c_void_p]*(1+d)
        item.restype=c.c_int
        calls[name]=item
    return calls[name]
def active():
    return _state49.get() is not None
def opened():
    from vllm_sm80.distributed import p102_issue176
    p102_issue176.begin()
    if ticket is not None or book:
        raise RuntimeError("unfinished projection capture")
def note(kind,m,key,stream):
    if not active()or not torch.cuda.is_current_stream_capturing()or thread()!=stream:
        raise RuntimeError("incorrect stream at capture")
    if key not in approved[kind]:
        raise RuntimeError(("unverified projection",kind,m))
    book[kind,m]+=1
def closed(m,require=40):
    from vllm_sm80.distributed import p102_issue176
    p102_issue176.end(m)
    if ticket is not None:raise RuntimeError("incomplete router")
    counts={kind:book[kind,m]for kind in approved}
    if set(book)-{(k,m)for k in approved}or any(v!=require for v in counts.values()):
        raise RuntimeError(("incomplete projections",m,counts))
    log.info("p102 exact119 captured m=%d up=%d down=%d router=%d",m,counts["up"],counts["down"],counts["router"])
    book.clear()
def thread():
    return torch.cuda.current_stream().cuda_stream
def product(x,w,s,temp,params,m,stream):
    if (w.shape!=(384,320,1280)or s.shape!=(384,160,320)or
        w.dtype!=torch.int or s.dtype!=torch.uint8 or not w.is_contiguous()
        or not s.is_contiguous()or x.shape!=(m,5120)or x.dtype!=torch.bfloat16 or
        len(params)!=6 or params[0]!=temp.data_ptr()or m not in PLANS):
        raise RuntimeError("unsupported up projection")
    rc=load("direct105")(x.data_ptr(),w.data_ptr(),s.data_ptr(),temp.data_ptr(),
                          *params[2:5],m,1,2,2,stream)
    if rc:raise RuntimeError(("up kernel",rc))
def issue_up(x,w,s,temp,params,m,stream):
    if not active():return False
    note("up",m,(w.data_ptr(),s.data_ptr(),m),stream)
    product(x,w,s,temp,params,m,stream)
    return True
def check_up(x,w,s,intermediate,hidden,temp,weights,params,m,stream,fold):
    if torch.cuda.is_current_stream_capturing():return
    key=w.data_ptr(),s.data_ptr(),m
    if key in approved["up"]:return
    shadow=torch.empty_like(hidden)
    part=torch.empty_like(temp)
    part.fill_(float("nan"))
    product(x,w,s,part,[part.data_ptr(),*params[1:]],m,stream)
    fold(intermediate,shadow,part,weights,m,16)()
    if not torch.equal(shadow.view(torch.int16),hidden.view(torch.int16)):
        raise RuntimeError(("up projection mismatch",m))
    approved["up"].add(key)
def column(call,m,msg,verify=False):
    if len(call)!=16 or call[10:15]!=(m*6,5120,320,1,1)or m not in PLANS:
        raise RuntimeError("invalid down entry")
    key=call[1],call[2],m
    stream=call[-1]
    if not verify:note("down",m,key,stream)
    elif active()or torch.cuda.is_current_stream_capturing():raise RuntimeError("unexpected certification")
    rc=load("down115")(*call[:4],*call[6:9],m,*PLANS[m],stream,msg)
    if rc:raise RuntimeError(("down kernel",rc))
def permit_column(call,m):
    approved["down"].add((call[1],call[2],m))
def partial(state,w,x):
    if state._gem25 is None:raise RuntimeError("missing prepared gate")
    m=len(x)
    packed=state._row25[w.data_ptr()]
    if (not 4<=m<=8 or x.shape!=(m,5120)or packed.shape!=(384,5120)or x.dtype!=torch.bfloat16
        or packed.dtype!=x.dtype or x.device!=packed.device or not (packed.is_contiguous()and x.is_contiguous())):
        raise RuntimeError("invalid router types")
    tmp=x.new_empty((61440,),dtype=torch.float32)
    rc=load("first103")(x.data_ptr(),packed.data_ptr(),tmp.data_ptr(),m,4,0,thread())
    if rc:raise RuntimeError(("partial route",rc))
    return tmp
def check_gate(state,layer,x,expected):
    m=len(x)
    if m not in PLANS:return
    from vllm import p102_route119 as merged
    from vllm.models.deepseek_v4_1.nvidia.router import deepseek_v41_topk
    tmp=partial(state,layer.weight,x)
    bias=layer.e_score_correction_bias
    vl=getattr(layer,"e_score_correction_bias_vl",None)
    tok=torch.arange(m,device=x.device,dtype=torch.int32)
    if vl is not None:tok[::3]=merged.IMAGE_SENTINEL_BASE_ID
    if bias is None:raise RuntimeError("missing text bias")
    ref,ids=deepseek_v41_topk(expected,bias,torch.int32,1.5,topk=6,correction_bias_vl=vl,input_tokens=tok)
    scores=torch.empty_like(expected)
    weights=torch.empty_like(ref);out=torch.empty_like(ids)
    merged.invoke(tmp,4,scores,bias,vl,tok,weights,out,1.5,(1,1,1))
    if not(torch.equal(scores.view(torch.int32),expected.view(torch.int32))
           and torch.equal(weights.view(torch.int32),ref.view(torch.int32))and torch.equal(out,ids)):
        raise RuntimeError(("merged gate discrepancy",m))
    from vllm import p102_six174
    p102_six174.certify(tmp,scores,bias,vl,tok,ref,ids,merged.IMAGE_SENTINEL_BASE_ID)
    approved["router"].add((layer.weight.data_ptr(),m))
def begin(state,layer,x,i):
    global ticket
    if ticket is not None:raise RuntimeError("overlapping route preparations")
    note("router",len(x),(layer.weight.data_ptr(),len(x)),thread())
    tmp=partial(state,layer.weight,x)
    y=x.new_empty((len(x),384),dtype=torch.float32)
    ticket=(state,i,x,tmp,y,thread())
    return y
def end(scores,bias,vl,tok,weights,ids,scale):
    global ticket
    if ticket is None:return False
    if (not active()or not torch.cuda.is_current_stream_capturing()
        or scores.data_ptr()!=ticket[4].data_ptr()or ticket[5]!=thread()
        or scores.shape!=ticket[4].shape or scores.dtype!=torch.float32
        or ids.shape!=(len(scores),6)or weights.shape!=ids.shape
        or weights.dtype!=torch.float32 or not scores.is_contiguous()):
        raise RuntimeError("unmatched router tensor")
    from vllm import p102_route119 as merged
    state,i,x,tmp,_,_=ticket
    from vllm import p102_six174
    if not p102_six174.run(tmp,scores,bias,vl,tok,weights,ids,scale,merged.IMAGE_SENTINEL_BASE_ID,False):
        merged.invoke(tmp,4,scores,bias,vl,tok,weights,ids,scale,(1,1,1))
    if i in state.monitor:state.save(i,x,scores)
    ticket=None
    return True

