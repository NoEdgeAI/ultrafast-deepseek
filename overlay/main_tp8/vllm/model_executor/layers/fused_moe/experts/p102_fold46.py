import os as os46
from pathlib import Path as Path46
import hashlib as hash46,ctypes as ct46
import torch
from vllm.logger import init_logger
log46=init_logger('vllm.precise46')
_fn46=None
def _load46():
    global _fn46
    if _fn46 is not None:return _fn46
    path=Path46(os.path.join(os.environ.get('ULTRAFAST_RUNTIME_DIR', os.path.expanduser('~/ultrafast-deepseek/runtime')), 'r11/img19/experts22/libemit46.so'))
    if (path.resolve()!=path or not path.is_file()or path.stat().st_nlink!=1
            or path.stat().st_uid!=os46.getuid()or path.stat().st_mode&0o022
            or hash46.sha256(path.read_bytes()).hexdigest()!='15fe6ebec357bc4e1a40b92baa2477670cdc452cb134e4a27fa8948bdeba016e'):
        raise RuntimeError('invalid expert projection module')
    lib=ct46.CDLL(str(path))
    f=lib.send46
    f.argtypes=[ct46.c_void_p]*10+[ct46.c_int]*5+[ct46.c_void_p]
    f.restype=ct46.c_int
    _fn46=f
    log46.info('p102 fold46 verified exact emission preset=16')
    return _fn46
from vllm.triton_utils import triton,tl
@triton.jit
def fold46(out_ptr,up_ptr,p_ptr,partials,rows,
           M:tl.constexpr,FOLD:tl.constexpr,MODE:tl.constexpr,SAVE:tl.constexpr):
    grp=tl.program_id(0)%10
    block=tl.program_id(0)//10
    row=block*M+tl.arange(0,M)
    offset=tl.arange(0,32)
    mask=row<rows
    col=grp*32
    j=row[:,None]*640+col+offset[None,:]
    if FOLD:
        g=row*5+grp//4
        u=row*5+(grp+10)//4
        n1=tl.load(partials+400000+g,mask=mask,other=0.).to(tl.int32)
        n2=tl.load(partials+400000+u,mask=mask,other=0.).to(tl.int32)
        i1=g[:,None]*(13*128)+(col%128)+offset[None,:]
        i2=u[:,None]*(13*128)+((col+320)%128)+offset[None,:]
        val=tl.load(partials+i1,mask=mask[:,None],other=0.)
        nxt=tl.load(partials+i2,mask=mask[:,None],other=0.)
        if MODE==0:
            for k in tl.static_range(1,13):
                ok1=n1>k
                ok2=n2>k
                b1=tl.load(partials+i1+k*128,mask=ok1[:,None],other=0.)
                b2=tl.load(partials+i2+k*128,mask=ok2[:,None],other=0.)
                val=tl.where(ok1[:,None],b1+val,val)
                nxt=tl.where(ok2[:,None],b2+nxt,nxt)
        else:
            last=tl.max(tl.maximum(n1,n2),axis=0)
            for k in tl.range(1,last,num_stages=MODE):
                ok1=n1>k
                ok2=n2>k
                b1=tl.load(partials+i1+k*128,mask=ok1[:,None],other=0.)
                b2=tl.load(partials+i2+k*128,mask=ok2[:,None],other=0.)
                val=tl.where(ok1[:,None],b1+val,val)
                nxt=tl.where(ok2[:,None],b2+nxt,nxt)
        va=val.to(tl.bfloat16)
        vb=nxt.to(tl.bfloat16)
        if SAVE:
            tl.store(up_ptr+j,va,mask=mask[:,None])
            tl.store(up_ptr+j+320,vb,mask=mask[:,None])
        aa=va.to(tl.float32)
        bb=vb.to(tl.float32)
    else:
        aa=tl.load(up_ptr+j,mask=mask[:,None],other=0.).to(tl.float32)
        bb=tl.load(up_ptr+j+320,mask=mask[:,None],other=0.).to(tl.float32)
    prob=tl.load(p_ptr+row,mask=mask,other=0.).to(tl.float32)
    gate=tl.minimum(aa,10.)
    x=tl.maximum(tl.minimum(bb,10.),-10.)
    z=gate*tl.sigmoid(gate)
    z=z*x
    z=z*prob[:,None]
    rounded=z.to(tl.bfloat16).to(tl.float32)
    amax=tl.maximum(tl.max(tl.abs(rounded),axis=1),1.e-4)
    power=tl.ceil(tl.log2(amax/448.))
    power=tl.minimum(tl.maximum(power,-127.),127.)
    scale=tl.exp2(power)
    q=tl.clamp(rounded/scale[:,None],-448.,448.).to(tl.float8e4nv)
    restored=q.to(tl.float32)*scale[:,None]
    tl.store(out_ptr+row[:,None]*320+col+offset[None,:],restored,mask=mask[:,None])

configs=[(0,0,0,0)]+[(0,rows,warps,0)for rows,warps in [(1,1),(2,1),(2,2),(4,1),(4,2),(4,4),(8,2),(8,4),(16,4)]]+[(1,rows,warps,s)for rows,warps in [(1,1),(2,2),(4,4),(8,4)]for s in (0,1,3)]
def launch_fold(up,mid,partial,p,m,arm,save=False):
    fold,r,w,mode=configs[arm]
    count=6*m
    def call():
        fold46[(10*((count+r-1)//r),)](mid,up,p,partial,count,r,fold,mode,save,num_warps=w)
        return mid
    return call

def maybe46(sx,w,s,mid,hidden,temp,p,params,m,side,stream,original,scale,second):
    if m<4 or m>8 or s.dtype!=torch.uint8 or second.dtype!=torch.uint8:return False
    if not (side==25 and scale is not None and original is scale.short):
        return False
    if (not temp.is_contiguous()or temp.numel()<400240 or temp.dtype!=torch.float32 or
        not p.is_contiguous()or p.dtype!=torch.float32 or p.numel()!=m*6 or
        hidden.dtype!=torch.bfloat16 or not hidden.is_contiguous()or hidden.shape!=(m*6,320)
        or stream!=torch.cuda.current_stream(sx.device).cuda_stream):
        raise RuntimeError('invalid exact fold preparation')
    from vllm import p102_exec119 as branch
    selected=branch.issue_up(sx,w,s,temp,params,m,stream)
    if not selected and _load46()(sx.data_ptr(),w.data_ptr(),s.data_ptr(),mid.data_ptr(),*params,m,640,5120,6,25,stream):
        raise RuntimeError('expert split emit')
    launch_fold(mid,hidden,temp,p,m,16)()
    if not selected and not torch.cuda.is_current_stream_capturing():
        branch.check_up(sx,w,s,mid,hidden,temp,p,params,m,stream,launch_fold)
    return True
