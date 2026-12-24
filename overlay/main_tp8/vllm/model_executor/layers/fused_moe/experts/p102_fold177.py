from vllm.triton_utils import triton,tl
@triton.jit
def fold177(out_ptr,up_ptr,p_ptr,partials,rows,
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
        i1=g[:,None]*(21*128)+(col%128)+offset[None,:]
        i2=u[:,None]*(21*128)+((col+320)%128)+offset[None,:]
        val=tl.load(partials+i1,mask=mask[:,None],other=0.)
        nxt=tl.load(partials+i2,mask=mask[:,None],other=0.)
        if MODE==0:
            for k in tl.static_range(1,21):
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
    count=3*m
    def call():
        fold177[(10*((count+r-1)//r),)](mid,up,p,partial,count,r,fold,mode,save,num_warps=w)
        return mid
    return call
