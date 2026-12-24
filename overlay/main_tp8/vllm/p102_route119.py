"""SM89 routing experiment. Every candidate includes the full expert
index and a lossless key made from all FP32 bits. Keep smaller ID on ties.
Expert values and routing-weight arithmetic use the original FP32 operations."""
from vllm.triton_utils import triton,tl,tldevice
from vllm.models.deepseek_v4_1.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID
import torch
@triton.jit
def _combine103(Tmp,Arrangement:tl.constexpr,X,B,V,Tok,W,L,Scale,Img:tl.constexpr,N:tl.constexpr,K:tl.constexpr,Size:tl.constexpr,
              MM:tl.constexpr,WAY:tl.constexpr,WEIGHTS:tl.constexpr):
    r=tl.program_id(0)
    a=tl.arange(0,Size)
    source=X+r*N
    valid=a<N
    bias=tl.load(B+a,mask=valid,other=0.).to(tl.float32)
    if MM:
        tag=tl.load(Tok+r)
        visual=(tag>=Img)&(tag<Img+5)
        alt=tl.load(V+a,mask=valid,other=0.).to(tl.float32)
        bias=tl.where(visual,alt,bias)
    # Include the exact initially positive zero used by output14.
    p=tl.full((Size,),0.,tl.float32)
    for h in tl.static_range(0,16):
        if Arrangement==0:
            idx=(a//16)*2048+h*128+(a%8)*16+(r//2)*4+(r%2)+((a%16)//8)*2
        elif Arrangement==1:
            idx=(a//16)*2048+h*128+r*16+(a%16)
        elif Arrangement==2:
            idx=h*3072+r*384+a
        elif Arrangement==3:
            idx=r*6144+(a//16)*256+h*16+(a%16)
        elif Arrangement==4:
            idx=r*6144+h*384+a
        else:
            idx=h*3072+(a//16)*128+(a%8)*16+(r//2)*4+(r%2)+((a%16)//8)*2
        u=tl.load(Tmp+idx,mask=valid,other=0.).to(tl.float32)
        p=tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;",constraints="=f,f,f",args=[p,u],dtype=tl.float32,is_pure=True,pack=1)
    tl.store(source+a,p,mask=valid)
    val=tl.sqrt(tl.maximum(p,0.)+tldevice.log1p(tldevice.exp(-tl.abs(p))))
    z=tl.where(valid,val+bias,-float('inf'))
    z=tl.where(z==z,z,-1.e30)
    if WAY==1 or WAY==2 or WAY==4:
        bits=tl.where(z==0.,0.,z).to(tl.int32,bitcast=True)
        sorted_bits=bits^((bits>>31)&0x7fffffff)
        if WAY==2:
            key=sorted_bits.to(tl.int64)*1024+(512-a).to(tl.int64)
        else:key=sorted_bits
    else:key=z
    pos=tl.arange(0,8)
    ws=tl.zeros((8,),tl.float32)
    ix=tl.zeros((8,),tl.int32)
    for j in tl.static_range(0,K):
        if WAY==3 or WAY==4:
            expert=tl.argmax(key,axis=0,tie_break_left=True).to(tl.int32)
        elif WAY==2:
            best=tl.max(key,axis=0)
            expert=512-(best&1023).to(tl.int32)
        else:
            best=tl.max(key,axis=0)
            expert=tl.min(tl.where(key==best,a,N),axis=0).to(tl.int32)
        if WEIGHTS==0:
            value=tl.sum(tl.where(a==expert,val,0.),axis=0)
            ws=tl.where(pos==j,value,ws)
        ix=tl.where(pos==j,expert,ix)
        if WAY==1 or WAY==4:key=tl.where(a==expert,-2139095041,key)
        elif WAY==2:key=tl.where(a==expert,-2190433321984+(512-a).to(tl.int64),key)
        else:key=tl.where(a==expert,-float('inf'),key)
    if WEIGHTS==1:
        ws=tl.where(pos<K,tl.gather(val,ix,axis=0),0.)
    if WEIGHTS==2:
        selected=tl.load(source+ix,mask=(pos<K)&(ix>=0)&(ix<N),other=0.)
        vals=tl.sqrt(tl.maximum(selected,0.)+tldevice.log1p(tldevice.exp(-tl.abs(selected))))
        ws=tl.where(pos<K,vals,0.)
    total=tl.sum(ws,axis=0)
    ws*=Scale/tl.where(total>0.,total,1.)
    tl.store(W+r*K+pos,ws,mask=pos<K)
    tl.store(L+r*K+pos,ix,mask=pos<K)

def invoke(tmp,layout,x,b,v,token,out,index,scale,tech):
    row,n=x.shape
    k=index.size(1)
    way,sel,warps=tech
    _combine103[(row,)](tmp,layout,x,b,v if v is not None else b,token if token is not None else index[:,0],out,index,scale,
                      IMAGE_SENTINEL_BASE_ID,n,k,triton.next_power_of_2(n),v is not None,way,sel,num_warps=warps)

