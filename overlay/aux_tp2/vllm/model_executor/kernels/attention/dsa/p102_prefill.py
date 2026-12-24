"""Share each decoded MXFP4 key across several independent query rows of the same request."""
import torch
from vllm.triton_utils import triton,tl
from vllm.model_executor.kernels.attention.dsa.dsv41_indexer import _predecode_q,_decode_e2m1
@triton.jit
def _rows(Q,K,Weights,Tbl,Start,End,Cu,Logits,WStride,KStride,OStride,Pages,Capacity,Width,NRows,
          Size:tl.constexpr,R:tl.constexpr,C:tl.constexpr):
    row=tl.program_id(0)*R
    slots=tl.arange(0,R)
    rr=row+slots
    heads=tl.arange(0,R*32)
    valid=(row+heads//32)<NRows
    tokens=tl.arange(0,128)
    starts=tl.load(Start+rr,mask=rr<NRows,other=0)
    ends=tl.load(End+rr,mask=rr<NRows,other=0)
    full_end=tl.max(ends,0)
    ref=tl.load(Cu)
    q=tl.load(Q+(row*32+heads[:,None])*128+tokens[None,:],mask=valid[:,None],other=0)
    hw=tl.load(Weights+(row+heads//32)*WStride+(heads%32),mask=valid,other=0.).to(tl.float32)
    for i in range(tl.program_id(1),tl.cdiv(Width,C),tl.num_programs(1)):
        cols=i*C+tl.arange(0,C)
        pos=cols-ref
        index=pos//Size
        off=pos%Size
        ok=(cols<full_end)&(cols<Width)&(pos>=0)&(index<Pages)
        page=tl.load(Tbl+index,mask=ok,other=-1).to(tl.int64)
        ok=ok&(page>=0)&(page<Capacity)
        v=tl.load(K+page[None,:]*KStride+off[None,:]*64+tokens[:,None]//2,mask=ok[None,:],other=0)
        n=tl.where((tokens[:,None]&1)==0,v&15,v>>4)
        sv=tl.load(K+page[None,:]*KStride+Size*64+off[None,:]*4+tokens[:,None]//32,mask=ok[None,:],other=0)
        k=(_decode_e2m1(n)*tl.exp2(sv.to(tl.float32)-127.)).to(tl.bfloat16)
        dot=tl.dot(q,k)
        weighted=tl.maximum(dot,0.)*hw[:,None]
        scores=tl.sum(tl.reshape(weighted,(R,32,C)),axis=1)
        mask=(cols[None,:]>=starts[:,None])&(cols[None,:]<ends[:,None])&ok[None,:]
        dest=Logits+rr[:,None].to(tl.int64)*OStride+cols[None,:]
        tl.store(dest,tl.where(mask,scores,-float('inf')),mask=(rr[:,None]<NRows)&(cols[None,:]<Width))

def grouped(q,qs,k,w,bt,ends,width,starts,cu,out):
    rows=4; cols=16; warps=4; programs=16384; stages=1
    assert bt.shape[0]==1 and cu.numel()==2 and out.shape[0]==len(q) and k.dtype==torch.uint8
    qf=_predecode_q(q,qs)
    if 16<=len(q)<=1024:
        from vllm.models.deepseek_v4_1.nvidia import p102_tower_probe as branch
        peer=branch._peer
        if peer is not None and peer.active and peer.ctrl.get(38)==1:
            from vllm.p102_wide287 import window287 as window272
            if window272(qf,k,w,bt,ends,width,out,starts,cu):
                return out
    a=triton.cdiv(len(q),rows)
    b=min(triton.cdiv(width,cols),max(8,programs//a))
    _rows[(a,b)](qf,k,w,bt,starts,ends,cu,out,w.stride(0),k.stride(0),out.stride(0),bt.shape[1],k.shape[0],
        width,len(q),k.shape[1],rows,cols,num_warps=warps,num_stages=stages)
    return out
