"""Evaluate V4.1 Engram gates on one row shard, distribute only values and FP32 gates.
This file is concatenated to the unmodified prefix of the matching upstream Triton kernel.
"""
    tl.store(output+token_idx*output_stride_t+hc_idx*output_stride_h,gate)

@triton.jit
def _apply_packed(Hidden,Value,Gate,Out,
                  h0,h1,v0,g0,o0,o1,DIM:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0).to(tl.int64)
    stream=tl.program_id(1).to(tl.int64)
    p=tl.program_id(2)*BLOCK+tl.arange(0,BLOCK)
    hidden=tl.load(Hidden+row*h0+stream*h1+p,mask=p<DIM,other=0.).to(tl.float32)
    value=tl.load(Value+row*v0+p,mask=p<DIM,other=0.).to(tl.float32)
    gate=tl.load(Gate+row*g0+stream)
    tl.store(Out+row*o0+stream*o1+p,hidden+gate*value,mask=p<DIM)

def make_pack(hidden,kv,q,k,mask,eps,clamp,length):
    n,hc,d=hidden.shape
    assert n>0 and (hc,d)==(4,5120) and kv.shape==(n,25600)
    assert kv.dtype==hidden.dtype==torch.bfloat16 and kv.stride(1)==hidden.stride(2)==1
    result=torch.empty((length,d+8),device=kv.device,dtype=kv.dtype)
    result[:n,:d].copy_(kv[:,4*d:])
    gates=result[:,d:].view(torch.float32)
    if n<length:result[n:].zero_()
    _pack_gate[(4*n,)](hidden,kv,q,k,mask if mask is not None else hidden,gates,n,
        *hidden.stride(),*kv.stride(),*q.stride(),*k.stride(),mask.stride(0) if mask is not None else 0,
        gates.stride(0),gates.stride(1),1,eps,clamp,DIM=d,HC_MULT=hc,BLOCK_SIZE=8192,HAS_MASK=mask is not None,num_warps=8)
    return result

def apply_pack(hidden,payload):
    n,hc,d=hidden.shape;assert payload.shape[0]>=n
    out=torch.empty_like(hidden)
    gates=payload[:,d:].view(torch.float32)
    _apply_packed[(n,hc,triton.cdiv(d,512))](hidden,payload,gates,out,hidden.stride(0),hidden.stride(1),
         payload.stride(0),gates.stride(0),out.stride(0),out.stride(1),d,512,num_warps=4)
    return out

def eval_engram(layer,hidden,ids,mask):
    from vllm.distributed import get_tp_group
    h=get_tp_group().device_communicator.p102_link
    assert h is not None and h.ag.world_size==8 and layer.wkv.gather_output
    parts=layer.embed(ids).flatten(-2)
    assert layer.wkv.bias is None
    local=layer.wkv.quant_method.apply(layer.wkv,parts,None)
    n=len(local);span=(n+7)//8
    begin=h.ag.rank*span;end=min(n,begin+span)
    assert local.shape==(n,3200) and local.dtype==torch.bfloat16 and n>=1280
    shard=h.by_rows(local)
    bundle=make_pack(hidden[begin:end],shard,layer.q_weight,layer.k_weight,
        None if mask is None else mask[begin:end],layer.eps,layer.clamp_value,span)
    gathered=h.gather(bundle,0)
    return apply_pack(hidden,gathered)
