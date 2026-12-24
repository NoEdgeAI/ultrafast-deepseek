"""One launch for three DSpark slot maps and common inputs.
Single-request non-prefill shape only. Slot tables are re-read on each
call, with the same null page, rejected suffix and context-limit rules.
"""
import torch,os
from vllm.triton_utils import triton,tl
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
log=init_logger('vllm.fill28')
_seen=set()
@triton.jit
def _three28(Output,Position,QueryCu,Seq,QuerySlots,CtxPos,CtxSlots,
             Indices,SamplePos,Mapping,Temp,Seeds,Target,SourceCu,Batch,
             Last,Upcoming,Nsample,Nreject,T0,S0,Page0,Page1,Page2,
             Cap0,Cap1,Cap2,StrideQ,StrideC,MaskId,Limit,MaxN,
             G0:tl.constexpr,G1:tl.constexpr,G2:tl.constexpr,
             B0:tl.constexpr,B1:tl.constexpr,B2:tl.constexpr,
             Null:tl.constexpr,Tile:tl.constexpr):
    group=tl.program_id(0)
    tid=tl.program_id(1)
    if group==0:
        table=Page0
        capacity=Cap0
        block=B0
        gid=G0
    elif group==1:
        table=Page1
        capacity=Cap1
        block=B1
        gid=G1
    else:
        table=Page2
        capacity=Cap2
        block=B2
        gid=G2
    if tid>0:
        data=7+(tid-1)*Tile+tl.arange(0,Tile)
        tl.store(QuerySlots+gid*StrideQ+data, Null,mask=data<MaxN)
        return
    # Exactly one live request, no decode context parallelism.
    start=tl.load(SourceCu)
    end=tl.load(SourceCu+1)
    reject=tl.load(Nreject)
    valid=end-reject
    last=tl.load(Target+tl.maximum(0,valid-1))
    idx=tl.arange(0,16)
    active=idx<(valid-start)
    cp=tl.load(Target+start+idx,mask=active,other=0)
    page=tl.minimum(cp//block,capacity-1)
    pn=tl.load(table+page,mask=active,other=0).to(tl.int64)
    addr=tl.where(active&(pn!=0),pn*block+cp%block,Null)
    tl.store(CtxSlots+group*StrideC+start+idx,addr,mask=idx<end-start)
    query=idx<7
    pos=last+1+idx
    qb=tl.minimum(pos//block,capacity-1)
    qt=tl.load(table+qb,mask=query,other=0).to(tl.int64)
    qr=tl.where(qt!=0,qt*block+pos%block,Null)
    tl.store(QuerySlots+gid*StrideQ+idx,qr,mask=query)
    if group==0:
        state=tl.load(Batch)
        if tl.load(Nsample)>0:
            bonus=tl.load(Last+state).to(tl.int32)
        else:
            bonus=tl.load(Upcoming+state).to(tl.int32)
        tl.store(CtxPos+start+idx,cp,mask=idx<end-start)
        tl.store(Output+idx,tl.where(idx==0,bonus,MaskId),mask=query)
        tl.store(Position+idx,tl.minimum(pos,Limit-1),mask=query)
        tl.store(QueryCu,0)
        tl.store(QueryCu+1,7)
        tl.store(Seq,tl.minimum(last+8,Limit))
        tl.store(Indices+idx,idx,mask=query)
        tl.store(SamplePos+idx,pos+1,mask=query)
        tl.store(Mapping+idx,state,mask=query)
        tl.store(Temp+state,tl.load(T0+state))
        tl.store(Seeds+state,tl.load(S0+state))
def visible(sp,n):
    a=sp.input_buffers
    return (a.input_ids[:7],a.positions[:7],a.query_start_loc[:2],a.seq_lens[:1],
            *(sp.block_tables.slot_mappings[g,:sp.max_num_tokens]for g in sp.draft_kv_cache_group_ids),
            sp.context_positions[:n],sp._context_slot_mappings[:,:n],sp.sample_indices[:7],
            sp.sample_pos[:7],sp.sample_idx_mapping[:7],sp.temperature[:1],sp.seeds[:1])
def eligible(sp,ib):
    if (not sp.sample_from_anchor or sp.num_query_per_req!=7 or sp.num_speculative_steps!=7 or
        sp.max_num_reqs!=1 or sp.max_num_tokens<7 or sp.max_num_tokens>8192 or
        ib.num_reqs!=1 or ib.num_reqs_after_padding!=1 or not 1<=ib.num_tokens<=8 or
        ib.has_prefill or ib.idx_mapping_np[0]!=0 or len(sp.draft_kv_cache_group_ids)!=3 or
        sp.block_tables.cp_size!=1 or sp.block_tables.cp_rank!=0 or ib.query_start_loc.numel()!=2 or
        not ib.positions.is_cuda or ib.positions.dtype!=torch.int64 or not ib.positions.is_contiguous()
        or sp.max_model_len!=1048576 or sp.parallel_drafting_token_id!=128799):return False
    a,b=sp.block_tables.slot_mappings,sp._context_slot_mappings
    groups=sp.draft_kv_cache_group_ids
    blk=sp.block_tables
    if (a.ndim!=2 or b.ndim!=2 or a.dtype!=torch.int64 or b.dtype!=torch.int64 or a.stride(1)!=1 or b.stride(1)!=1
        or a.shape[1]<sp.max_num_tokens or b.shape[1]<ib.num_tokens or b.shape[0]!=3 or a.stride(0)<a.shape[1] or b.stride(0)<b.shape[1]
        or len(set(groups))!=3 or min(groups)<0 or max(groups)>=len(a) or len(blk.input_block_tables)<=max(groups)):return False
    for g in groups:
        table=blk.input_block_tables[g]
        if (table.ndim!=2 or len(table)!=1 or table.stride(1)!=1 or
            table.stride(0)!=table.shape[1]or table.dtype!=torch.int32 or table.device!=a.device or
            blk.kernel_block_sizes[g]not in (16,32,64,128,256,512)or table.shape[1]<1):return False
    return True
def start(sp,ib,sampled,rejected,last,upcoming,temperatures,seeds,dummy):
    if os.environ.get('P102_SLOT28')!='triple' or dummy or not eligible(sp,ib):return None
    from vllm import p102_observe as obs
    if obs.current is not None or obs.decode_path not in ('fast','trace','audit'):return None
    a=sp.input_buffers
    blk=sp.block_tables
    groups=sp.draft_kv_cache_group_ids
    tables=[blk.input_block_tables[g]for g in groups]
    sizes=[int(blk.kernel_block_sizes[g])for g in groups]
    length=sp.max_num_tokens
    items=(a.input_ids,a.positions,a.query_start_loc,a.seq_lens,blk.slot_mappings,sp.context_positions,
           sp._context_slot_mappings,sp.sample_indices,sp.sample_pos,sp.sample_idx_mapping,sp.temperature,sp.seeds,
           ib.positions,ib.query_start_loc,ib.idx_mapping,last,upcoming,sampled,rejected,temperatures,seeds)
    if any(t is None or t.device!=a.input_ids.device or not t.is_contiguous()or t.numel()<1 for t in items):return None
    if min(t.numel()for t in (a.input_ids,a.positions,sp.sample_indices,sp.sample_pos,sp.sample_idx_mapping))<7 or a.query_start_loc.numel()<2:return None
    if min(ib.positions.numel(),sp.context_positions.numel())<ib.num_tokens:return None
    _three28[(3,1+triton.cdiv(length-7,256))](*items,*tables,*(x.stride(0)for x in tables),
         blk.slot_mappings.stride(0),sp._context_slot_mappings.stride(0),sp.parallel_drafting_token_id,sp.max_model_len,
         length,*groups,*sizes,PAD_SLOT_ID,256,num_warps=4)
    signature=tuple(sizes)
    if signature not in _seen:
        _seen.add(signature);log.info('p102 triple28 prepared %s',signature)
    if obs.decode_path=='audit'and obs.audit_counts.get('slots28',0)<48:
        return tuple(t.clone()for t in visible(sp,ib.num_tokens))
    return True
def compare(sp,ib,evidence):
    from vllm import p102_observe as obs
    ref=visible(sp,ib.num_tokens)
    checks=torch.stack([(a==b).all()for a,b in zip(ref,evidence,strict=True)])
    with gpu_sync_allowed():
        if not checks.all().item():raise RuntimeError('p102 audit discrepancy DSpark slot maps')
    obs.audit_counts['slots28']=obs.audit_counts.get('slots28',0)+1

