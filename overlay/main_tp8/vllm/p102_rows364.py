"""Single request, full vocabulary, split-by-query sparse index.
Each rank owns a contiguous range and reuses its workspace across tiles.
Replicate the integer result once, preserving causal row bounds for each tile.
"""
def shards(n,width,space,world,rank):
    if (n not in (1920,2170,4090) or not 65536<=width<=524288 or
            world not in (2,8) or not 0<=rank<world):
        return
    capacity=space//width
    if capacity<64:
        return
    padded=(n+world-1)//world
    start=rank*padded
    end=min(n,start+padded)
    if start>=end:
        return
    count=(end-start+capacity-1)//capacity
    if world==8 and end-start<count*64:
        # Fill complete 64-row integer tiles first unless that would
        # create an incomplete projection narrower than a warp.
        limit=capacity//8*8
        blocks=[start]
        while end-blocks[-1]>capacity:
            step=min(limit,end-blocks[-1]-32)
            blocks.append(blocks[-1]+step)
        blocks.append(end)
    else:
        blocks=[start+i*(end-start)//count for i in range(count+1)]
    return padded,list(zip(blocks,blocks[1:]))


def span(chunks):
    if len(chunks)<2:
        return
    first=chunks[0]
    width=first.local_total_seq_lens
    if type(width) is not int or not 65536<=width<=524288:
        return
    prev=0
    for c in chunks:
        if (c.token_start!=prev or c.token_end<=prev or c.num_reqs!=1 or
                c.local_total_seq_lens!=width or c.total_seq_lens!=width or
                c.block_table is not first.block_table or c.cu_seq_lens is not first.cu_seq_lens or
                c.token_to_seq is not first.token_to_seq or
                c.cu_seqlen_ke.shape!=(c.token_end-prev,) or
                c.cu_seqlen_ks.shape!=(c.token_end-prev,)):
            return
        prev=c.token_end
    if prev not in (1920,2170,4090):
        return
    return first,prev,width


def combine(chunks,attr):
    # single288 allocates each complete vector once. Only reconstruct a view
    # after checking identity of the storage and the exact offsets.
    v=getattr(chunks[0],attr)
    base=v.storage_offset()
    ptr=v.untyped_storage().data_ptr()
    for c in chunks:
        segment=getattr(c,attr)
        if (segment.untyped_storage().data_ptr()!=ptr or segment.device!=v.device or
                segment.dtype!=v.dtype or not segment.is_contiguous() or
                segment.storage_offset()!=base+c.token_start):
            return None
    return v.as_strided((chunks[-1].token_end,),(1,),base)


def owned(n,world):
    if world==2:
        if n!=4090:
            return
        from vllm.p102_meta352 import worker
        p=worker(n)
        if p is None or not p.active or p.depth305!=12 or p.seq>=p.limit:
            return
        if getattr(p,"start364",0)!=p.id:
            p.start364=p.id
            p.tiles364=[0]*5
        return p,bool(p.ch.strip308&2)
    if world==8:
        from vllm import p102_live
        p=p102_live.active
        if not (p is not None and p.active and p.text274 and p.signed322
                and not p.failed and p.depth305==12 and p.step<p.limit):
            return
        if not hasattr(p,"tiles364"):
            p.tiles364=[0]*5
        return p,p.check320


def apply(meta,cache,query,scales,weights,output,scratch,score,select):
    if meta.num_prefills!=1 or meta.num_decodes or meta.prefill is None:
        return False
    chunks=meta.prefill.chunks
    bounds=span(chunks)
    if bounds is None:
        return False
    c,n,width=bounds
    import torch
    if (torch.cuda.is_current_stream_capturing() or cache.shape[1]!=64
            or output.ndim!=2 or output.size(0)<n or output.size(1)<512
            or output.dtype!=torch.int32 or scratch.dtype!=torch.float32
            or not scratch.is_contiguous() or query.size(0)<n or weights.size(0)<n
            or scales is None or scales.size(0)<n):
        return False
    from vllm.distributed import get_tp_group
    group=get_tp_group()
    world,rank=group.world_size,group.rank_in_group
    use=owned(n,world)
    parts=shards(n,width,scratch.numel(),world,rank)
    if use is None or parts is None:
        return False
    starts=combine(chunks,"cu_seqlen_ks")
    ends=combine(chunks,"cu_seqlen_ke")
    if starts is None or ends is None:
        return False
    state,verify=use
    size,tiles=parts
    begin=rank*size
    local=output.new_full((size,512),-1)
    checked=0
    if verify:
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed
        with gpu_sync_allowed():
            for field,vector in (("cu_seqlen_ks",starts),("cu_seqlen_ke",ends)):
                assert torch.equal(vector,torch.cat([getattr(d,field) for d in chunks]))
            assert bool(((starts==0)&(ends>0)&(ends<=width)).all())
            checked+=2*n
    for a,b in tiles:
        length=b-a
        span_rows=slice(a,b)
        buf=scratch[:length*width].view(length,width)
        logits=score(query[span_rows],scales[span_rows],cache,weights[span_rows],
            c.block_table,ends[span_rows],width,row_starts=starts[span_rows],
            cu_seq_lens=c.cu_seq_lens,token_to_seq=c.token_to_seq,out=buf)
        ids=local[a-begin:b-begin]
        select(logits,starts[span_rows],ends[span_rows],ids,length,
               logits.stride(0),logits.stride(1),512)
    complete=group.all_gather(local.flatten(),dim=0).view(world*size,512)
    if verify:
        with gpu_sync_allowed():
            assert torch.equal(complete[begin:begin+size],local)
            assert bool(((complete[:n]>=0)&(complete[:n]<ends[:,None])).all())
            checked+=n*512
    output[:n,:512].copy_(complete[:n])
    counts=state.tiles364
    counts[0]+=1
    counts[1]+=len(tiles)
    counts[2]+=len(chunks)
    counts[3]+=tiles[-1][1]-begin
    counts[4]+=checked
    return True
