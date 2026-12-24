"""Async singleton Max tool decoding. Keep all 7 schedule slots and all original
grammar rules. Only actual verification rows plus the bonus affect target logits.
The active width is supplied by compacted input metadata, never inferred from IDs.
"""
KEY='_owner_tool_prefix429'
def option(x):
    v=x.get(KEY)
    return v if type(v)is int and v in (1,2,3) else 0
def eligible(sp,opts,structural):
    mode=option(opts)
    if not mode or not structural:return 0
    config=getattr(getattr(sp,'vllm_config',None),'scheduler_config',None)
    if getattr(config,'async_scheduling',None)is not True:return 0
    if not (getattr(sp,'max_num_reqs',None)==1 and sp.num_speculative_steps==7
            and opts.get('_p102_incremental421')==1 and opts.get('p102_limit15')==0
            and opts.get('p102_draft_budget')=='marginal' and opts.get('p102_r11')==2
            and opts.get('p102_r12')==7 and opts.get('p102_fast_host')==1
            and opts.get('p102_round_key')==1 and opts.get('p102_proposal')=='full'
            and not any(opts.get(k)for k in ('p102_lab','p102_carry','p102_qhead21','p102_private21','p102_head_key'))):
        return 0
    return mode
def stamp(handler,ib,sp):
    lane=getattr(sp,'_r11_active',None)
    m=getattr(lane,'tool429',0)
    handler._ticket429=None
    if (m and ib.has_structured_output_reqs and ib.num_reqs==1 and len(handler.req_ids)==1 and
        ib.req_ids[0]==handler.req_ids[0] and handler.num_draft_tokens==7 and handler.draft_tokens_np is not None):
        # mode, owner, width after compaction, readable prefix after restoration, lane
        handler._ticket429=[m,ib.req_ids[0],None,7 if m!=3 else None,lane]
def refresh(r,reqs,lane,bound,want):
    if getattr(lane,'tool429',0)!=3:return
    handler=r.draft_tokens_handler
    tick=getattr(handler,'_ticket429',None)
    if tick is None or tick[4] is not lane or len(reqs)!=1 or tick[1]!=reqs[0]:return
    if want>bound:
        # The original copy predates exact replay. Preserve its wait and allocation
        # lifetime. Refresh from the corrected request state before verification.
        import torch
        from vllm.v1.worker.gpu.async_utils import async_copy_to_np
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed
        with gpu_sync_allowed():handler.copy_event.synchronize()
        t=r.req_states.draft_tokens[:1,:7].clone()
        handler.copy_stream.wait_stream(torch.cuda.current_stream(handler.device))
        with torch.cuda.stream(handler.copy_stream):
            handler.draft_tokens_np=async_copy_to_np(t)
            t.record_stream(handler.copy_stream)
            handler.copy_event.record()
    tick[3]=max(int(bound),int(want))
def observe(handler,ib):
    tick=getattr(handler,'_ticket429',None)
    if tick is None or not ib.has_structured_output_reqs or ib.num_reqs!=1 or tick[1]!=ib.req_ids[0]:return
    k=int(ib.num_draft_tokens)
    if k>0:
        # Read from the final compacted layout immediately before execution.
        if not (1<=k<=7 and len(ib.logits_indices)==k+1):raise RuntimeError('tool compact shape')
        tick[2]=k
def readable(tick):
    k=tick[3]
    if k is None:
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed
        with gpu_sync_allowed():k=int(tick[4].bound15.limit.item())
    if not 3<=k<=7:raise RuntimeError('tool invalid upper prefix')
    return k
def finish(handler):
    result=handler.get_draft_tokens()
    tick=getattr(handler,'_ticket429',None)
    handler._ticket429=None
    if tick is None or result is None or len(result.req_ids)!=1 or result.req_ids[0]!=tick[1]:return result
    seq=result.draft_token_ids[0]
    capacity=readable(tick)
    if tick[2] is None:
        # Interrupted/empty batch: later scheduler still checks the owner and placeholders.
        if tick[0]==3:del seq[capacity:]
        return result
    k=tick[2]
    if len(seq)!=7 or not 1<=k<=capacity:raise RuntimeError('tool prefix unavailable')
    if tick[0]==1:
        result._shadow429=(tick[1],k)
    else:
        del seq[k:]
    return result
def selected(seq):
    # A trailing run of grammar padding never represents a valid candidate.
    if not 1<=len(seq)<=7 or seq[-1]!=-1:return seq
    n=len(seq)
    while n and seq[n-1]==-1:n-=1
    return seq[:n] if n else seq
def shadow(drafts,out,req,req_id,orig,ids,advance):
    marker=getattr(drafts,'_shadow429',None)
    if marker is None or marker[0]!=req_id:return
    n=marker[1]
    if not 1<=n<=orig<=7:return
    if len(out.scheduled_spec_decode_tokens)!=1:return
    if option(getattr(req.sampling_params,'extra_args',None)or {})!=1:return
    trial=list(ids[:n])
    if advance:
        trial=req.structured_output_request.grammar.validate_tokens(trial)
    seq=list(trial)+[-1]*(orig-len(trial))
    out._trial429=(req_id,n,seq)
def verify(scheduler,out,reqs,mask):
    trial=getattr(out,'_trial429',None)
    if trial is None or len(reqs)!=1 or trial[0]!=reqs[0]:return mask
    # The existing xgrammar operation rolls back all tentative accepted tokens.
    # Its backing store is reused. Preserve the original byte-for-byte.
    from vllm.logger import init_logger
    log=init_logger('vllm.validation429')
    req_id,n,seq=trial
    original=None if mask is None else mask.copy()
    data=out.scheduled_spec_decode_tokens
    result=scheduler.structured_output_manager.grammar_bitmask(scheduler.requests,reqs,{req_id:seq})
    a=data[req_id]
    valid=(len(a)==len(seq)and a[:n]==seq[:n]and type(original)==type(result))
    if valid and original is not None:
        valid=bool(original.shape==result.shape and original.shape[0]>=n+1 and
                   original.dtype==result.dtype and (original[:n+1]==result[:n+1]).all())
    if not valid:log.error('p102 tool prefix audit discrepancy active=%d',n)
    mixed=bool(original is not None and (original[:n+1]!=-1).any())
    bits=getattr(scheduler,'_proof429',None)
    if bits is None:bits=scheduler._proof429=[0]*6
    bits[0]+=1;bits[1]+=int(valid);bits[2]+=int(mixed);bits[3]+=int(n<7);bits[4]+=n+1;bits[5]+=int(not valid)
    if bits[0] in (1,25) or bits[0]%512==0 or (mixed and (bits[2] in (1,5) or bits[2]%64==0)):
        log.info('p102 proof429 checked=%d equal=%d constrained=%d shortened=%d rows=%d mismatch=%d',*bits)
    return original
