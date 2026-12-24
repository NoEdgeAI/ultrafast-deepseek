"""Exact fast negative for all-open masks in a single, append-only DeepSeek reasoning stream.
All markers, padding, alternative parsers and resumed inputs fall back. No token or mask edits.
"""
KEY="_p102_incremental421"
def admissible(req):
    return (getattr(req,'resumable',True) is False and getattr(req,'streaming_queue',1)is None
        and (getattr(getattr(req,'sampling_params',None),'extra_args',None)or{}).get(KEY)==1
        and type(getattr(req,'_all_token_ids',None))is list)
def reset(request):
    if hasattr(request,'_summary421'):request._summary421=None
def boundary(engine,req,history):
    """Call only on the validated built-in parser. Appended markers override prefix state."""
    if (not admissible(req) or req._all_token_ids is not history or not history):
        return engine.is_reasoning_end(history)
    end=engine._reasoning_end_token_id
    start=engine._reasoning_start_token_id
    stops=engine._turn_boundary_token_ids
    if type(end)is not int or not (start is None or type(start)is int) or stops is None:
        return engine.is_reasoning_end(history)
    identity=(id(history),end,start,tuple(stops),engine.parser_engine_config.initial_state)
    saved=getattr(req,"_summary421",None)
    n=len(history)
    if saved is None or saved[0]!=identity or not 0<saved[1]<=n or history[saved[1]-1]!=saved[2]:
        result=engine.is_reasoning_end(history)
    elif saved[1]==n:return saved[3]
    elif n-saved[1]>32:result=engine.is_reasoning_end(history)
    else:
        # An event-free extension leaves the previous last boundary in force.
        result=saved[3]
        for i in range(n-1,saved[1]-1,-1):
            word=history[i]
            if word==end or word==start or word in stops:
                result=engine.is_reasoning_end(history[i:])
                break
    req._summary421=(identity,n,history[-1],result)
    return result
def open_window(manager,req,seq):
    st=getattr(req,'structured_output_request',None)
    if (not admissible(req)or manager.enable_in_reasoning or st is None or
        st.reasoning_ended is not False or st.grammar is None or manager._grammar_bitmask is None or
        manager.vllm_config.model_config.is_diffusion or type(seq)not in (tuple,list)or not 1<=len(seq)<=7):
        return False
    from vllm.v1.structured_output import _p102_engine
    reasoner=manager._get_reasoner(req)
    engine=_p102_engine(reasoner)
    if engine is None:return False
    end=engine._reasoning_end_token_id
    start=engine._reasoning_start_token_id
    stops=engine._turn_boundary_token_ids
    if stops is None or type(end)is not int:return False
    for word in seq:
        if type(word)is not int or not 0<=word<129280 or word==end or word==start or word in stops:return False
    if not req._all_token_ids or manager.should_fill_bitmask(req):return False
    if boundary(engine,req,req._all_token_ids):return False
    # Under these predicates every draft row and the bonus row would be
    # reset to all ones. The upstream scheduler returns None after that.
    return True

def exact_end(engine,request,history):
    if not admissible(request):return engine.is_reasoning_end(history)
    ended=boundary(engine,request,history)
    if request.sampling_params.extra_args.get('_p102_check421')==1:
        if ended!=engine.is_reasoning_end(history):
            raise RuntimeError("p102 incremental reasoning mismatch")
    return ended
def expected(manager,request,seq):
    if seq and seq[-1]==-1 and (getattr(request.sampling_params,'extra_args',None)or{}).get('_owner_tool_prefix429')in (2,3):
        from vllm.p102_prefix429 import selected
        seq=selected(seq)
    if not open_window(manager,request,seq):return 0
    v=getattr(request,"_open421",0)+1
    request._open421=v
    check=request.sampling_params.extra_args.get('_p102_check421')==1
    if v in (1,1024,4096,8192,16384):
        from vllm.logger import init_logger
        init_logger("vllm.mask421").info("p102 identity421 check=%d windows=%d",int(check),v)
    return 2 if check else 1
