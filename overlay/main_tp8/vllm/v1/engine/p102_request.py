"""Per-request, single central decision for local TP8 benchmark control.
The API process serializes its choice with the request; workers agree on the final vision path with rank zero."""
import os
def decide(params,n):
    if params is not None:
        x=getattr(params,'extra_args',None) or {}
        if "p102_vision19" not in x and 'p102_lab' not in x and os.path.isfile(os.environ.get('P102_VISUAL21_PLAN','')):
            params.extra_args={**x,"p102_vision19":4}
    if params is not None:
        extra=getattr(params,"extra_args",None) or {}
        if "p102_mm_reuse"not in extra and "p102_lab"not in extra and os.path.isfile(os.environ.get("P102_REUSE19_PLAN","")):
            params.extra_args={**extra,"p102_mm_reuse":1}
    if params is not None and n>=32768:
        extra=getattr(params,"extra_args",None) or {}
        if "p102_modal19"not in extra and "p102_lab"not in extra:
            try:
                with open(os.environ.get("P102_MIXED19_PLAN",""),"rb")as fp:
                    mode=fp.read(5).strip()
                if mode in (b"1",b"2"):params.extra_args={**extra,"p102_modal19":int(mode)}
            except OSError:pass
    # This read never modifies the main weights, router, or sampling policy.
    # Selection is serialized by the API before the request reaches TP ranks.
    hpath=os.environ.get("P102_HISTORY19_PLAN")
    args=getattr(params,'extra_args',None) or {}
    if hpath and params is not None and 'p102_history19' not in args and 'p102_lab' not in args:
        try:
            with open(hpath,'rb') as fp:
                choose=fp.read(8).strip()
            if choose in (b'1',b'2',b'3',b'4'):
                params.extra_args={**args,'p102_history19':int(choose)}
        except OSError:pass
    # Single decision in the API process, serialized to the scheduler and
    # all workers. Gate only long TEXT CED during qualification.
    if n>8192 and params is not None:
        x=getattr(params,'extra_args',None) or {}
        fast=os.path.isfile(os.environ.get("P102_LONG_TESTED", ""))
        if not fast and x.get("p102_aux")!=1:
            params.extra_args={**x,"p102_full_prefill":1}
    path=os.environ.get("P102_STAGE_DIR")
    if path and params is not None and (params.temperature or 0)>0:
        args=getattr(params,"extra_args",None)or {}
        if "p102_draft_budget"not in args and "p102_lab"not in args:
            try:
                with open(os.path.join(path,"verify"),"rb")as f:option=f.read(32).strip()
                if option in (b"flat",b"steep",b"empirical",b"band",b"trim",b"dense",b"bounded"):
                    params.extra_args={**args,"p102_draft_budget":option.decode("ascii")}
            except OSError:pass
    tiles=os.environ.get("P102_TILE_POLICY")
    if tiles and n>=1024 and params is not None:
        x=getattr(params,"extra_args",None) or {}
        if "p102_mx_prefill" not in x:
            try:
                with open(tiles,"rb")as f:
                    if f.read(16).strip()==b"1":params.extra_args={**x,"p102_mx_prefill":1}
            except OSError:pass
    path=os.environ.get('P102_PREFILL_POLICY')
    if not path or n<32768 or params.prompt_logprobs is not None:return
    opts=getattr(params,'extra_args',None) or {}
    if 'p102_segments'in opts or opts.get('p102_full_prefill')==1:return
    try:
        with open(path,'rb')as fp:val=fp.read(32).strip()
    except OSError:return
    if val in (b'0g',b'2g',b'3g'):
        params.extra_args=opts={**opts,'p102_gate':1}
        val=val[:1]
    if val in (b'2',b'3'):
        params.extra_args={**opts,'p102_segments':int(val)}
