"""If a tiny cache hit costs the long-input TP2 stage, qualify full replay.
Use only a fresh, singleton, text-only request. A miss never rewrites existing
cache pages; the allocator remains responsible for all prefix ownership.
"""
from vllm.logger import init_logger
import os
log=init_logger(__name__)
def prefer(req,hit,uncached,available=None):
    if not (0<hit<=32768)or req.num_computed_tokens or req.num_output_tokens or req.mm_features:return False
    n=req.num_prompt_tokens
    if n<224000 or req.num_tokens!=n or not req.prompt_token_ids or len(req.prompt_token_ids)!=n:return False
    p=getattr(req,'sampling_params',None)
    if p is None or p.prompt_logprobs is not None or req.skip_reading_prefix_cache:return False
    opts=p.extra_args or {}
    percent=opts.get('p102_small_hit',0)
    if type(percent)!=int or not 1<=percent<=5 or 100*hit>n*percent:return False
    if (uncached and hit+uncached>n*.1)or opts.get('p102_aux')==0 or opts.get('p102_full_prefill')==1:return False
    if 'p102_lab'in opts or opts.get('p102_segments',2)!=2:return False
    if req.kv_transfer_params or req.ec_transfer_params:return False
    if available is None:
        # The same owner, epoch, liveness and fault fence as the existing
        # handoff; the eventual offer still validates the real peer state.
        from vllm import p102_live
        try:available=bool(p102_live.select(p102_live.settings(),n,False))
        except (ValueError,OSError,RuntimeError,KeyError,TypeError,IndexError):return False
    return bool(available)
def reroute(req,hit,uncached):
    if not prefer(req,hit,uncached):return False
    log.info('p102: full prefill selected for small cached prefix; available=%d offered=%d',req.num_prompt_tokens,hit)
    return True
