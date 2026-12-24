"""Use only the contiguous text before the first image on the existing TP2 peer.
The virtual CED end remains exactly the same. Stop the pipeline four full blocks
early and drain while the next full chunk still contains only text.
"""
import os
from vllm.p102_modal19 import cut,offer_data,spans,requested
def offer(req,params,n):
    raw,end=offer_data(req,params,n)
    unchanged=(raw,end,None)
    if raw is not None or not req.mm_features or params is None or req.num_computed_tokens or n<224000:return unchanged
    if getattr(params,'prompt_logprobs',None)is not None or not requested(params):return unchanged
    extra=getattr(params,'extra_args',None)or{}
    style=extra.get('p102_lead20')
    if style is None:style=int(os.path.isfile(os.environ.get('P102_LEAD_PLAN','')))
    if type(style)is not int or style!=1 or extra.get('p102_full_prefill') or extra.get('p102_aux')==0 or 'p102_lab'in extra:return unchanged
    if extra.get('p102_segments',2)!=2 or extra.get('p102_modal19')!=2 or extra.get('p102_mm_reuse')!=1:return unchanged
    boundary=cut(req.mm_features,n,params)
    if boundary!=requested(params) or not 224000<=boundary<n:return unchanged
    early=boundary;prev=0
    for item,(a,b)in zip(req.mm_features,spans(req.mm_features)):
        if item.modality!='image'or not prev<=a<b<=n or b-a>1024:return unchanged
        early=min(early,a);prev=b
    if early==boundary or early<65536:return unchanged
    # The peer sees only schedulable 4090-token text blocks. Reject
    # malformed or unpaired sentinel positions even if span metadata differs.
    tokens=req.prefill_token_ids
    if tokens is None or len(tokens)!=n or not isinstance(tokens,(list,tuple)):return unchanged
    if 129264 in tokens[:early]:return unchanged
    return tokens[:boundary],boundary,early
