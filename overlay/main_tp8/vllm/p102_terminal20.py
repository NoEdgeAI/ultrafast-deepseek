"""Two full decoder chunks with the same chronological input and page alignment.
Only applies past a verified replay position in a completely text suffix.
Never moves a multimodal span, affects decode, or changes a prefix cut.
"""
import os
def stable(request,boundary,pos,remaining,cap):
 if not boundary or pos<boundary or cap!=1536 or not 1536<remaining<1664:return cap
 if request.num_prompt_tokens!=pos+remaining or boundary<32768:return cap
 opts=getattr(request.sampling_params,'extra_args',None)or{}
 if (not opts.get('_p102_verified_anchor20') or 'p102_lab'in opts or
    opts.get('p102_full_prefill') or getattr(request.sampling_params,'prompt_logprobs',None)is not None):return cap
 value=opts.get('p102_finish20')
 if value is None:value=1 if os.path.isfile(os.environ.get('P102_FINISH_PLAN',''))else 0
 if type(value)is not int or value not in (1,2):return cap
 for f in request.mm_features or ():
    if int(f.mm_position.offset+f.mm_position.length)>=pos-128:return cap
 # Leave a full page or more on the final pass and respect the 1536 row limit.
 return 1024 if value==1 else 1280

