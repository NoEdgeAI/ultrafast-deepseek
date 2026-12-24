"""Optional regular image-batch screen on R18. No decoder replay boundary
changes. Only a contiguous region containing two or more complete images
can use an extra page budget; a normal one-frame follow-up stays unchanged.
"""
import os
def width(req,position,left,desired,cap,limit):
 if cap!=1536 or limit and position<limit or not req.mm_features or req.num_prompt_tokens>327680:return cap
 if req.num_prompt_tokens!=position+left or min(desired,left)<=1536:return cap
 opt=getattr(req.sampling_params,'extra_args',None)or{}
 if opt.get('p102_full_prefill')or 'p102_lab'in opt or getattr(req.sampling_params,'prompt_logprobs',None)is not None:return cap
 pick=opt.get('p102_pack20')
 if pick is None:
    file=os.environ.get('P102_IMAGE_ROWS')
    if not file or not os.path.isfile(file):return cap
    try:
        with open(file)as source:pick=int(source.read(3))
    except (ValueError,OSError):return cap
 if type(pick)is not int or pick not in (1,2,3):return cap
 target=min(left,desired,{1:2048,2:2176,3:2304}[pick])
 total=prior=0;last=0
 for item in req.mm_features:
    a=int(item.mm_position.offset);b=a+int(item.mm_position.length)
    if item.modality!='image'or a<last or a>=b or b-a>1024:return cap
    last=b
    if b<=position:continue
    if a<position:return cap
    if a>=position+target:break
    if b<=position+target:
        total+=1;prior+=int(b<=position+cap)
 # Avoid accepting more text alone or a terminal fragment of one image.
 if total<2 or total<=prior:return cap
 # The ordinary vLLM atomic-span and one-position DSpark guards still apply.
 return target
