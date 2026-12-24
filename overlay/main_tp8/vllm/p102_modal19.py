"""Pure, identical decisions in the scheduler and TP8 for mixed R18 inputs.
Accelerate an initial region only if a complete 3072-row replay fits in
a long plain-text gap. No visual position can enter a text-only TP2 handoff.
The suffix after that replay always runs the original full decoder."""
from __future__ import annotations
from vllm.p102_anchor20 import requested
ROWS=4090
MIN_GAP=8192
MIN_PREFIX=32768
BUFFER=256
def spans(features):
 return tuple((int(f.mm_position.offset),int(f.mm_position.offset+f.mm_position.length))for f in features or ())
def cut(features,n,params):
 t=requested(params)
 if t and 32768<=t<=n-128:return t
 if not features or n<MIN_PREFIX or params is None or getattr(params,'prompt_logprobs',None) is not None:return 0
 x=getattr(params,'extra_args',None)or{}
 mode=x.get('p102_modal19')
 if type(mode)is not int or mode not in (1,2) or x.get('p102_full_prefill')==1 or 'p102_lab'in x:return 0
 if any(f.modality!='image'for f in features):return 0
 intervals=spans(features)
 last=0;best=0
 for a,b in intervals:
  if not last<=a<b<=n or b-a>1024:return 0
  k=(a-BUFFER)//ROWS*ROWS
  if k>=MIN_PREFIX and k-last>=MIN_GAP:best=k
  last=b
 if n-last>=MIN_GAP:return int(n)
 if mode==1:return 0
 # Only accelerate a prefix that will cover most of the request.
 if best*2<n:return 0
 return best
def contains(features,start,stop):
 return any(a<stop and b>start for a,b in spans(features))
def offer_data(req,params,n):
 ids=req.prefill_token_ids
 if not req.mm_features and not requested(params):return ids,n
 length=cut(req.mm_features,n,params)
 if not length or not length<n or ids is None or len(ids)<length:return None,n
 if req.num_computed_tokens or contains(req.mm_features,0,length):return None,n
 return ids[:length],length
def plan_request(request):
 if not request.mm_features and not requested(request.sampling_params):return 0
 return cut(request.mm_features,request.num_prompt_tokens,request.sampling_params)
def chunk(request,pos,remaining,desired):
 from vllm.p102_visualedge24 import width as _width24
 trial=_width24(request,pos,remaining,desired)
 if trial is not None:return trial
 boundary=plan_request(request)
 cap=min(remaining,desired,1536)
 if request.mm_features and cap==1536 and (not boundary or pos>=boundary):
    from vllm.p102_picture_span import width
    cap=width(request,pos,remaining,desired,cap,boundary)
 # DSpark looks one token ahead. Do not leave the image-end sentinel
 # for the next target batch when the shifted boundary just touches it.
 if cap>1024 and any(b==pos+cap+1 for _,b in spans(request.mm_features)):
  cap-=1
 if not boundary or pos>=boundary:
  if pos>=boundary and boundary:
   from vllm.p102_terminal20 import stable
   cap=stable(request,boundary,pos,remaining,cap)
  return cap,0
 upto=min(desired,boundary-pos)
 if contains(request.mm_features,pos,pos+upto+8):return min(upto,cap),0
 return None,boundary-pos

def reuse(features,n,params):
 if requested(params) and requested(params)<n:return True
 if not features or params is None or getattr(params,'prompt_logprobs',None)is not None:return False
 x=getattr(params,'extra_args',None) or {}
 # For end-of-prompt CED the entire 3072-token replay remains mandatory.
 return x.get('p102_mm_reuse')==1 and 'p102_lab'not in x and cut(features,n,params)<n
def salt(features,ids,params,old):
 if ids is None or not reuse(features,len(ids),params):return old
 import json,hashlib
 # Do not reuse lower-layer KV left incomplete by a different CED plan.
 # Previous user salts still partition all entries. The mode and exact cut
 # fully determine where complete lower decoder states become available.
 plan=json.dumps(['r18-cua-1',cut(features,len(ids),params),old],separators=(',',':'))
 return 'r18-cua-'+hashlib.sha256(plan.encode()).hexdigest()
def can_reuse(req):
 return ((bool(req.mm_features) or requested(req.sampling_params)) and isinstance(getattr(req,'cache_salt',None),str)
         and req.cache_salt.startswith('r18-cua-') and
         reuse(req.mm_features,req.num_prompt_tokens,req.sampling_params))
