"""Select a stable, verifiable all-layer suffix for incremental R18 calls.
Keeps only bounded SHA-256 commitments and lengths, never source, images,
activation data or token ID arrays. The engine's normal KV key, page validity
and modality checks remain mandatory. KV namespaces include the chosen cut."""
import array,hashlib,json,os,struct,threading,time
from collections import OrderedDict
key='_p102_verified_anchor20'
lock=threading.RLock()
history=OrderedDict()
def requested(params):
 ext=getattr(params,'extra_args',None)or{}
 return ext.get(key,0) if type(ext.get(key,0))is int else 0
def clean(spans,cut,n):
 return (32768<=cut<=n-128 and n<1048577 and
         not any(a<cut+64 and b>cut-8192 for a,b,_ in spans))
def seal(data,ends,pic):
 h=hashlib.sha256(data[:ends*4])
 for a,b,x in pic:
    if a>=ends:break
    h.update(struct.pack('<II',a,b))
    h.update(hashlib.sha256(x.encode()).digest())
 return h.digest()
def prepare(features,ids,params,old):
 if params is None:return 0
 opts=getattr(params,'extra_args',None)or{}
 # No externally supplied value is ever allowed to choose an anchor.
 if key in opts:
    opts=dict(opts);del opts[key];params.extra_args=opts
 if (ids is None or len(ids)<33792 or len(ids)>1048576 or
     getattr(params,'prompt_logprobs',None)is not None or
     getattr(params,'skip_reading_prefix_cache',False)or
     opts.get('p102_full_prefill')==1 or 'p102_lab'in opts or
     (features and (opts.get('p102_modal19',0)!=2 or opts.get('p102_mm_reuse',0)!=1))):
    return 0
 flag=opts.get('p102_incremental',None)
 if flag is None:flag=1 if os.path.isfile(os.environ.get('P102_TURN_PLAN',''))else 0
 if type(flag)is not int or flag!=1:return 0
 if any(f.modality!='image'for f in features or ()):return 0
 n=len(ids);now=time.monotonic()
 spans=tuple((int(f.mm_position.offset),int(f.mm_position.offset+f.mm_position.length),f.identifier)for f in features or ())
 prev=0
 for a,b,x in spans:
    if a<prev or a>=b or b-a>1024 or b>n or not isinstance(x,str):return 0
    prev=b
 try:raw=memoryview(array.array('I',ids)).cast('B')
 except (TypeError,OverflowError,ValueError):return 0
 # A short head narrows lookup only. All tokens through the proposed
 # checkpoint, associated image identifiers and original namespace must match.
 regime=hashlib.sha256(json.dumps(old,ensure_ascii=True).encode()+raw[:8192].tobytes()).digest()
 from vllm import p102_seam516 as seam516
 narrow516=seam516.approved(features,ids,params,opts)
 if narrow516:
    # The owner decision partitions only the private candidate registry. The
    # ordinary cache keys already include the exact numerical cut and salt.
    regime=(regime,516)
 with lock:
    group=history.get(regime,[])
    chosen=0;digest=None
    for cut,stored,seen,until in reversed(group):
        if until<=now or not clean(spans,cut,n):continue
        if n>seen+max(65536,seen//3):continue
        trial=seal(raw,cut,spans)
        if trial==stored:chosen=cut;digest=trial;break
    if not chosen:
        # End the bounded replay before the volatile trailing tools. Align
        # to a KV page. Keep the ordinary TP2 admission threshold intact.
        cut=(n-768)//128*128
        if 0<cut%4090<7:cut-=128
        if narrow516:cut=seam516.newcut(n,cut)
        if 224000<=n and cut<224000:return 0
        if not clean(spans,cut,n):return 0
        chosen=cut;digest=seal(raw,cut,spans)
    new=[e for e in group if e[3]>now and e[1]!=digest][-3:]
    new.append((chosen,digest,n,now+1800.))
    history[regime]=new;history.move_to_end(regime)
    while len(history)>128:history.popitem(last=False)
 params.extra_args={**opts,key:chosen}
 return chosen
