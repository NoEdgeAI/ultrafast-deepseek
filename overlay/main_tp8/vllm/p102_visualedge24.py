"""Additional isolated replay windows for image sequences at the tail.
The last decoder replay may include only *whole* images. Choose a boundary
with enough distance to keep the local dependency cone of every output,
including draft features, entirely within the replay and full suffix.
The global compressed KV and index are produced as usual for all rows.
Only enabled by an owner-set pilot file. No client-provided anchor is used.
"""
import array,bisect,hashlib,json,os,stat,struct,threading,time,logging
from pathlib import Path
from collections import OrderedDict
from vllm.p102_anchor20 import key as ANCHOR,seal,requested
TAG='_p102_visual24_pivot'
WIDTH=3072
ROW_LIMIT=3760
PRICES={'preflight':98304,'moderate':327680,'long':1048576}
history=OrderedDict()
lock=threading.RLock()
log=logging.getLogger('vllm.replay24')
def controlled():
    loc=os.getenv('P102_IMAGE_CED24')
    if not loc:return 0
    try:
        p=Path(loc);s=p.lstat()
        if s.st_uid==os.getuid()and not s.st_mode&0o077 and stat.S_ISREG(s.st_mode)and s.st_nlink==1 and 0<s.st_size<=16:
            return PRICES.get(p.read_text().strip(),0)
    except (OSError,UnicodeError):pass
    return 0
def earlier(spans,p,heads):
    j=bisect.bisect_right(heads,p)-1
    return spans[j][0]if j>=0 and p<spans[j][1]else p
def protected(spans,n,heads):
    # Every affected position is at most 127 steps behind the query, or
    # within a bidirectional image. Round back an entire affected image
    # at each step. Overapproximate all 20 local decoder layers, the three
    # draft layers and a final guard layer. Never shorten the original 3072.
    left=earlier(spans,n-1,heads)
    for _ in range(24):
        left=earlier(spans,max(0,left-128),heads)
    return max(0,left-128)
def geometry(spans,n,a,t,edge,heads):
    if not (32768<=t<=n-2048 and WIDTH<=t-a<=ROW_LIMIT and t-WIDTH<=edge):return False
    if not any(a<=l and r<=t for l,r in spans):return False
    if any(l<t+8 and r>t-8 for l,r in spans):return False
    if any(l<a+2 and r>a-1 for l,r in spans):return False
    start=earlier(spans,t-WIDTH,heads)
    if not a<=start<=edge or t-start<WIDTH:return False
    # Keep bidirectional spans wholly in a single terminal input chunk.
    if any(l<t and r>a and (l<a or r>t)for l,r in spans):return False
    if t-start>4090:return False
    return True
def candidate(spans,n,base=0):
    direct=basic(spans,n,base)
    if (not direct[1] or not 72<=len(spans)<=384 or n>327680 or n<44000):
        return direct
    # Only continuous screen histories, not text-dominated prompts.
    if spans[0][0]>8192 or spans[-2][0]<n-3200:return direct
    # Reserve one more frame for the changed last user suffix in an edit.
    shorter=spans[-3][0]-1
    if shorter<40800:return direct
    a,t=basic(spans[:-3],shorter,base)
    if not a or not 0<direct[1]-t<=4096:return direct
    heads=[l for l,r in spans]
    if not geometry(spans,n,a,t,protected(spans,n,heads),heads):return direct
    return a,t
def basic(spans,n,base=0):
    heads=[l for l,r in spans]
    edge=protected(spans,n,heads)
    for i in range(len(spans)-1,-1,-1):
        l,r=spans[i]
        end=spans[i+1][0]if i+1<len(spans)else n
        if end-r<24:continue
        t=r+12
        if t<32768 or t<base+8192:break
        if t>edge+WIDTH or t>n-2048:continue
        # One guard token before the replay start and one for DSpark.
        a=earlier(spans,t-WIDTH,heads)-2
        if geometry(spans,n,a,t,edge,heads):return a,t
    return 0,0
GROUP43='_p102_suffix_images43'
WIDTH40='_p102_screen_rows40'
def clusters43(spans,n):
    # Combine touching intervals for scheduling only. Preserve the actual
    # positions and IDs in every attention, rotary and digest operation.
    groups=[]
    for a,b in spans:
        if groups and a==groups[-1][1]:
            groups[-1]=(groups[-1][0],b)
        else:groups.append((a,b))
    if n-spans[-1][1]<1 or any(b-a>1534 for a,b in groups):return None
    return tuple(groups)
def clamp43(req,p,remaining,desired):
    record=(getattr(req.sampling_params,'extra_args',None)or{}).get(GROUP43)
    if not record:return None
    stop=p+min(remaining,desired,1536)
    if stop<=p:return 0,0
    for a,b in record:
        # Both the block and its one-step-shifted inputs are atomic.
        if b<=p:continue
        if p<a and stop>=a and stop<b:
            stop=a-1
            break
        if a<=p<b and stop<b:return 0,0
    return max(0,stop-p),0
WIDE40=((2048,1536),(2560,1536),(3072,1536),(3584,1536),(4090,1536),(3072,2176),(3584,2304),(4090,2304))
def regime40():
    default=(1536,1536)
    v=os.environ.get('P102_SCREEN_ROWS40','')
    if not v:return default
    if v=='controlled':
        src=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/screen40_choice')
        try:
            s=src.lstat()
            if (src.resolve()!=src or not stat.S_ISREG(s.st_mode)or s.st_uid!=os.getuid()
                or s.st_mode&0o077 or s.st_nlink!=1 or not 1<=s.st_size<=4):return default
            v=src.read_text().strip()
        except (UnicodeError,OSError):return default
    return WIDE40[int(v)-1]if v in tuple(map(str,range(1,len(WIDE40)+1)))else default
def prepare(features,ids,params,namespace,normal):
    if params is None:return normal,namespace
    opts=getattr(params,'extra_args',None)or{}
    if GROUP43 in opts:
        opts=dict(opts);del opts[GROUP43];params.extra_args=opts
    if WIDTH40 in opts:
        opts=dict(opts);del opts[WIDTH40];params.extra_args=opts
    if TAG in opts:
        opts=dict(opts);del opts[TAG];params.extra_args=opts
    if features and 24<=len(features)<=384 and ids is not None and 40800<=len(ids)<=1048576:
        import sys
        from vllm import p102_continue197
        continuation=p102_continue197.recall(features,ids,params,namespace,normal,sys.modules[__name__])
        if continuation:
            log.info('p102 archived197 position=%d length=%d images=%d',continuation[0],len(ids),len(features))
            return continuation
    if normal or ANCHOR in opts or not features or not 24<=len(features)<=384:return normal,namespace
    if (ids is None or not 40800<=len(ids)<=1048576 or opts.get('p102_modal19')!=2 or
          opts.get('p102_mm_reuse')!=1 or 'p102_lab'in opts or 'p102_private21'in opts or
          opts.get('p102_incremental',1)!=1 or opts.get('p102_full_prefill')or
          getattr(params,'prompt_logprobs',None)is not None or getattr(params,'skip_reading_prefix_cache',False)):
        return normal,namespace
    n=len(ids)
    if n>controlled():return normal,namespace
    try:
        spans=[];pic=[];prev=-1;first_tight=None
        for obj in features:
            if obj.modality!='image' or type(obj.identifier)is not str:return normal,namespace
            p=obj.mm_position
            a,b=int(p.offset),int(p.offset+p.length)
            if prev<0 and a<2:return normal,namespace
            if prev>=0 and a-prev<3 and first_tight is None:first_tight=prev
            if not prev<=a<b<=n or not 8<=b-a<=1024 or ids[a]!=129264 or ids[b-1]!=129264:return normal,namespace
            if p.extract_embeds_range()!=[(a,b-1)]:return normal,namespace
            prev=b;spans.append((a,b));pic.append((a,b,obj.identifier))
        if prev>n-1 or n-prev>=8192:return normal,namespace
        if prev>n-8 and first_tight is None:first_tight=prev
        groups43=None
        if first_tight is not None:
            groups43=clusters43(spans,n)
            if not groups43:return normal,namespace
        from vllm.p102_modal19 import cut
        base=cut(features,n,params)
        if base==n:return normal,namespace
        # Never demote an eligible plain-text pipeline.
        if n>=224000 and spans[0][0]>=224000 and (opts.get('p102_lead20',1)!=1 or opts.get('p102_segments',2)!=2):return normal,namespace
        choices40=regime40()
        raw=memoryview(array.array('I',ids)).cast('B')
        heads=[l for l,r in spans];edge=protected(spans,n,heads)
        first_new72=next((a for a,b in spans if b-a not in (386,977)),0)
        plain72=(1536,1536);ns72=namespace
        if first_new72 and (choices40[1]!=1536 or first_new72<spans[23][1]):
            choices40=plain72
        choices72=(choices40,plain72)if first_new72 and choices40!=plain72 else (choices40,)
        with lock:
            now=time.monotonic()
            for chosen72 in choices72:
                reuse_only72=bool(first_new72 and chosen72!=plain72)
                namespace=ns72
                if chosen72!=plain72:
                    namespace=hashlib.sha256(json.dumps(['row40',chosen72,ns72],separators=(',',':')).encode()).hexdigest()
                regime=hashlib.sha256(json.dumps(namespace,ensure_ascii=True).encode()+raw[:8192].tobytes()).digest()
                previous=[x for x in history.get(regime,[])if x[4]>now]
                pivot=limit=0
                for a,b,z,m,until in reversed(previous):
                    if n>m+131072 or b<base+8192:continue
                    if first_tight is not None and first_tight<b+8:continue
                    if reuse_only72 and first_new72<b+8:continue
                    if geometry(spans,n,a,b,edge,heads)and seal(raw,b,pic)==z:
                        pivot,limit=a,b;break
                if reuse_only72 and not limit:continue
                if not limit and first_tight is not None:return normal,ns72
                if not limit:pivot,limit=candidate(spans,n,base)
                if not limit:return normal,ns72
                if n>=224000 and spans[0][0]>=224000 and limit<224000:return normal,ns72
                choices40=chosen72
                break
            if not limit:return normal,ns72
            stamp=seal(raw,limit,pic)
            old=[v for v in previous if v[2]!=stamp][-3:]
            history[regime]=old+[(pivot,limit,stamp,n,now+1800.)]
            history.move_to_end(regime)
            while len(history)>128:history.popitem(last=False)
        # Cache buckets are bound to this exact prefix and both endpoints.
        salt=hashlib.sha256(json.dumps(['v24-swa',namespace,limit,pivot],separators=(',',':')).encode()+stamp).hexdigest()
        params.extra_args={**opts,ANCHOR:limit,TAG:pivot,WIDTH40:choices40}
        if groups43:
            params.extra_args[GROUP43]=tuple((a,b)for a,b in groups43 if a>=limit)
            log.info('p102 tail43 reuse=%d after=%d groups=%d',limit,n-limit,len(params.extra_args[GROUP43]))
        if choices40!=(1536,1536):
            log.info('p102 screen40 prefix=%d suffix=%d images=%d',*choices40,len(spans))
        log.info('p102 visual replay24 rows=%d windows=%d start=%d end=%d protected=%d suffix=%d',n,len(spans),pivot,limit,edge,n-limit)
        from vllm import p102_continue197
        p102_continue197.keep(namespace,raw,pic,n,pivot,limit,stamp,choices40,
                               params.extra_args.get(GROUP43),salt)
        return limit,salt
    except (ValueError,OverflowError,TypeError,AttributeError,IndexError):return normal,namespace
def pivot(params):
    if params is None:return 0
    p=(getattr(params,'extra_args',None)or{}).get(TAG,0)
    t=requested(params)
    return p if type(p)is int and 0<p<t and WIDTH<=t-p<=ROW_LIMIT else 0
def width(request,pos,remaining,desired):
    p=pivot(request.sampling_params)
    if not p:return None
    limit=requested(request.sampling_params)
    opts=getattr(request.sampling_params,'extra_args',None)or{}
    arm=opts.get(WIDTH40)
    candidate=tuple(arm)if type(arm)in (list,tuple)else()
    cap40=(1536,1536)if candidate not in WIDE40 else candidate
    if pos>=limit:
        result=clamp43(request,pos,remaining,desired)
        if result is not None:return result
        # Optional suffix variants are modest in size. Exclude decoder
        # transitions and contexts where port metadata has changed.
        if cap40[1]<=1536 or remaining<=1536 or desired<=1536:return None
        if request.num_prompt_tokens!=pos+remaining:return None
        from vllm.p102_modal19 import contains as _holds
        count=min(desired,remaining,cap40[1])
        if not _holds(request.mm_features,pos,pos+count+2):return None
        if any(q.mm_position.offset+q.mm_position.length==pos+count+1 for q in request.mm_features):
            count-=1
        return count,0
    if pos==p:
        want=limit-p
        if desired<want or remaining<want:raise RuntimeError('visual replay has too few terminal input slots')
        return want,0
    if pos>p:raise RuntimeError('visual replay crossed protected endpoint')
    if pos+desired<p:
        if cap40[0]<=1536 or desired<=1536:return None
        from vllm.p102_modal19 import contains as _holds
        if not _holds(request.mm_features,pos,pos+desired+8):return None
        length=min(desired,cap40[0])
        if length>1024 and any(q.mm_position.offset+q.mm_position.length==pos+length+1 for q in request.mm_features):
            length-=1
        return length,0
    # Earlier chunks may be small. Never coalesce an image into a chunk
    # longer than the explicitly validated chunk limit.
    from vllm.p102_modal19 import contains
    count=p-pos
    if contains(request.mm_features,pos,p+2):count=min(cap40[0],count)
    if count>1024 and any(q.mm_position.offset+q.mm_position.length==pos+count+1 for q in request.mm_features):
        count-=1
    return count,0
def cache_limit(req,cut):
    pos=pivot(req.sampling_params)
    return pos if pos and requested(req.sampling_params)==cut else cut-WIDTH

