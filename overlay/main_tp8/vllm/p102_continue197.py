"""Retain an existing visual replay plan across a long text-only extension.
A hit requires identical prior image spans, identifiers, tokens through the
last archived image, parent namespace and the original replay interval.
This is only address selection. Individual KV block hashes and admission
checks continue to apply. No source text or images are retained."""
from collections import OrderedDict
import array,time,hashlib,json,threading
from vllm.p102_anchor20 import seal
slots=OrderedDict()
links218=OrderedDict()
def local218(namespace,pic):
    # This fixed-size key can only locate a candidate, never approve it.
    v=json.dumps(['join218',namespace,len(pic),pic[-1]],separators=(',',':'),ensure_ascii=True)
    return hashlib.sha256(v.encode()).digest()
def save218(namespace,pic,key,raw,n,expires):
    end=n-256
    if end-pic[-1][1]<7936:return
    check=seal(raw,end,pic)
    sign=local218(namespace,pic)
    with guard:
        links218[sign]=(key,n,end,check,expires)
        links218.move_to_end(sign)
        while len(links218)>128:links218.popitem(last=False)
def new218(namespace,pic,raw,n):
    # Only consider a new suffix when the previous text-only turn was
    # actually processed using the existing archived-image layout.
    seen=time.monotonic()
    for j in range(len(pic)-1,23,-1):
        if pic[j][0]-pic[j-1][1]<8192:continue
        head=pic[:j]
        with guard:item=links218.get(local218(namespace,head))
        if item is None:continue
        prior,m,end,check,expires=item
        if not (m<n and m-256==end and end+64<=pic[j][0] and expires>seen):continue
        if fingerprint(namespace,raw,head)!=prior or seal(raw,end,head)!=check:continue
        return prior,j
    return None,0
guard=threading.RLock()
def fingerprint(namespace,row,pic):
    prefix=seal(row,pic[-1][1],pic)
    tag=json.dumps(['same-visual-197',namespace,len(pic),pic[-1][1]],ensure_ascii=True,separators=(',',':')).encode()
    return hashlib.sha256(tag+prefix).digest()
def keep(namespace,row,pic,n,pivot,limit,stamp,style,groups,salt):
    if style!=(1536,1536)or n-pic[-1][1]>=8192:return
    if not (0<pivot<limit<n and len(stamp)==32 and type(salt)is str and len(salt)==64):return
    token=fingerprint(namespace,row,pic)
    with guard:
        slots[token]=(pivot,limit,stamp,salt,n,time.monotonic()+1800.,groups)
        slots.move_to_end(token)
        while len(slots)>128:slots.popitem(last=False)
def recall(features,ids,params,namespace,normal,base):
    opts=getattr(params,'extra_args',None)or{}
    if (not features or ids is None or not 24<=len(features)<=384 or not 40800<=len(ids)<=1048576 or
        opts.get('p102_modal19')!=2 or opts.get('p102_mm_reuse')!=1 or
        opts.get('p102_incremental',1)!=1 or opts.get('p102_full_prefill')or
        'p102_lab'in opts or 'p102_private21'in opts or
        getattr(params,'prompt_logprobs',None)is not None or getattr(params,'skip_reading_prefix_cache',False)):
        return
    try:
        end=features[-1].mm_position
        n=len(ids)
        gap=n-int(end.offset+end.length)
        if gap<1 or n>base.controlled()or base.regime40()!=(1536,1536):return
        appended=gap<8192
        if appended:
            with guard:
                if not links218:return
            if len(features)<25:return
        if base.ANCHOR in opts and (not normal or opts[base.ANCHOR]!=normal):return
        pic=[];spans=[];prev=-1;first_tight=None
        for item in features:
            p=item.mm_position;a,b=int(p.offset),int(p.offset+p.length)
            if (item.modality!='image'or type(item.identifier)is not str or not prev<=a<b<=n
                or (prev<0 and a<2)or not 8<=b-a<=1024 or ids[a]!=129264 or ids[b-1]!=129264
                or p.extract_embeds_range()!=[(a,b-1)]):return
            if prev>=0 and a-prev<3 and first_tight is None:first_tight=prev
            prev=b;pic.append((a,b,item.identifier));spans.append((a,b))
        raw=memoryview(array.array('I',ids)).cast('B')
        boundary=len(pic)
        if appended:
            key,boundary=new218(namespace,pic,raw,n)
            if key is None:return
        else:
            key=fingerprint(namespace,raw,pic)
        with guard:prior=slots.get(key)
        if prior is None:return
        a,b,stamp,salt,m,expires,groups=prior
        if not m<n<=m+131072 or expires<=time.monotonic()or (n>=224000)!=(m>=224000):return
        if n>=224000 and spans[0][0]>=224000 and (b<224000 or opts.get('p102_lead20',1)!=1 or opts.get('p102_segments',2)!=2):return
        starts=[x for x,y in spans]
        edge=base.protected(spans,n,starts)
        if not base.geometry(spans,n,a,b,edge,starts)or seal(raw,b,pic)!=stamp:return
        if first_tight is not None and first_tight<b+8:return
        if appended:
            if pic[boundary][0]<b+8 or pic[boundary-1][1]>=pic[boundary][0]:return
            if groups or first_tight is not None or gap<8:
                full=base.clusters43(spans,n)
                if not full:return
                if groups and tuple((l,r)for l,r in full if b<=l<pic[boundary][0])!=groups:return
                groups=tuple((l,r)for l,r in full if l>=b)
        elif groups:
            full=base.clusters43(spans,n)
            if not full or tuple((l,r)for l,r in full if l>=b)!=groups:return
        expected=hashlib.sha256(json.dumps(['v24-swa',namespace,b,a],separators=(',',':')).encode()+stamp).hexdigest()
        if expected!=salt:return
        out={**opts,base.ANCHOR:b,base.TAG:a,base.WIDTH40:(1536,1536)}
        if groups:out[base.GROUP43]=groups
        if appended:
            base.log.info('p102 resumed218 cut=%d length=%d old=%d new=%d',b,n,boundary,len(pic)-boundary)
        else:
            save218(namespace,pic,key,raw,n,expires)
        params.extra_args=out
        return b,salt
    except (AttributeError,TypeError,IndexError,ValueError,OverflowError):return

