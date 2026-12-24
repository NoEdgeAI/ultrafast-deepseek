"""Prune duplicated segment-only metadata for layers never entered.
The full, non-segmented context (including snapshot/restore tables) is
left untouched. Returning an unknown group is always the conservative option."""
from __future__ import annotations
import re,logging
log=logging.getLogger(__name__)
LAYER=re.compile(r'(?:^|\.)layers\.([0-9]+)(?:\.|$)')
class Groups(list):
    __slots__=('start312','end312','count312','omitted312')
def keep312(name,stop,low=2):
    if not isinstance(name,str):return True
    m=LAYER.findall(name)
    if len(m)!=1 or name.split('.').count('layers')!=1 or len(m[0])>2 or (len(m[0])>1 and m[0][0]=='0'):return True
    v=int(m[0])
    return v>=40 or low<=v<stop
def reduce312(src,stop,low=2):
    if not 11<=stop<=14:raise ValueError('invalid encoder split')
    result=Groups();result.start312=low;result.end312=stop;result.count312=0
    unused=set()
    for gs in src:
        curr=[]
        for g in gs:
            names=getattr(g,'layer_names',None)
            if not names or any(keep312(s,stop,low)for s in names):curr.append(g);continue
            unused.update(names)
            result.count312+=1
        result.append(curr)
    assert len(src)==len(result)
    active={k for gs in result for g in gs for k in g.layer_names}
    result.omitted312=frozenset(unused-active)
    return result
def segment312(runner,i,owner,step,segments):
    original=runner._p102_builders[i]
    if not (owner is not None and getattr(owner,'narrow312',False) and owner.active and owner.text274
        and not owner.failed and owner.depth305 in (11,12,13,14)and 0<owner.step<owner.limit
        and not step.plan.num_decoder_tokens and len(step.plan.requests)==1 and segments==2):return original
    r=step.plan.requests[0]
    if (not r.is_prefilling or r.start!=owner.step*4090 or r.query_len!=4090
        or r.prefill_len!=owner.prompt or step.plan.num_input_tokens!=4090):return original
    mem=getattr(owner,'_segments312',None)
    if mem is None:mem=owner._segments312={}
    prev=mem.get(i)
    if prev is None or prev[0] is not original or prev[1].end312!=owner.depth305:
        v=reduce312(original,owner.depth305,0 if owner.front320 else 2)
        mem[i]=(original,v)
        if not owner.rank:log.info('p102 segment312 cut=%d original=%d absent=%d',v.end312,sum(map(len,original)),v.count312)
    use=mem[i][1]
    owner.batches312=getattr(owner,'batches312',0)+1
    return use
def shadow312(original,atlas,used):
    # For the reference route, log only key classes that the live layers read.
    # Avoid printing request IDs or address contents.
    class Record(dict):
        def get(self,k,*a):
            if k in atlas.omitted312:used.add(k)
            return dict.get(self,k,*a)
        def __getitem__(self,k):
            if k in atlas.omitted312:used.add(k)
            return dict.__getitem__(self,k)
    return Record(original)
