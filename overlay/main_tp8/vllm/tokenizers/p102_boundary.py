"""Cache the last unchanged rendered high-effort prefix on this tokenizer only."""
from array import array
from hashlib import sha256
from threading import Lock
import time

class BoundaryCache:
    def __init__(self, t):
        self.lock=Lock()
        self.slot=None
        self.hit=0
        self.edit_hits=0
        self.can_anchor=False
        self.parallel=None
        self.enabled=False
        self.seal='<think>'
        try:
            data=t.get_added_vocab()
            if data.get(self.seal)!=128821:return
            if any(tok!=self.seal and (self.seal in tok or any(tok.startswith(self.seal[i:])for i in range(len(self.seal)))) for tok in data):return
            if t.backend_tokenizer.encode_special_tokens:return
            self.enabled=True
            import os
            if os.environ.get("P102_EDIT_CACHE")=="1":
                from .p102_anchor import can_split
                self.can_anchor=(can_split(t) and t.backend_tokenizer.num_special_tokens_to_add(False)==0)
                if self.can_anchor and os.environ.get("P102_PARALLEL_TOKENIZE")=="1":
                    from .p102_parallel import ParallelEncoder
                    try:self.parallel=ParallelEncoder(t)
                    except (AttributeError,TypeError,ValueError):pass
        except (AttributeError,TypeError):return

    def encode(self,t,s,kw):
        fn=t.encode
        if (not self.enabled or len(s)<65536 or not s.endswith(self.seal)
                or any(v not in (None,False)for v in kw.values())):
            return fn(s,add_special_tokens=False,**kw)
        with self.lock:
            if self.slot is not None and self.slot[3]<time.monotonic():
                self.slot=None
            prev=self.slot
        ids=None
        if prev is not None:
            length,digest,vec,limit=prev
            if (length<=len(s) and limit>=time.monotonic()
                    and s[length-len(self.seal):length]==self.seal
                    and sha256(s[:length].encode('utf8')).digest()==digest):
                tail=s[length:]
                ids=vec.tolist()
                if tail:ids.extend(fn(tail,add_special_tokens=False,**kw))
                self.hit+=1
        if ids is None:ids=fn(s,add_special_tokens=False,**kw)
        if ids and ids[-1]==128821 and len(ids)<=1048576:
            with self.lock:
                self.slot=(len(s),sha256(s.encode('utf8')).digest(),array('I',ids),time.monotonic()+900)
        return ids

    def online(self, native, build, prompt, params):
        text=prompt['prompt']
        if (not self.enabled or not isinstance(text,str) or len(text)<65536
            or not text.endswith(self.seal) or params.truncate_prompt_tokens is not None
            or params.return_token_offsets or params.truncation_side is not None
            or ((prompt.get("multi_modal_data") or prompt.get("multi_modal_uuids"))
                 and not __import__('os').path.isfile(__import__('os').environ.get('P102_MMBPE_PLAN','')))
            or params.do_lower_case):
            return native(prompt,params)
        # The verified postprocessor inserts no new tokens. Use independent keys
        # for the two special-token modes and never save a truncated input.
        key=bool(params.add_special_tokens)
        max_input=params.max_input_tokens
        with self.lock:
            prev=getattr(self,'rendered',None)
            if prev is not None and prev[3]<time.monotonic():
                prev=self.rendered=None
        result=None
        if prev is not None and prev[4]==key:
            k,digest,packed,_,_,anchor=prev
            if (k<=len(text) and text[k-len(self.seal):k]==self.seal and
                    (max_input is None or len(packed)<=max_input) and
                    sha256(text[:k].encode('utf8')).digest()==digest):
                tail=text[k:]
                ids=packed.tolist()
                if tail:
                    rest=native(dict(prompt,prompt=tail),params)
                    ids.extend(rest['prompt_token_ids'])
                if max_input is None or len(ids)<=max_input:
                    result=build(ids,prompt)
                    self.hit+=1
            if (result is None and self.can_anchor and anchor is not None
                    and (max_input is None or anchor[2]<max_input)):
                from .p102_anchor import boundary,digest as key_hash
                cut,sha,units=anchor
                if boundary(text,cut) and key_hash(text,cut)==sha:
                    tail=native(dict(prompt,prompt=text[cut:]),params)['prompt_token_ids']
                    if max_input is None or units+len(tail)<=max_input:
                        seq=packed[:units].tolist()
                        seq.extend(tail)
                        result=build(seq,prompt)
                        self.hit+=1
                        self.edit_hits+=1
        if result is None and self.parallel is not None:
            ids=self.parallel.batch(text,max_input)
            if ids is not None:result=build(ids,prompt)
        if result is None:result=native(prompt,params)
        ids=result['prompt_token_ids']
        if (ids and ids[-1]==128821 and len(ids)<=1048576
                and (max_input is None or len(ids)<=max_input)):
            anchor=None
            if self.can_anchor and len(text)>=131072:
                from .p102_anchor import right_anchor
                anchor=right_anchor(text,ids,native,prompt,params)
            val=(len(text),sha256(text.encode('utf8')).digest(),array('I',ids),time.monotonic()+900,key,anchor)
            with self.lock:self.rendered=val
        return result
