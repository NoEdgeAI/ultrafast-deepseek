"""Parallel, exact BPE before the first number split. Never use for arbitrary tokenizers."""
import os,threading
from concurrent.futures import ThreadPoolExecutor
from .p102_anchor import boundary,digits
def segments(text):
    starts=[0]
    while starts[-1]+140000<len(text):
        start=starts[-1]+67584
        for m in digits.finditer(text,start,min(start+32768,len(text))):
            if boundary(text,m.start()+1):
                starts.append(m.start()+1)
                break
        else:break
    starts.append(len(text))
    return [text[i:j]for i,j in zip(starts,starts[1:])]
def affinity():
    try:
        mask=set(range(17,25)).intersection(os.sched_getaffinity(0))
        if len(mask)==8:os.sched_setaffinity(0,mask)
    except (AttributeError,OSError):pass
class ParallelEncoder:
    def __init__(self,t):
        from tokenizers import Tokenizer
        self.lock=threading.Lock()
        self.pool=None
        self.count=0
        # A private, read-only copy avoids changing truncation or padding in
        # shared upstream tokenizers. Construction only follows SHA checks.
        self.codec=Tokenizer.from_str(t.backend_tokenizer.to_str())
        self.codec.no_padding();self.codec.no_truncation()
        if self.codec.num_special_tokens_to_add(False)!=0 or self.codec.encode_special_tokens:
            raise ValueError('inserted specials must be absent')
    def one(self,s):
        return self.codec.encode_batch_fast([s],add_special_tokens=False)[0].ids
    def batch(self,text,max_input):
        # /tokenize intentionally has no context limit. Fall back to the native
        # tokenizer if a trial runs beyond this model's physical window.
        if max_input is None:max_input=1048576
        if not (160000<=len(text)<=5600000 and max_input>=32768):
            return None
        pieces=segments(text)
        if len(pieces)<2:return None
        with self.lock:
            if self.pool is None:
                self.pool=ThreadPoolExecutor(max_workers=8,thread_name_prefix='p102bpe',initializer=affinity)
            pool=self.pool
        ids=[]
        for values in pool.map(self.one,pieces):
            ids.extend(values)
            if len(ids)>max_input or len(ids)>1048576:return None
        if ids and ids[-1]==128821:
            self.count+=1
            return ids
        return None
