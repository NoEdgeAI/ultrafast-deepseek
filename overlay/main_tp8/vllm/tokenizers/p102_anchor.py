"""A second reusable boundary for edits to the current question in a long code project.
Only used with the fingerprinted tokenizer, after checking its first isolation rule.
"""
import hashlib,re,json
def can_split(t):
    try:
        tok=t.backend_tokenizer
        data=json.loads(tok.to_str())
        special=data['added_tokens']
        p=data['pre_tokenizer']['pretokenizers']
        return (data['model']['type']=='BPE' and not data['model'].get('dropout')
            and data['normalizer']=={'type':'Sequence','normalizers':[]}
            and p[0]['type']=='Split' and p[0]['pattern']=={'Regex':r'\p{N}{1,3}'}
            and p[0]['behavior']=='Isolated' and not p[0]['invert']
            and p[-1]['type']=='ByteLevel' and not p[-1]['add_prefix_space']
            and data['post_processor']['type']=='ByteLevel' and not tok.encode_special_tokens
            and all(not e['lstrip'] and not e['rstrip'] and 0<len(e['content'])<=36
                and e['content'][0] in '<｜' for e in special))
    except Exception:return False
digits=re.compile(r'[^0-9][0-9]')
def boundary(s,k):
    # First digit of a new number. The tokenizer splits numbers before all
    # other pretokenization. No added token can cross this boundary.
    if k<36 or k>=len(s) or not '0'<=s[k]<='9' or ord(s[k-1])>=128 or '0'<=s[k-1]<='9':return False
    return '<' not in s[k-36:k] and '｜' not in s[k-36:k]
def digest(s,k):return hashlib.sha256(s[:k].encode('utf-8')).digest()
def right_anchor(text,ids,native,prompt,params):
    # Derive a split from an existing, complete tokenization. Verify that
    # the isolated suffix encodes to the actual suffix before caching it.
    last=len(text)-12000
    for m in digits.finditer(text,last,last+3800):
        cut=m.start()+1
        if not boundary(text,cut):continue
        rest=native(dict(prompt,prompt=text[cut:]),params)['prompt_token_ids']
        if 0<len(rest)<len(ids) and ids[-len(rest):]==rest:
            return cut,digest(text,cut),len(ids)-len(rest)
        break
    return None
