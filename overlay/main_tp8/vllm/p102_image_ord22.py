"""Explicit image order only for one user turn containing large text gaps.
Never use actual OCR text, alter tool returns or rearrange user content.
This executes on a deep copy already owned by the tokenizer.
"""
import re,os
TYPES=('image_url','input_image','image_pil')
ask=re.compile(r'(?:\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|[1-9]\d?(?:st|rd|nd|th))\b|第\s*[一二三四五六七八九十百零两0-9]{1,4}\s*张|最后一张|倒数第)',re.I)
images=re.compile(r'(?:\b(?:images?|screenshots?|pictures?|attachments?)\b|图[像片]?|截屏|屏幕)',re.I)
marked=re.compile(r'(?:\b(?:image|screenshot|figure|picture)\s*#?\s*\d{1,3}\b|第\s*\d{1,3}\s*张|【图\s*\d|图\s*\d+\s*[:：])',re.I)
def select(messages):
    if not messages or messages[-1].get('role')!='user':return False
    parts=messages[-1].get('content')
    if type(parts) is not list or len(parts)<5:return False
    if any(type(t)is not dict or t.get('type')not in (*TYPES,'text','input_text')for t in parts):return False
    ix=[i for i,b in enumerate(parts)if b.get('type')in TYPES]
    if not 3<=len(ix)<=16 or ix[-1]>=len(parts)-1:return False
    z=parts[-1].get('text','')
    if type(z)is not str or not 8<=len(z)<=8192 or not ask.search(z) or not images.search(z):return False
    for a,b in zip(ix,ix[1:]):
        gap=parts[a+1:b]
        if any(type(o.get('text'))is not str for o in gap)or sum(len(o['text'])for o in gap)<4096:return False
    for i in ix:
        if i and marked.search(str(parts[i-1].get('text',''))[-150:]):return False
        if marked.search(str(parts[i+1].get('text',''))[:100]):return False
    n=len(ix);m=0;y=[]
    for b in parts:
        if b['type']not in TYPES:y.append(b);continue
        m+=1;y+=[dict(type='text',text=f'\n[Image {m} of {n}]\n'),b,dict(type='text',text=f'\n[End image {m} of {n}]\n')]
    messages[-1]['content']=y
    return True
def auto(messages,kwargs):
    # Explicit opt-out and exact replay tools bypass the additional labels.
    if (kwargs.get('p102_preserve_text')is True or kwargs.get('truncation')or
        not os.path.isfile(os.getenv('P102_ORDER22_PLAN',''))):return messages
    if not messages:return messages
    total=0;result=None
    for j,m in enumerate(messages):
        if not isinstance(m,dict)or m.get('role')!='user'or type(m.get('content'))is not list:continue
        x=dict(m)
        if not select([x]):continue
        count=(len(x['content'])-len(m['content']))//2
        if total+count>24:break
        total+=count
        if result is None:result=list(messages)
        result[j]=x
    return messages if result is None else result
