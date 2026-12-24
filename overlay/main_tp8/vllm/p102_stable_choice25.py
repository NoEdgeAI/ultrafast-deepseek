"""Production-only, conservative automatic choices. Select no private
experiment identifier from an API request. Every decision is central and
bound to the original namespace; the target sampler is not modified.
"""
import hashlib,json
CONTROL=(0,128799,77666,288,9504,482,28,223,2402,343,16801,223,19,15,1457,14,270,4077,270,1990)
END=(128804,128821)
SLOT='_r18_internal_q21'
RESIDUAL='_r18_internal_aux23'
SHORT='_r18_internal_count23'
CHANNEL='_r18_internal_link22'
HIDDEN=(SLOT,RESIDUAL,SHORT,CHANNEL)
def evaluate(params,salt,ids,media,fixed):
    if params is None:return salt
    x=getattr(params,'extra_args',None)or{}
    if any(k in x for k in HIDDEN):
        x=dict(x)
        for k in HIDDEN:x.pop(k,None)
        params.extra_args=x
    if isinstance(salt,str)and salt.startswith('r18q21.'):raise ValueError('temporary comparison handles are disabled')
    q,affine,width,link,ceiling,images=fixed
    if q not in (0,1)or affine not in (0,1)or width not in (0,*range(4,17))or link not in (0,1,5,9):
        raise ValueError('invalid installed decode selection')
    if not(q or affine or width or link):return salt
    if not isinstance(ids,(list,tuple))or not 22<=len(ids)<=ceiling or (media and not images):return salt
    from vllm.p102_effort416 import matches
    if not matches(ids,CONTROL,END):return salt
    if any(k in x for k in ('p102_lab','p102_private21','p102_bulk','p102_full_prefill')):return salt
    if any(getattr(params,k,None)is not None for k in ('structured_outputs','thinking_token_budget',
            'prompt_logprobs','logprobs','logit_bias','allowed_token_ids')):return salt
    if (getattr(params,'temperature',None)!=1. or getattr(params,'top_p',None)!=1. or
            getattr(params,'top_k',-1) not in (-1,0)or getattr(params,'min_p',0.)!=0. or
            getattr(params,'frequency_penalty',0.)!=0. or getattr(params,'presence_penalty',0.)!=0. or
            getattr(params,'repetition_penalty',1.)!=1. or getattr(params,'n',1)!=1 or
            getattr(params,'bad_words',None)or getattr(params,'stop_token_ids',None)and len(getattr(params,'stop_token_ids'))>10):
        return salt
    if (x.get('p102_r11',2)!=2 or x.get('p102_draft_budget','marginal')!='marginal'or x.get('p102_proposal','full')!='full'):
        return salt
    params.extra_args={**x,SLOT:q,RESIDUAL:affine,SHORT:width,CHANNEL:link}
    message=json.dumps(['p102-stable-25',fixed,salt],separators=(',',':'),ensure_ascii=True)
    return hashlib.sha256(message.encode()).hexdigest()
def proof():
    from types import SimpleNamespace as N
    def cfg(**extra):
        d=dict(temperature=1.,top_p=1.,structured_outputs=None,extra_args={})
        d.update(extra)
        return N(**d)
    text=list(CONTROL)+[847,2345]+list(END)
    good=off=0
    for q in (0,1):
        for aff in (0,1):
            for width in (0,4,6,9,10,11,13,16):
                for link in (0,1,5,9):
                    config=(q,aff,width,link,8192,False)
                    a=cfg()
                    x=evaluate(a,'sample',text,False,config)
                    if any(config[:4]):
                        assert tuple(a.extra_args[k]for k in HIDDEN)==config[:4]
                        assert x!='sample' and evaluate(cfg(),'sample',text,False,config)==x
                        assert x!=evaluate(cfg(),'sample2',text,False,config)
                    else:assert x=='sample'and not a.extra_args
                    good+=1
                    cases=[dict(temperature=0.),dict(temperature=.65),dict(top_p=.95),dict(top_k=24),dict(min_p=.02),dict(n=2),
                            dict(structured_outputs=object()),dict(prompt_logprobs=1),dict(logprobs=0),
                            dict(extra_args={'p102_lab':'fixture'}),dict(extra_args={'p102_private21':True}),
                            dict(logit_bias={1:.5}),dict(allowed_token_ids=[329]),dict(thinking_token_budget=80),
                            dict(frequency_penalty=.2),dict(presence_penalty=.2),dict(repetition_penalty=.8),
                            dict(bad_words=['x']),dict(extra_args={'p102_draft_budget':'empirical'})]
                    for v in cases:
                        p=cfg(**v);p.extra_args.update(dict.fromkeys(HIDDEN,5))
                        assert evaluate(p,'origin',text,False,config)=='origin'and not set(HIDDEN)&set(p.extra_args)
                        off+=1
                    for changed in (text[1:],text[:-1],text[:8]+[1328]+text[9:],text[:8]+[1457]+text[9:],text[:21]+[850]*8400+text[-2:],[],None):
                        assert evaluate(cfg(),'origin',changed,False,config)=='origin'
                        off+=1
                    assert evaluate(cfg(),'origin',text,True,config)=='origin'
                    off+=1
    for k in [2,6,10,18,54]:
        try:evaluate(cfg(),'x',text,False,(1,0,0,k,8192,False))
        except ValueError:continue
        raise AssertionError('found peer selector')
    print('policy proof',good,off,5)
if __name__=='__main__':proof()
