"""Per-request, single central decision for local TP8 benchmark control.
The API process serializes its choice with the request; workers never consult a file."""
import os
def decide(params,n):
    path=os.environ.get('P102_PREFILL_POLICY')
    if not path or n<32768 or params.prompt_logprobs is not None:return
    opts=getattr(params,'extra_args',None) or {}
    if 'p102_segments'in opts or opts.get('p102_full_prefill')==1:return
    try:
        with open(path,'rb')as fp:val=fp.read(32).strip()
    except OSError:return
    if val in (b'0g',b'2g',b'3g'):
        params.extra_args=opts={**opts,'p102_gate':1}
        val=val[:1]
    if val in (b'2',b'3'):
        params.extra_args={**opts,'p102_segments':int(val)}
