"""Resolve a local choice once in the engine process, before broadcasting
the sampling params to all workers. No policy changes inside a request.
"""
import os,json,stat
from pathlib import Path
from vllm.sampling_params import RepetitionDetectionParams

def configure(params):
    if params is None:return
    file=os.getenv('P102_REQUEST_MODE')
    if not file:return
    mode={}
    try:
        f=Path(file)
        s=f.lstat()
        if s.st_uid==os.getuid()and not s.st_mode&0o077 and stat.S_ISREG(s.st_mode)and s.st_size<1024:
            a=json.loads(f.read_text())
            if isinstance(a,dict):mode=a
    except (OSError,ValueError):pass
    extras=dict(params.extra_args or {})
    if 'p102_proposal' not in extras:
        selection=mode.get('draft','native')
        extras['p102_proposal']='full' if selection=='full' else 'native'
    if 'p102_draft_budget' not in extras:
        setting=mode.get('budget')
        if setting in ('current','marginal','tight','fresh','prior','freshwide','freshlite','freshdirect','auto','k3','empirical','dense','band','trim','bounded','k4','k5','k6','k7'):
            extras['p102_draft_budget']=setting
    width=extras.get('p102_horizon',mode.get('horizon',0))
    if type(width)!=int or width not in (4,5,6):width=0
    extras['p102_horizon']=width if extras['p102_proposal']=='full' and params.temperature>0 else 0
    style=extras.get('p102_prelude',mode.get('prelude','off'))
    extras['p102_prelude']=style if style in ('check','fast') else 'off'
    c=extras.get('p102_carry',mode.get('carry',0))
    extras['p102_carry']=int(type(c)==int and c==1)
    order=extras.get('p102_order',mode.get('order',0))
    extras['p102_order']=order if type(order)==int and 0<=order<=4 else 0
    percent=extras.get('p102_small_hit',mode.get('small_hit',0))
    extras['p102_small_hit']=percent if type(percent)==int and 0<=percent<=5 else 0
    fast=extras.get('p102_fast_host',mode.get('fast_host',0))
    extras['p102_fast_host']=fast if type(fast)==int and 0<=fast<=3 else 0
    key=extras.get('p102_round_key',mode.get('round_key',0))
    extras['p102_round_key']=int(type(key)==int and key==1 and extras['p102_proposal']=='full' and params.temperature>0)
    if extras.get('p102_repetition',0)==1 and params.repetition_detection is None:
        params.repetition_detection=RepetitionDetectionParams(
            max_pattern_size=1,min_pattern_size=1,min_count=256)
    r11=extras.get('p102_r11',mode.get('r11',0))
    extras['p102_r11']=r11 if type(r11)==int and r11 in (1,2,3) else 0
    control=extras.get('p102_r12',mode.get('r12',0))
    extras['p102_r12']=control if type(control)==int and 0<=control<=7 else 0
    cap15=extras.get('p102_limit15',mode.get('limit15',0))
    extras['p102_limit15']=int(type(cap15)==int and cap15==1)
    look=extras.get('p102_look16',mode.get('look16',0))
    extras['p102_look16']=look if type(look)==int and 0<=look<=15 else 0
    read17=extras.get('p102_read17',mode.get('read17',0))
    extras['p102_read17']=int(type(read17)==int and read17==1)
    history=extras.get('p102_history18',mode.get('history18',0))
    extras['p102_history18']=int(type(history)==int and history==1)
    requested=extras.get('p102_qhead21')
    if requested is None:
        config=os.getenv('P102_PROPOSAL21')
        requested=0
        if config:
            try:
                file=Path(config)
                st=file.lstat()
                if st.st_uid==os.getuid() and not st.st_mode&0o077 and stat.S_ISREG(st.st_mode) and st.st_size<=4:
                    requested=int(file.read_bytes().strip()==b'1')
            except OSError:pass
    extras['p102_qhead21']=int(type(requested)==int and requested==1)
    params.extra_args=extras

