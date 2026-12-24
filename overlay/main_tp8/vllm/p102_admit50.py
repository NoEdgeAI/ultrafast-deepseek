"""Central request selection. No filtering of vocabulary and no grammar
edits. A tagged tool request keeps its original schema and draft IDs."""
from pathlib import Path
import os,re,hashlib,stat,json
H='_r18_private_window50'
R='_r18_internal_stage116'
T='_r18_tool136'
JOIN='_p102_new_ctx212'
ORDER='_p102_stable213'
WINDOW='_p102_dense232'
PHOTO='_p102_local_image286'
from vllm.p102_policy418 import HINT,KEY,apply as apply418
MASKED=('_owner_planes518','_owner_address469','_owner_short463','_owner_suffix460','_owner_row454','_owner_address450','_internal_gap442','_owner_tool_prefix429','_p102_check421','_p102_incremental421',HINT,KEY,H,R,T,PHOTO,'_r18_internal_subset95',JOIN,ORDER,WINDOW)
FAMILIES=('serving','frames','length','tools','visiontools')
ROOT=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80')

def photos286():
    try:
        name=ROOT/'media286.mode'
        info=name.lstat()
        if (name.resolve()!=name or not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid()
            or info.st_nlink!=1 or info.st_mode&0o077 or not 1<=info.st_size<=12):return 0
        return {'shadow':1,'live':2}.get(name.read_text().strip(),0)
    except (OSError,RuntimeError,ValueError,UnicodeError):return 0

def allowed50(extra=''):
    family=extra or 'serving'
    if family not in FAMILIES and family not in ('mask','toolcap','gap','vparser','planes','toolcal'):return ''
    f=ROOT/(family+'530.mode')
    try:
        st=f.lstat()
        if (f.resolve()==f and stat.S_ISREG(st.st_mode)and st.st_uid==os.getuid()
            and st.st_nlink==1 and not st.st_mode&0o077 and 0<st.st_size<=8):
            return f.read_text().strip()
    except (OSError,UnicodeError):pass
    return ''
def shape136(u):
    if u is None:return False
    raw=getattr(u,'structural_tag',None)
    if type(raw)!=str or not raw or not raw.startswith('{'):return False
    if any(getattr(u,k,None)is not None for k in ('json','json_object','regex','choice','grammar','whitespace_pattern')):return False
    if getattr(u,'disable_any_whitespace',False) or getattr(u,'disable_additional_properties',False):return False
    return True
def apply136(params,x,ids):
    from vllm.p102_stable_choice25 import CONTROL,END
    from vllm.p102_effort416 import matches
    if not matches(ids,CONTROL,END):return False
    if any(k in x for k in ('p102_lab','p102_private21','p102_bulk','p102_full_prefill','p102_head_key')):return False
    if any(getattr(params,k,None)is not None for k in ('thinking_token_budget','prompt_logprobs','logprobs','logit_bias',
        'allowed_token_ids')):return False
    if (getattr(params,'temperature',None)!=1.0 or getattr(params,'top_p',None)!=1.0 or getattr(params,'top_k',-1)not in (-1,0)
        or getattr(params,'min_p',0.)!=0. or getattr(params,'frequency_penalty',0.)!=0.
        or getattr(params,'presence_penalty',0.)!=0. or getattr(params,'repetition_penalty',1.)!=1.
        or getattr(params,'bad_words',None)or len(getattr(params,'stop_token_ids',None)or())>10):return False
    if (x.get('p102_r11',2)!=2 or x.get('p102_draft_budget','marginal')!='marginal' or
        x.get('p102_proposal','full')!='full'or x.get('p102_carry')or x.get('p102_qhead21')
        or x.get('p102_round_key',1)!=1 or x.get('p102_prelude','fast')not in ('fast','check')
        or x.get('p102_decode_path','fast')not in ('fast','trace','audit')):return False
    return True
def decide50(params,salt,base,ids,media):
    if params is None:return salt
    from vllm.p102_stable_choice25 import SLOT,CHANNEL,SHORT,RESIDUAL
    x=getattr(params,'extra_args',None)or{}
    if any(k in x for k in MASKED):
        x={k:v for k,v in x.items()if k not in MASKED};params.extra_args=x
    if not isinstance(ids,(list,tuple))or not 22<=len(ids)<=1048576 or getattr(params,'n',1)!=1:return salt
    schema=getattr(params,'structured_outputs',None)
    tools=schema is not None
    if tools and not shape136(schema):return salt
    family=('visiontools'if media else 'tools')if tools else ('frames'if media else 'length'if len(ids)>8192 else 'serving')
    plan=allowed50(family)
    flags=None
    if plan=='probe'and isinstance(base,str):
        marker=re.fullmatch('stage530[.]([123]0|3[1-9]|16)[.][0-9a-f]{32}',base)
        if not marker and family in ('frames','length'):
            marker=re.fullmatch('verify60[.]cafe119([123]0)[0-9a-f]{23}',base)
        if marker:flags=marker[1]
    elif re.fullmatch('live[123]0',plan):flags=plan[4:]
    elif plan in ('live31','live36','live37')and family=='serving':flags=plan[4:]
    elif plan=='live36'and family=='tools':flags='36'
    elif plan=='live16'and family in ('visiontools','frames'):flags='16'
    if flags is None or (media and flags not in ('10','16')):return salt
    if (not apply136(params,x,ids) or (family=='serving' and x.get(SLOT)!=1)):return salt
    flag=int(flags[0])
    variant=int(flags[1])
    if variant:
        if family=='tools':
            if flags!='36':return salt
        elif family in ('visiontools','frames'):
            if flags!='16':return salt
        elif family!='serving' or flag!=3 or tools or media:return salt
    stable=variant in (2,3,4,5,8,9)
    if (variant>=2 and x.get('p102_order',0)!=0):return salt
    if stable and len(ids)>4090:return salt
    x=dict(x)
    if variant&1:x[JOIN]=1
    if variant>=6 and len(ids)<=7160:x[WINDOW]=1
    if stable:
        x[ORDER]=len(ids)
        x['p102_order']=1 if variant>=4 else 3
    if tools:
        # This permits the numerical kernels only. All seven proposal IDs
        # are required by the existing speculative grammar readback worker.
        # A visual draft is allowed to use cached metadata and aligned
        # scores. This must not turn on text-only embedding preparation.
        x[T]=3 if media and flag==1 else flag
        x['p102_limit15']=0
        x[CHANNEL]=1
    elif family!='serving':
        x.update({SLOT:1,CHANNEL:1,SHORT:0,RESIDUAL:0})
    if flag&1:x[H]=2 if media else 1
    if flag&2:x[R]=1
    if media and flag==1 and not x.get('p102_carry') and not x.get(R):
        stage=photos286()
        if stage:x[PHOTO]=stage
    from vllm.p102_effort416 import note
    from vllm.p102_stable_choice25 import CONTROL,END
    level416=note(ids,CONTROL,END,family,flags,x)
    salt=apply418(x,family,flags,level416,salt)
    from vllm.p102_hints450 import note as note450
    note450(x,family,flags,level416)
    from vllm.p102_hints469 import note as note469
    note469(x,family,flags,level416)
    from vllm.p102_rank452 import select as select452
    select452(x,family,level416,flags,HINT)
    if not media and level416==100 and 256<=len(ids)<=8192:
        from vllm.p102_short463 import mark as stamp463
        stamp463(x,level416,family,flags,ids)
    if len(ids)>=131072:
        from vllm.p102_front454 import prime as prime454
        prime454(x,family,level416,ids)
        if media and level416==100:
            from vllm.p102_late460 import select as after460
            after460(x,family,level416,ids)
    if media and level416==100 and len(ids)>=65536:
        from vllm.p102_gap442 import select as choose442
        salt=choose442(x,family,level416,ids,allowed50("gap"),salt)
    if (family=='visiontools' and media and tools and flags=='10' and level416==100 and x.get(T)==3
        and x.get('p102_limit15')==0 and not x.get('_owner_tool_prefix429') and not x.get('p102_carry')
        and x.get('p102_proposal','full')=='full' and x.get('p102_r11',2)==2 and x.get('p102_r12',7)==7):
        viz=allowed50('vparser')
        if viz in ('check','on'):
            x['_p102_incremental421']=1
            x['_p102_check421']=int(viz=='check')
            salt=hashlib.sha256(json.dumps(['image-parser451',viz,salt],separators=(',',':')).encode()).hexdigest()
    if family=='tools'and level416==100 and flags in ('30','36')and x.get(T)==3:
        method=allowed50('mask')
        if method in ('on','check'):
            x['_p102_incremental421']=1
            x['_p102_check421']=int(method=='check')
            method429=allowed50('toolcap')
            if method429 in ('shadow','trim','live') and not x.get('_r18_max_budget418'):
                x['_owner_tool_prefix429']={'shadow':1,'trim':2,'live':3}[method429]
                salt=hashlib.sha256(json.dumps(['tools429',method429,salt],separators=(',',':')).encode()).hexdigest()
            salt=hashlib.sha256(json.dumps(['identity421',method,salt],separators=(',',':')).encode()).hexdigest()
    # Pass a single trusted selection through the ordinary request broadcast.
    if (level416==100 and not x.get('_owner_tool_prefix429')and not x.get('p102_carry')
        and x.get('p102_r11',2)==2 and x.get('p102_r12',7)==7 and x.get('p102_round_key',1)==1
        and x.get('p102_proposal','full')=='full'and x.get('p102_draft_budget','marginal')=='marginal'
        and all(type(x[q])is int for q in ('p102_r11','p102_r12','p102_round_key')if q in x)
        and x.get('p102_decode_path','fast') in ('fast','trace','audit')
        and ((not media and family in ('serving','tools','length')and flags in ('30','36'))
        or (media and family in ('visiontools','frames')and flags in ('10','16')))):
        option518=allowed50('planes')
        if option518=='all' or (not media and option518=='text'):
            x['_owner_planes518']=1
            salt=hashlib.sha256(json.dumps(['planes518',salt],separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
    if (not media and family=='tools' and level416==100 and flags in ('30','36') and x.get(T)==3
        and x.get(SLOT,0)==0 and x.get(CHANNEL)==1 and x.get('p102_limit15')==0
        and not x.get('p102_carry') and not x.get('_owner_tool_prefix429') and not x.get('p102_qhead21')
        and x.get('p102_proposal','full')=='full' and x.get('p102_draft_budget','marginal')=='marginal'
        and x.get('p102_decode_path','fast') in ('fast','trace','audit') and x.get('p102_r11',2)==2
        and x.get('p102_round_key',1)==1 and x.get('p102_r12',7)==7
        and all(type(x[k])is int for k in ('p102_r11','p102_round_key','p102_r12')if k in x)
        and allowed50('toolcal')=='on'):
        x[SLOT]=1
        salt=hashlib.sha256(json.dumps(['r528-max-tools-q21',1,salt],separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
    params.extra_args=x
    return hashlib.sha256(json.dumps(['p102-path-530',family,flags,level416,salt],separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
def accept258(params,options,active,request,length,visual,tool):
    if (options.get(WINDOW)!=1 or active!=request or request is None or not 22<=length<=7160
        or options.get(H)!=(2 if visual else 1) or options.get('p102_lab')
        or options.get('p102_carry') or options.get('p102_order',0)!=0):return False
    if visual:
        if options.get(R) or options.get(JOIN):return False
    elif options.get(R)!=1:return False
    s=getattr(params,'structured_outputs',None)
    if s is not None:
        return bool(tool==3 and enabled136(params,options)==3 and not options.get(JOIN)
            and options.get('p102_limit15')==0 and options.get(T)==3)
    return not tool and not options.get(T)
def enabled136(params,extras):
    flag=extras.get(T,0)
    if type(flag)not in (int,)or flag not in (1,2,3):return 0
    if not shape136(getattr(params,'structured_outputs',None)):return 0
    if extras.get('p102_limit15',0)or extras.get('p102_carry',0):return 0
    return flag
def matches136(r,reqs,mask):
    state=getattr(r,'_p102_tool136',None)
    return bool(state and state[1]&mask and len(reqs)==1 and reqs[0]==state[0])
def mark136(r,ib):
    if ib.has_structured_output_reqs and not ib.has_prefill and matches136(r,ib.req_ids,3):
        ib._p102_tool136=r._p102_tool136[1]

