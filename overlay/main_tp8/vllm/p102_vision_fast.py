"""Secondary implementation of the same partitioned vision encoder.
Mode 3 is compare-only. Mode 4 is limited to registered, checked shapes.
Unknown or unverified shapes continue on the ordinary eight-GPU implementation.
The main model, image token sequence and accepted-prefix caches are unchanged.
"""
import os,sys,time,json,atexit,importlib.util,stat,collections,contextlib
from pathlib import Path
import torch
import torch.distributed as dist
from vllm.distributed import get_tp_group
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.logger import init_logger
from vllm import p102_vision_store
logger=init_logger(__name__)
mode=0
client=None
tried=0.
ready=collections.Counter()
blocked=set()
counts=collections.Counter()
from vllm import p102_ahead_visual24 as _ahead24
def close():
    global client
    _ahead24.stop()
    if client is not None:
        try:client.close()
        except Exception:pass
        client=None
atexit.register(close)
def select(req,encoder_cache=None):
    global mode
    opts=getattr(req.sampling_params,'extra_args',None)or{}
    v=opts.get('p102_vision19',0)
    mode=v if req.mm_features and type(v)is int and v in (3,4)and 'p102_lab'not in opts else 0
    if mode==4 and client is None and not _ahead24._disabled:
        try:
            if (get_tp_group().rank_in_group==0 and _ahead24.constraints(req)
                    and _ahead24.setting()and allowed()):
                worker_ready(False)
        except Exception as ex:
            close();ready.clear()
            logger.warning('p102 warm49 client unavailable %s',type(ex).__name__)
    _ahead24.admit(req,client,ready,blocked,allowed,mode,getattr(encoder_cache,"encoder_outputs",None))
def allowed():
    try:
        path=Path(os.environ['P102_VISUAL21_PLAN'])
        s=path.lstat()
        if not (stat.S_ISREG(s.st_mode)and s.st_uid==os.getuid()and not s.st_mode&0o077 and s.st_size<=8192):return set()
        rows=json.loads(path.read_text())
        if not isinstance(rows,list)or len(rows)>256:return set()
        return {(h,w)for h,w in rows if type(h)is type(w)is int and 0<h*w<=10000 and h>0}
    except (KeyError,TypeError,OSError,ValueError):return set()
def worker_ready(wait):
    global client,tried
    if client is None:
        if time.monotonic()-tried<60.:return False
        import subprocess
        d=Path(os.environ['P102_VISION_DIR'])
        try:
            state=json.loads(subprocess.check_output([sys.executable,str(d.parents[1]/'engine/roadmap/accelerator'),'status'],timeout=3))
            if not(state.get('ready')and not state.get('fault')and state['requested']==state['finished']):return False
        except Exception:return False
        tried=time.monotonic()
        import hashlib
        for name,signature in {'ipc343.py': '86ff1dbbf3afd2d80531d03337ca8e87239645fc2d842163aa25cfbf74889533', 'child343.py': 'f9cb7178c04d48f1e2fe39ecd48f421b73682f159c410465355832c78fc9f447'}.items():
            p=d/name
            if (not p.is_file()or p.resolve()!=p or p.stat().st_uid!=os.getuid()or p.stat().st_mode&0o022
                or hashlib.sha256(p.read_bytes()).hexdigest()!=signature):return False
        spec=importlib.util.spec_from_file_location('p102_ipc343',d/'ipc343.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        client=module.Client(d,2)
        ready.clear()
    return client.available(75. if wait else 0.)
def choose(master,shapes,patches,tp):
    decisions=[0]*len(shapes)
    proposed={}
    if master:
        try:
            registered=allowed()if mode==4 else set(shapes)
            if any(pair in registered and pair not in blocked for pair in shapes)and worker_ready(mode==3):
                offset=0
                for j,(h,w) in enumerate(shapes):
                    pair=(h,w)
                    if pair in registered and pair not in blocked:
                        x=patches[offset:offset+h*w].to(torch.bfloat16)
                        candidate=_ahead24.obtain(client,x,h,w)
                        if candidate is not None:
                            proposed[j]=candidate
                            decisions[j]=2 if mode==4 and ready[pair]>=2 else 1
                        else:
                            blocked.add(pair)
                            if mode==3:logger.info('p102 check21 unavailable h=%d w=%d',h,w)
                    offset+=h*w
                if offset!=len(patches):raise ValueError('wrong number of patches')
        except Exception as exc:
            close();ready.clear();proposed.clear();decisions=[0]*len(shapes)
            logger.warning('p102 optional encoder returned to native TP8, reason=%s',type(exc).__name__)
    flag=torch.tensor(decisions,dtype=torch.int32,device='cpu')
    dist.broadcast(flag,src=tp.ranks[0],group=tp.cpu_group)
    return flag.tolist(),proposed
def attempt(model,image_input):
    if not mode or not os.getenv('P102_VISION_DIR')or torch.cuda.is_current_stream_capturing():return None
    tp=get_tp_group()
    if tp.world_size!=8:return None
    master=tp.rank_in_group==0;device=model.image_start.device
    with gpu_sync_allowed():
        shapes=[tuple(map(int,x))for x in image_input.vit_grid.tolist()]
        if not shapes:return None
        patches=image_input.patches
        t=time.monotonic()
        decisions,alt=choose(master,shapes,patches,tp)
        if not any(decisions):return None
        native=p102_vision_store.active(model,device)if any(k!=2 for k in decisions)else contextlib.nullcontext()
        out=[];offset=0
        with native:
            for j,(h,w) in enumerate(shapes):
                policy=decisions[j]
                if policy!=2:
                    z=patches[offset:offset+h*w].to(model.aligner.w1.weight.dtype)
                    original=model._encode_image(z,h,w)
                offset+=h*w
                if policy==0:
                    out.append(original);continue
                n=((h+2)//3)*((w+2)//3)
                pending=alt[j]if master else torch.empty((n,5120),device='cpu',dtype=torch.bfloat16,pin_memory=True)
                from vllm.p102_fan58 import broadcast58
                broadcast58(pending,tp,policy==2 and mode==4)
                remote=pending.to(device=device,non_blocking=True)
                if policy==2:
                    out.append(remote);counts['fast']+=1;continue
                # Always use the original in a comparison, regardless of score.
                assert original.shape==remote.shape and original.dtype==remote.dtype==torch.bfloat16
                diff=int(torch.count_nonzero(original.view(torch.int16)!=remote.view(torch.int16)).item())
                summary=torch.tensor([diff],dtype=torch.int64,device='cpu')
                dist.all_reduce(summary,op=dist.ReduceOp.MAX,group=tp.cpu_group)
                total=int(summary.item());counts['check']+=1
                if total:
                    blocked.add((h,w));ready.pop((h,w),None)
                else:ready[h,w]+=1
                if master and mode==3:logger.info('p102 check21 h=%d w=%d words=%d mismatch=%d correct=%d',h,w,remote.numel(),total,ready[h,w])
                out.append(original)
        if master and mode==4 and counts['fast'] and (counts['fast']<=8 or counts['fast']%16==0):
            logger.info('p102 native21 assisted=%d verified=%d group=%d ms=%.2f',counts['fast'],counts['check'],len(shapes),1000*(time.monotonic()-t))
        return out

