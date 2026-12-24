"""Retain additional fully computed, aligned response checkpoints.
These are only extra entries in the existing cache. Lookup, eviction,
hashing, multimodal guards and the finalized-token bound are unchanged."""
from pathlib import Path
import os,stat
choice285=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80/retention285.mode')
def allow285(q):
    if not getattr(q,'sampling_params',None) or getattr(q,'skip_reading_prefix_cache',True):return False
    if not 33792<=q.num_prompt_tokens<=1048576:return False
    from vllm.p102_modal19 import can_reuse
    if not can_reuse(q):return False
    opts=q.sampling_params.extra_args or {}
    if any(k in opts for k in ('p102_lab','p102_private21','p102_full_prefill','p102_bulk')):return False
    if getattr(q.sampling_params,'prompt_logprobs',None)is not None:return False
    return True
def read285(f):
    try:
        info=f.lstat()
        if (f.resolve()!=f or info.st_uid!=os.getuid()or info.st_nlink!=1 or info.st_mode&0o077
           or not stat.S_ISREG(info.st_mode)or not 0<info.st_size<=12):return 0
        s=f.read_text().strip()
        if s in ('128','256','512','1024','2048','4096'):return int(s)
    except (OSError,UnicodeError,RuntimeError,ValueError):pass
    return 0
def interval285(core,request,num):
    # Do not alter the fixed sparse schedule for the bulk of a prompt.
    orig=core.retention_interval
    if orig!=8192 or num<request.num_prompt_tokens-256:return orig
    cadence=getattr(request,'_local_retention285',None)
    if cadence is None:
        cadence=read285(choice285)if allow285(request)else 0
        try:request._local_retention285=cadence
        except AttributeError:return orig
    # All legacy segment boundaries stay reachable, with the same EAGLE
    # shift. The native scheduler still decides what is safe to register.
    if cadence and cadence%core.scheduler_block_size==0 and orig%cadence==0:return cadence
    return orig
