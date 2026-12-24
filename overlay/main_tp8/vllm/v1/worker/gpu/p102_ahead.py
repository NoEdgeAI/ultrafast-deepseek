"""Overlap the unchanged page-table gather with a singleton draft. No
source addresses are frozen here: turn-specific UVA rings keep rotating.
The slot writes, model positions and dynamic verification width stay local
to their original compute step. Optional per-request controls.
"""
import torch
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
logger=init_logger(__name__)

def presubmit(r,p,reqs,prefill,n,drafts,idx):
    if (p not in (2,3)or r.max_num_reqs!=1 or r.pcp_manager is not None or
        r.dp_size!=1 or r.use_dcp or r.lora_config is not None or len(reqs)!=1
        or int(idx[0])!=0 or n!=8 or prefill or r.adaptive_verification is None
        or not drafts or len(drafts.get(reqs[0],()))!=7 or not r.block_tables.num_kv_cache_groups):
        return
    z=getattr(r,'_p102_map',None)
    if z is None:z=r._p102_map=torch.zeros(1,device=r.device,dtype=torch.int64)
    tables=r.block_tables.gather_block_tables(z,num_reqs_padded=1)
    r._p102_queued=(reqs[0],tables)
    if not hasattr(r,'_p102_queue_seen'):
        r._p102_queue_seen=True
        logger.info('p102: queued block-table fetch for a singleton')

def fetch(r,b):
    from vllm import p102_observe as obs
    queued=getattr(r,'_p102_queued',None)
    r._p102_queued=None
    def gather():
        return r.block_tables.gather_block_tables(b.idx_mapping,num_reqs_padded=b.num_reqs_after_padding)
    if (queued is None or b.num_reqs!=1 or b.num_reqs_after_padding!=1 or b.has_prefill
        or b.req_ids[0]!=queued[0]or b.idx_mapping_np[0]!=0):
        return gather()
    if obs.decode_path=='audit' and obs.audit_counts.get('tables',0)<16:
        current=[v.clone()for v in queued[1]]
        ref=gather()
        checks=torch.stack([(x==v).all()for x,v in zip(ref,current)])
        with gpu_sync_allowed():
            if not checks.all().item()or len(ref)!=len(current):
                logger.error('p102 audit discrepancy tables')
        obs.audit_counts['tables']=obs.audit_counts.get('tables',0)+1
        return ref
    return queued[1]

