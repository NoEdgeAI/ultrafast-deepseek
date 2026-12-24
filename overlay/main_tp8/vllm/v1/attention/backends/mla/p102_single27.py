"""Verified single-request SWA metadata, excluding prefill and image ranges.
There is exactly one request index (0). Recompute all valid and slot fields
from device inputs each call. Reuse the original builder's fixed allocations.
"""
import ctypes as c,os,functools,hashlib
from pathlib import Path
import torch
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
SHA='1ed23ef053f2a298c9ae2b0e76d2a62e53600a8dc3490cce13ff9e37e931ed5a'
log=init_logger('vllm.single27')
_seen=set()
@functools.lru_cache(None)
def native():
    f=Path(__file__).resolve().with_name('libsingle27.so')
    if f.resolve()!=f or not f.is_file()or f.stat().st_uid!=os.getuid()or f.stat().st_mode&0o022 or hashlib.sha256(f.read_bytes()).hexdigest()!=SHA:
        raise RuntimeError('unexpected singleton metadata library')
    op=c.CDLL(str(f)).drive27;op.restype=c.c_int
    op.argtypes=[c.c_void_p]*8+[c.c_int]*7+[c.c_void_p]
    return op
def apply(owner,cm,n,width,cols,check):
    cu=cm.query_start_loc;seq=cm.seq_lens;slots=cm.slot_mapping;table=cm.block_table_tensor
    valid=owner.is_valid_token;length=owner.decode_swa_lens
    cached=getattr(cm,'_token_to_req_indices_cache',None)
    ids=owner.token_to_req_indices if cached is None else cached
    if (not 1<=n<=8 or not 0<owner.block_size<=1024 or owner.window_size!=128 or width not in (128,192)
        or cm.num_actual_tokens!=n or cols is None or (width==192 and not owner.is_dspark)
        or not 0<n<=length.numel()<=65536 or ids is None):return None
    # Queries can sit at different offsets and include padding. Only the
    # mapped CPU count has to cover the singleton's specified input.
    host=cm.query_start_loc_cpu
    if (host.device.type!='cpu'or host.numel()!=2 or int(host[-1])!=n
        or cu.shape!=(2,)or seq.shape!=(1,)or slots.shape!=(n,)or table.ndim!=2 or table.shape[0]!=1
        or not 1<=table.shape[1]<=1048576 or width!=cols.shape[-1]or cols.ndim!=3 or cols.shape[1]!=1
        or len(cols)<n or valid.ndim!=1 or ids.ndim!=1 or length.ndim!=1 or len(valid)<n or len(ids)<n
        or not seq.is_cuda or torch.cuda.get_device_capability(seq.device)!=(8,9)
        or valid.dtype!=torch.bool or slots.dtype not in (torch.int64,torch.int32)):return None
    tensors=(cu,seq,table,ids,cols,length)
    if any(t.dtype!=torch.int32 for t in tensors)or any(t.device!=seq.device or not t.is_contiguous()
            or t.data_ptr()%t.element_size()for t in (*tensors,valid,slots)):return None
    from vllm import p102_observe as obs
    if obs.current is not None or obs.decode_path not in ('fast','trace','audit'):return None
    k=obs.horizon7 if n>=7 and width==192 and obs.horizon7 in (4,5,6)else 0
    if width==192 and n not in (7,8):return None
    # Pointers are read only for this call. No tensor from a prior batch
    # or a temporary projected activation is retained between steps.
    if cached is None:cm._token_to_req_indices_cache=ids[:n]
    rc=native()(cu.data_ptr(),seq.data_ptr(),table.data_ptr(),slots.data_ptr(),
                ids.data_ptr()if cached is None else None,valid.data_ptr(),cols.data_ptr(),length.data_ptr(),
                n,len(length),owner.block_size,table.shape[1],k,width,slots.element_size(),
                torch.cuda.current_stream(seq.device).cuda_stream)
    if rc:raise RuntimeError('SWA27 return '+str(rc))
    key=(width,n,k)
    if key not in _seen:
        _seen.add(key)
        log.info('p102 SWA27 singleton width=%d rows=%d mask=%d',width,n,k)
    evidence=None
    if check and obs.decode_path=='audit'and not torch.cuda.is_current_stream_capturing():
        count=obs.audit_counts.get('swa27_'+str(width),0)
        if count<36:
            evidence=tuple(t.clone()for t in (ids[:n],valid[:n],cols[:n],length))
            cm._token_to_req_indices_cache=cached
    return ids[:n],valid[:n],cols,evidence
def compare(proof,ids,valid,indices,length,n,width):
    from vllm import p102_observe as obs
    current=(ids[:n],valid[:n],indices[:n],length)
    ok=torch.stack([(a==b).all()for a,b in zip(proof,current)])
    with gpu_sync_allowed():
        if not ok.all().item():
            log.error('p102 audit discrepancy singleton metadata')
            raise RuntimeError('SWA27 verification failed')
    name='swa27_'+str(width)
    obs.audit_counts[name]=obs.audit_counts.get(name,0)+1
def try_group(owner,cm,n,mm,noncausal):
    flag=os.getenv('P102_SWA27','')
    if (flag not in ('draft','all','target')or mm is not None or
        (noncausal and flag=='target')or (not noncausal and flag=='draft')):return None
    width=owner.noncausal_index_width if noncausal else owner.window_size
    columns=owner.decode_swa_indices_noncausal if noncausal else owner.decode_swa_indices
    return apply(owner,cm,n,width,columns,True)

