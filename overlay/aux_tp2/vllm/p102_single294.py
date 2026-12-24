"""Fast preparation of unpadded, text-only causal SWA metadata.
No KV cache writes. Original builder for every nonconforming input."""
from pathlib import Path
import ctypes as c,hashlib,functools,torch,os
@functools.lru_cache(None)
def library():
    p=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/index25/libwindow294.so')
    if (p.resolve()!=p or not p.is_file()or p.stat().st_uid!=os.getuid()or
        p.stat().st_mode&0o022 or p.stat().st_nlink!=1 or
        hashlib.sha256(p.read_bytes()).hexdigest()!='fc9378e265720cac87a487f7c44be74c8f82dbcc8c7da95c0c8b19d6e689a2a0'):
        raise RuntimeError('SWA metadata integrity')
    f=c.CDLL(str(p)).swa294
    f.argtypes=[c.c_void_p]*9+[c.c_int]*5+[c.c_void_p];f.restype=c.c_int
    return f
def build294(b,u,cls):
    n=u.num_actual_tokens
    if (u.num_reqs!=1 or not 1024<=n<=4096 or u.causal is not True or
        u.dcp_local_seq_lens is not None or u.max_query_len!=n or
        u.mm_req_doc_ranges not in (None,{},{0:[]})or b.decode_threshold>=n):return
    q=u.query_start_loc;cpu=u.query_start_loc_cpu
    seq=u.seq_lens;top=u.seq_lens_cpu_upper_bound;tab=u.block_table_tensor;slots=u.slot_mapping
    width=b.window_size;size=b.block_size
    if (q.shape!=(2,)or q.dtype!=torch.int32 or cpu.device.type!='cpu'or cpu.dtype!=torch.int32 or
        cpu.shape!=(2,)or cpu.tolist()!=[0,n]or top is None or top.shape!=(1,)or top.device.type!='cpu'
        or type(width)!=int or not 1<=width<=4096 or type(size)!=int or not 1<=size<=4096 or
        not slots.is_cuda or slots.dtype not in (torch.int32,torch.int64)or slots.shape!=(n,)or
        seq.shape!=(1,)or seq.dtype!=torch.int32 or tab.dtype!=torch.int32 or tab.ndim!=2 or
        tab.shape[0]!=1 or not n<=int(top[0])<=min(1048576,size*tab.size(1))or tab.stride(1)!=1):
        return
    req=b.token_to_req_indices[:n];valid=b.is_valid_token[:n]
    idx=b.prefill_swa_indices[:n];length=b.prefill_swa_lens[:n]
    if (req.shape!=(n,)or valid.shape!=(n,)or idx.shape!=(n,1,width)or length.shape!=(n,)or
        valid.dtype!=torch.bool or req.dtype!=torch.int32 or length.dtype!=torch.int32 or idx.dtype!=torch.int32):
        return
    arrays=(slots,q,seq,tab,req,valid,idx,length)
    if any(t.device!=slots.device or not t.is_contiguous()for t in arrays):return
    previous=u._token_to_req_indices_cache
    if previous is not None and (previous.dtype!=req.dtype or previous.device!=req.device or previous.shape!=(n,)):return
    gather=seq.new_empty((1,))
    rc=library()(*(t.data_ptr()for t in arrays),gather.data_ptr(),n,width,size,tab.size(1),slots.element_size(),
          torch.cuda.current_stream(slots.device).cuda_stream)
    if rc:raise RuntimeError('SWA preparation '+str(rc))
    if previous is None:u._token_to_req_indices_cache=req
    else:req=previous
    return cls(block_table=tab,slot_mapping=slots,block_size=size,seq_lens=seq,query_start_loc=q,query_start_loc_cpu=cpu,
        is_valid_token=valid,token_to_req_indices=req,decode_swa_indices=b.decode_swa_indices[:0],
        decode_swa_lens=b.decode_swa_lens[:0],decode_swa_width=width,prefill_swa_indices=idx,
        prefill_swa_lens=length,mm_prefix_query_ranges=None,num_decodes=0,num_prefills=1,num_decode_tokens=0,
        num_prefill_tokens=n,max_decode_query_len=min(n,b.decode_threshold),prefill_seq_lens=seq,
        prefill_seq_lens_cpu=top,prefill_gather_lens=gather,prefill_query_lens_cpu=cpu[1:2].clone(),
        prefill_window_size=width,prefill_max_model_len=b.max_model_len,prefill_max_num_batched_tokens=b.max_num_batched_tokens)

