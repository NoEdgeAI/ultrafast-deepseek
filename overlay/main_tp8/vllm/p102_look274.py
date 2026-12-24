"""Read exact full-vocabulary embeddings on the already installed replica.
The input gate is limited to a complete text-only CED transfer block."""
from pathlib import Path
import ctypes as c,functools,hashlib,os,torch
from vllm.logger import init_logger
log274=init_logger('vllm.p102_bulk274')
@functools.lru_cache(None)
def symbol274():
    p=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/index25/libembed274.so')
    if (not p.is_file()or p.resolve()!=p or p.stat().st_uid!=os.getuid()or p.stat().st_nlink!=1
        or p.stat().st_mode&0o022 or hashlib.sha256(p.read_bytes()).hexdigest()!='98027fe48f0135ae4a28d7ce3f9968aa805760309c9b5d0032f8b649d572afaf'):
        raise RuntimeError('p102 unverified bulk embedding')
    op=c.CDLL(str(p)).load_rows274
    op.argtypes=[c.c_void_p]*5+[c.c_int]*5+[c.c_void_p]
    op.restype=c.c_int
    return op
def lookup274(replica,ids,out,block=128):
    n=ids.numel()
    if not (ids.ndim==1 and 1<=n<=4096 and ids.is_contiguous()and ids.dtype in (torch.int32,torch.int64)
        and out.is_contiguous()and out.shape==(n,5120)and out.dtype==torch.bfloat16
        and ids.is_cuda and out.device==ids.device==replica.device
        and replica.hot.shape==(8192,5120)and replica.pinned.shape==(129280,5120)):
        raise RuntimeError('unexpected input in bulk embedding')
    rc=symbol274()(ids.data_ptr(),*replica.arguments,out.data_ptr(),n,8192,ids.element_size(),
                    block,1,torch.cuda.current_stream(ids.device).cuda_stream)
    if rc:raise RuntimeError('p102 bulk lookup error '+str(rc))
    return out
def read274(s,scheduled,b,state,replica):
    if (not state or not state.active or not state.text274 or not (state.flow273&2)
        or state.failed or state.step>=state.limit or scheduled or not b.has_prefill
        or b.num_tokens!=4090 or b.num_tokens!=b.num_tokens_after_padding
        or not s.supports_mm_inputs or s.prompt_embeds_state is not None or b.num_reqs!=1
        or b.num_reqs_after_padding!=1 or b.num_draft_tokens or b.idx_mapping_np[0]!=0
        or b.num_computed_tokens_np[0]!=4090*state.step or b.prefill_len_np[0]!=state.total274
        or getattr(s,'mm_pruner',None)is not None or s.encoder_runner.is_realtime):return
    out=s.encoder_runner.inputs_embeds[:4090]
    ids=b.input_ids[:4090]
    if state.flow273&4:
        # Shadow the real aggregate. Keep all eight ranks in the stock collective.
        return (lookup274(replica,ids,torch.empty_like(out)),)
    return lookup274(replica,ids,out)

