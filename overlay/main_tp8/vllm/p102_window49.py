"""One optional generation-only graph. The host upper bound is valid even
for rejected speculative rows. No changes to prefill or non-singleton calls.
The original full-context graph remains available under the same descriptor."""
import contextlib,contextvars
import torch
from vllm.logger import init_logger
_log49=init_logger('vllm.window49')
_state49=contextvars.ContextVar('index_window49',default=None)
LIM49=1048576
_dense_state232=contextvars.ContextVar('dense_state232',default=None)
_seen232=set()
def fits232(b,m):
    return (getattr(b,'_p102_dense232',False) is True
       and (not b.has_structured_output_reqs or getattr(b,'_p102_tool136',0)==3)
       and 22<=int(b.prefill_len_np[0])<=7160 and int(b.seq_lens_cpu_upper_bound[0])<=7168)
def admission49(b,m):
    # CPU-only. No synchronization with device arrays or per-rank files.
    if (b is None or not 4<=m<=8 or b.num_reqs!=1 or b.num_reqs_after_padding!=1 or
          b.num_tokens!=m or b.num_tokens_after_padding!=m or b.has_prefill or
          (b.has_structured_output_reqs and not getattr(b,"_p102_tool136",0)&1)or b.prompt_lens is not None or
          b.num_draft_tokens!=m-1 or b.dcp_local_seq_lens is not None):
        return False
    u=b.seq_lens_cpu_upper_bound
    if u is None or not u.device.type=='cpu' or u.shape!=(1,) or u.dtype!=torch.int32:return False
    start=int(b.num_computed_tokens_np[0]);limit=int(u[0]);length=int(b.prefill_len_np[0])
    return (0<length<=start and start+m<=limit<=LIM49 and limit==start+8 and int(b.num_scheduled_tokens[0])==8 and
       not bool(b.is_prefilling_np[0]) and int(b.num_computed_prefill_tokens_np[0])==length)
def capable49(manager,d):
    return (manager.is_first_pp_rank and manager.is_last_pp_rank and manager.use_aux_hidden_state_outputs
        and manager.max_num_reqs==1 and manager.dp_size==1 and manager.tp_size==8 and d.num_active_loras==0 and
        d.num_reqs in (None,1) and 4<=d.num_tokens<=8)
@contextlib.contextmanager
def adding49(desc,dense232=False):
    record=[]
    from vllm import p102_exec119 as branch
    branch.opened()
    handle=_state49.set(record)
    rows=[]if dense232 else None
    aux=_dense_state232.set(rows)
    try:
        yield
    finally:
        _dense_state232.reset(aux)
        _state49.reset(handle)
    m=desc.num_tokens
    branch.closed(m)
    if dense232:
        if (len(rows)!=8 or sum(a[1]for a in rows)!=1 or sum(a[2]for a in rows)!=5 or
            any(a[0]!=m for a in rows)):
            raise RuntimeError('incomplete dense graph index coverage '+str(rows))
        _log49.info('p102 dense232 captured rows=%d calls=%d',m,len(rows))
    producers=[layer for layer,k,code in record if k==m and code==1]
    expected=tuple((layer,m,phase)for layer in producers for phase in (1,2,3))
    if len(producers)!=37 or set(producers)!=set(range(40))-{0,1,14} or tuple(record)!=expected:
        raise RuntimeError('forecast graph dependencies are incomplete')
    _log49.info('p102 hint83 captured rows=%d layers=%d',m,len(producers))
_seen49=set()
def choose49(self,desc,ib):
    if desc not in self._p102_short49 or not admission49(ib,desc.num_tokens):return False
    if desc in self._dense232 and fits232(ib,desc.num_tokens):
        if desc.num_tokens not in _seen232:
            _log49.info('p102 dense232 dispatch rows=%d',desc.num_tokens)
            _seen232.add(desc.num_tokens)
        return 2
    if desc.num_tokens not in _seen49:
        _log49.info('p102 hint83 dispatch rows=%d',desc.num_tokens)
        _seen49.add(desc.num_tokens)
    return True
def step49(meta,dec,pq,ps,weights,cache,seq,top,blocks,is_src,tmp,k):
    r=_dense_state232.get()
    if r is None:return False
    m=pq.size(0)*pq.size(1)
    if (not torch.cuda.is_current_stream_capturing()or dec.requires_padding or
        not 4<=m<=8 or meta.num_prefills!=0 or meta.num_decode_tokens!=m or k!=512 or
        blocks is not None and blocks.shape!=(m,2048)or is_src and blocks is None):
        raise RuntimeError('unsupported short context capture')
    import vllm.p102_keys48 as impl
    # The 2048 * 8 candidate region covers the whole compressed history
    # within this capture. Every source and consumer directly sees the
    # same full set of valid positions. The next general graph rebuilds the
    # source map before reading it.
    q=pq.flatten(0,1)
    s=ps.flatten(0,1)
    if tmp.numel()<m*8192:raise ValueError('short index workspace too small')
    target=tmp[:m*8192].view(m,8192)
    pages=dec.block_table[:pq.shape[0]]
    impl.run(q,s,cache,weights,pages,seq,target,top,2,128)
    r.append((m,bool(is_src),blocks is not None))
    return True
