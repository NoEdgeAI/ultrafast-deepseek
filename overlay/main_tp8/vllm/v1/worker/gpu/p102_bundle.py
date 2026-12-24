"""Combine the exact three input kernels for one request on a validated CUDA graph.
The UVA count address rotates. Different addresses always have different graphs.
"""
import torch,os
from vllm import p102_native219 as _sig219
_SMALL30=os.environ.get("P102_BUNDLE_SHORT30")=="one"
from vllm import p102_observe as obs
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.logger import init_logger
log=init_logger(__name__)
class Bundle:
    def __init__(self,device):
        self.graphs={}
        self.stream=torch.cuda.Stream(device=device)
        self.pool=torch.cuda.graph_pool_handle()
        log.info("p102 layout219 available=%d",int(_sig219.metadata is not None))
        self.failed=False
        self.n=[0]*9
        self.replay=0
    def program(self,r,idx,m,core):
        bt=r.block_tables
        a=r.adaptive_verification
        buf=r.input_buffers
        st=r.req_states
        rotating=bt.num_blocks.gpu
        fixed=(bt.slot_mappings,bt.block_table_ptrs,bt.block_table_strides,bt.input_block_table_ptrs,
               bt.block_sizes_tensor,bt.kernel_block_sizes_tensor,bt.slot_mapping_policies_tensor,
               a.query_start_loc,a._cu_num_logits,a._batch_draft_capacity,a._num_non_draft_tokens,
               st.num_computed_tokens.gpu,st.last_sampled_tokens,st.prefill_len.gpu,st.draft_tokens,
               buf.positions,buf.is_padding,buf.seq_lens,buf.input_ids,idx.zero)
        pins=_sig219.pointers(*fixed)
        if pins is None:pins=tuple(t.data_ptr()for t in fixed)
        key=(m,rotating.data_ptr(),rotating.stride(0),id(bt),id(idx),pins)
        if key not in self.graphs:
            if len(self.graphs)>=84:
                self.failed=True;log.warning('p102 bundle excessive layouts');return
            stream=self.stream
            current=torch.cuda.current_stream()
            stream.wait_stream(current)
            def job():
                core()
                tables=bt.gather_block_tables(idx.zero[:1],num_reqs_padded=1)
                slots=bt.compute_slot_mappings(idx.zero[:1],a.query_start_loc,buf.positions[:m],num_tokens_padded=m)
                return tables,slots
            with torch.cuda.stream(stream):
                g=torch.cuda.CUDAGraph()
                g.capture_begin(pool=self.pool,capture_error_mode='thread_local')
                try:out=job()
                finally:g.capture_end()
            current.wait_stream(stream)
            self.graphs[key]=(g,out,fixed,rotating)
        g,out,_,_=self.graphs[key]
        g.replay()
        self.replay+=1
        if self.replay in (1,1024,16384):
            log.info('p102 bundle replay %d keys=%d',self.replay,len(self.graphs))
        return out
def drive(r,idx,m,core):
    if (obs.bundle12!=1 or obs.current is not None or obs.fast_host!=1 or obs.prelude not in ('check','fast')
        or getattr(r,'_p102_queued',None)is not None or getattr(r,'_bundle12_skip',False)
        or r.block_tables.num_kv_cache_groups==0 or idx.n[m]<6
        or not (2 if _SMALL30 else 4)<=m<=8 or torch.cuda.is_current_stream_capturing()):
        core()
        return
    state=getattr(r,'_bundle12',None)
    if state is None:state=r._bundle12=Bundle(r.device)
    if not state.failed:
        pair=state.program(r,idx,m,core)
        if pair is not None:
            r._bundle12_ready=(m,pair)
            return
    core()
def fetch(r,ib,orig):
    ready=r._bundle12_ready
    r._bundle12_ready=None
    if ready is None:return orig(ib)
    m,pair=ready;state=r._bundle12
    if ib.num_reqs!=1 or ib.num_tokens_after_padding!=m or ib.has_prefill:
        state.failed=True
        return orig(ib)
    if state.n[m]<12 or obs.prelude=='check'or obs.decode_path=='audit':
        prior=[x.clone()for x in (*pair[0],pair[1])]
        tables,slots=orig(ib)
        ref=(*tables,slots)
        assert len(ref)==len(prior)
        check=torch.stack([(x==y).all()for x,y in zip(prior,ref)])
        with gpu_sync_allowed():
            good=bool(check.all().item())
        if not good:
            state.failed=True
            log.error('p102 audit discrepancy bundle m=%s',m)
        state.n[m]+=1
        if m in (2,3) and state.n[m] in (1,12):
            log.info('p102 short bundle30 checked m=%d count=%d',m,state.n[m])
        if obs.decode_path=='audit':obs.audit_counts['bundle12']=obs.audit_counts.get('bundle12',0)+1
        return tables,slots
    return pair
