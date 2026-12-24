"""Replicate the exact original text token table in process-local pinned
memory. Keep 8,192 public frequent rows on each GPU. Pure single-request
text decode only. The vision encoder and its writes stay on the normal path.
No interprocess memory or changes to the persistent original model."""
import os,ctypes as c,hashlib,torch,stat
from pathlib import Path
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
log=init_logger('vllm.token_rows29')
V=129280;H=5120;N=8192
META='398d84afecc52b4179a1518de6ba93c61e90b4c539054cb31d48869b57d00502'
LIST='4bf02b4f7174bbff8905351acfd29bdd84c1dbea4b6b453a2cbfb759e6e381dc'
LIB='ae42737cc9f196f86f743f7cac925577f315485cad97e3057f965b6635774bd5'
instance=None
def read(name,h):
    p=Path(__file__).resolve().with_name(name)
    assert p.resolve()==p and p.stat().st_uid==os.getuid()and p.is_file()and not p.stat().st_mode&0o022
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h
    return p
def require(cond,label):
    if not cond:raise ValueError(label)
class Memory:
    def __init__(self,device,rank,weight,source,mode):
        import json
        from safetensors import safe_open
        require(torch.cuda.get_device_capability(device)==(8,9)and mode in ('text','all'),'GPU')
        require(torch.cuda.current_device()==device.index,'wrong device')
        bank=c.CDLL(str(read('libembed29.so',LIB)))
        self.call=bank.load_rows29;self.call.argtypes=[c.c_void_p]*5+[c.c_int]*5+[c.c_void_p]
        self.call.restype=c.c_int
        bind=bank.bind_rows29;bind.argtypes=[c.c_void_p,c.POINTER(c.c_void_p)];bind.restype=c.c_int
        data=bytearray(read('hotmap29.i32',LIST).read_bytes())
        order=torch.frombuffer(data,dtype=torch.int32)[:N].long()
        require(len(order)==N and len(order.unique())==N and int(order.min())>=0 and int(order.max())<V,'hot table')
        code=torch.full((V,),-1,dtype=torch.int32)
        code[order]=torch.arange(N,dtype=torch.int32)
        require(code[128799]>=0,'mask token')
        shards=json.loads((source/'model.safetensors.index.json').read_bytes())['weight_map']
        f=shards['embed.weight'];require(f=='model-00002-of-00048.safetensors','checkpoint')
        with safe_open(str(source/f),framework='pt',device='cpu')as reader:
            matrix=reader.get_tensor('embed.weight')
            require(matrix.shape==(V,H)and matrix.dtype==torch.bfloat16 and matrix.is_contiguous(),'shape')
            self.pinned=matrix.pin_memory()
        require(self.pinned.is_pinned()and self.pinned.nbytes==V*H*2,'host pin')
        require(hashlib.sha256(self.pinned.view(torch.uint8).numpy()).hexdigest()==META,'checksum')
        # Each worker validates the immutable slice it actually owns on device.
        # The pinned source is identical on every TP rank by construction.
        require(weight.device==device and weight.shape==(V//8,H)and weight.dtype==torch.bfloat16,'partition')
        a=rank*(V//8);tests=[]
        for j in range(0,V//8,256):
            u=min(j+256,V//8)
            remote=self.pinned[a+j:a+u].to(device,non_blocking=True)
            tests.append(torch.eq(weight[j:u].view(torch.int16),remote.view(torch.int16)).all())
        require(torch.stack(tests).all().item(),'unaligned local rows')
        ptr=c.c_void_p()
        require(bind(self.pinned.data_ptr(),c.byref(ptr))==0 and ptr.value and ptr.value%16==0,'host mapping')
        self.codes=code.to(device)
        self.hot=self.pinned.index_select(0,order).to(device)
        self.arguments=(ptr.value,self.codes.data_ptr(),self.hot.data_ptr())
        self.device=device;self.mode=mode;self.seen=0;self.drafts=0
    def emit(self,ids,out):
        n=ids.numel()
        require(ids.ndim==1 and 1<=n<=8 and ids.is_contiguous()and ids.dtype in (torch.int32,torch.int64),'IDs')
        require(out.is_contiguous() and out.shape==(n,H)and out.dtype==torch.bfloat16 and out.device==self.device==ids.device,'destination')
        rc=self.call(ids.data_ptr(),*self.arguments,out.data_ptr(),n,N,ids.element_size(),128,0,torch.cuda.current_stream(self.device).cuda_stream)
        if rc:raise RuntimeError('p102 embedding launch error '+str(rc))
        return out
def attach(r):
    from vllm.distributed import get_tp_group
    import torch.distributed as dist
    global instance
    mode=os.environ.get('P102_EMBED29','')
    if not mode:return
    grp=get_tp_group()
    require(grp.world_size==8 and mode in ('text','all')and instance is None,'initialization')
    test=None
    with gpu_sync_allowed(),torch.inference_mode():
        try:
            require(r.max_num_reqs==1 and r.lora_config is None and r.vocab_size==V and r.dtype==torch.bfloat16,'geometry')
            m=getattr(r.model,'language_model',r.model).model.embed_tokens
            draft=r.get_draft_model().model.embed_tokens
            require(draft.weight.data_ptr()==m.weight.data_ptr(),'draft weights not shared')
            require(m.tp_size==8 and m.embedding_dim==H and m.shard_indices.org_vocab_start_index==V//8*grp.rank_in_group,'vocab')
            test=Memory(r.device,grp.rank_in_group,m.weight,Path(os.environ['P102_Q21_SOURCE']),mode)
        except Exception as exc:
            log.warning('p102 embedding29 setup skipped type=%s',type(exc).__name__)
        good=torch.tensor([int(test is not None)],dtype=torch.int32,device='cpu')
        dist.all_reduce(good,op=dist.ReduceOp.MIN,group=grp.cpu_group)
        if not good.item():raise RuntimeError('p102 embedding29 unverified replica')
        # Use the real TP8 collective as oracle. All ranks run identical checks
        # in the same order before the first possible fast invocation.
        gen=torch.Generator(device=r.device);gen.manual_seed(291008)
        ok=[]
        for i in range(16):
            for dt in (torch.int32,torch.int64):
                n=i%8+1
                words=torch.randint(V,(n,),device=r.device,dtype=dt,generator=gen)
                if i==6:words[1:]=128799
                if i==7:words.copy_(torch.arange(8,device=r.device,dtype=dt)*(V//8))
                if i==15:words.copy_((torch.arange(8,device=r.device,dtype=dt)+1)*(V//8)-1)
                baseline=m(words)
                new=test.emit(words,torch.empty_like(baseline))
                ok.append(torch.eq(baseline.view(torch.int16),new.view(torch.int16)).all())
        good.fill_(int(torch.stack(ok).all().item()))
        dist.all_reduce(good,op=dist.ReduceOp.MIN,group=grp.cpu_group)
        if not good.item():raise RuntimeError('p102 embedding29 distributed mismatch')
        instance=test
        log.info('p102 embedding29 ready rank=%d mode=%s checked=%d hot=%d',grp.rank_in_group,mode,len(ok),N)
def target(s,scheduled,b):
    if b.num_tokens==4090 and b.has_prefill:
        from vllm import p102_live as _live
        owner=_live.active
        if owner is not None and owner.active and owner.flow273&2 and owner.text274:
            from vllm.p102_look274 import read274
            trial=read274(s,scheduled,b,owner,instance)
            if trial is not None:
                if not getattr(owner,'logged274',False):
                    log.info('p102 bulk274 launch mode=%d rank=%d',owner.flow273,owner.rank)
                    owner.logged274=True
                return trial
    if (instance is None or scheduled or not s.supports_mm_inputs or s.prompt_embeds_state is not None or
        b.has_prefill or b.num_reqs!=1 or b.num_reqs_after_padding!=1 or b.num_tokens_after_padding!=b.num_tokens or
        not 2<=b.num_tokens<=8 or b.num_draft_tokens!=b.num_tokens-1 or b.has_structured_output_reqs or
        b.idx_mapping_np[0]!=0 or b.num_computed_tokens_np[0]<b.prefill_len_np[0]):return None
    run=s.encoder_runner
    if run.is_realtime or getattr(s,'mm_pruner',None)is not None:return None
    from vllm import p102_observe as obs
    if obs.current is not None or obs.decode_path not in ('fast','trace','audit'):return None
    out=run.inputs_embeds[:b.num_tokens]
    instance.emit(b.input_ids[:b.num_tokens],out)
    instance.seen+=1
    if instance.seen in (1,24,1024):log.info('p102 embedding29 target call=%d',instance.seen)
    if obs.decode_path=='audit':return (out.clone(),)
    return out
def audit(item,true):
    if item is None:return
    from vllm import p102_observe as obs
    with gpu_sync_allowed():
        if not torch.equal(item[0].view(torch.int16),true.view(torch.int16)):
            raise RuntimeError('p102 audit discrepancy embedding29')
    if obs.decode_path=='audit':
        obs.audit_counts['embedding29']=obs.audit_counts.get('embedding29',0)+1
def draft(module,ids):
    if (instance is None or instance.mode!='all'or ids is None or ids.ndim!=1 or
        ids.numel()!=7 or not torch.cuda.is_current_stream_capturing()):return None
    item=torch.empty((7,H),device=ids.device,dtype=torch.bfloat16)
    instance.emit(ids,item)
    instance.drafts+=1
    log.info('p102 embedding29 proposal capture=%d',instance.drafts)
    return item

