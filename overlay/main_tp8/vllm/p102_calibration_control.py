"""Statically selected host settings for the local one-request endpoint."""
from pathlib import Path
import os,json,re,stat,time,hashlib,functools
SLOT='_r18_internal_q21'
RESIDUAL='_r18_internal_aux23'
SHORT='_r18_internal_count23'
CHANNEL='_r18_internal_link22'
@functools.lru_cache(maxsize=1)
def registered():
    configuration=os.getenv('P102_Q21_REGISTER','[]')
    values=json.loads(configuration)
    if not isinstance(values,list)or len(values)>4:raise ValueError('invalid offline config')
    for x in values:
        if not (type(x)is dict and set(x)in ({'tag','sha'},{'tag','sha','norm','matrix'})and re.fullmatch('[a-zA-Z0-9]{2,48}',x['tag'])and re.fullmatch('[0-9a-f]{64}',x['sha'])):
            raise ValueError('invalid local registration')
    if any('matrix'in z for z in values):
        from vllm.p102_matrix_bank25 import slot25
        slot25(values)
    return values
from vllm.p102_stable_choice25 import evaluate
def assign(params,salt,token_ids,media):
    wide60=False
    if isinstance(token_ids,(list,tuple))and (media or len(token_ids)>8192):
        try:
            selector60=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/extended60.mode')
            st60=selector60.lstat()
            if (stat.S_ISREG(st60.st_mode)and not st60.st_mode&0o077 and selector60.resolve()==selector60 and
                st60.st_nlink==1 and st60.st_uid==os.getuid()and st60.st_size<=8):
                plan60=selector60.read_text().strip()
                wide60=(plan60=='default' or(plan60=='probe'and isinstance(salt,str)
                    and bool(re.fullmatch('verify60[.][a-f0-9]{32}',salt))))
        except (OSError,UnicodeError):
            pass
    if wide60:
        return evaluate(params,salt,token_ids,media,(1,0,0,1,1048576,True))
    return evaluate(params,salt,token_ids,media,(1, 0, 0, 1, 8192, False))
def get_slot(params):
    n=(getattr(params,'extra_args',None)or{}).get(SLOT,0)
    if type(n)is not int or not 0<=n<=len(registered()):raise ValueError('not in loaded calibration set')
    return n
def attach(runner):
    if not registered():return None
    from vllm.distributed import get_tp_group
    from vllm.p102_calibrated_21 import ProposalPatch
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    tp=get_tp_group()
    if tp.world_size!=8:raise RuntimeError('expected 8 workers')
    draft=runner.get_draft_model()
    if draft is None or not callable(getattr(draft,'_remap_dspark_name',None)):
        raise TypeError('missing dedicated DSpark implementation')
    directory=Path(os.environ['P102_Q21_DIRECTORY'])
    source=Path(os.environ['P102_Q21_SOURCE'])
    bank=[ProposalPatch(directory/(v.get('norm',v['tag'])+'-q'),v['sha'])for v in registered()]
    with gpu_sync_allowed():
        return Bank(draft,runner.model,tp.rank_in_group,bank,source)
class Bank:
    # Neither the target projections nor shared head are eligible.
    def __init__(self,draft,target,rank,bank,source):
        import torch
        from safetensors import safe_open
        if rank not in range(8)or not 1<=len(bank)<=4:raise RuntimeError('invalid layout')
        self.current=0;self.entries=[]
        avoid={v.untyped_storage().data_ptr()for v in target.parameters() if v.numel()}
        actual=dict(draft.named_parameters())
        index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
        names=sorted({k for patch in bank for k in patch.values})
        used=set()
        for name in names:
            with safe_open(str(source/index[name]),framework='pt',device='cpu')as h:
                original=h.get_tensor(name)
                values=[original]
                for patch in bank:
                    if name not in patch.values:values.append(original);continue
                    digest=hashlib.sha256(original.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                    if patch.meta['tensors'][name]['old']!=digest:raise RuntimeError('wrong source')
                    values.append(patch.values[name])
                key=draft._remap_dspark_name(name)
                if not key or not key.startswith(('model.layers.0.','model.layers.1.','model.layers.2.','model.norm.')):raise RuntimeError('outside auxiliary layers')
                param=actual[key]
                dst=param[:8] if name.endswith('.attn_sink')else param
                if name.endswith('.attn_sink'):values=[v[8*rank:8*rank+8]for v in values]
                address=param.untyped_storage().data_ptr()
                if address in avoid or address in used:raise RuntimeError('overlapping target storage')
                used.add(address)
                staged=[v.to(device=dst.device,dtype=dst.dtype,copy=True)for v in values]
                if not torch.equal(dst,staged[0]):raise RuntimeError('loading transforms do not match the checkpoint')
                self.entries.append((dst,staged))
        if any('matrix'in v for v in registered()):
            from vllm.p102_matrix_bank25 import attach25
            attach25(self,registered(),Path(os.environ['P102_Q21_DIRECTORY']),draft,actual,avoid,used,rank)
        self.size=len(bank)
        for i in range(1,self.size+1):
            if all(torch.equal(v[0],v[i])for _,v in self.entries):raise RuntimeError('no change')
    def switch(self,desired):
        if desired==self.current:return False
        if not 0<=desired<=self.size:raise RuntimeError('bad proposal profile')
        import torch
        with torch.inference_mode():
            if self.entries[0][0].is_cuda:torch.cuda.synchronize()
            try:
                for dst,states in self.entries:dst.copy_(states[desired])
                if not all(torch.equal(dst,states[desired])for dst,states in self.entries):
                    raise RuntimeError('calibration check failed')
            except BaseException:
                for dst,states in self.entries:dst.copy_(states[0])
                self.current=0
                raise
        self.current=desired
        return True
def switch(runner,params):
    bank=getattr(runner,'_r18_q21',None)
    requested=get_slot(params)
    if os.getenv('P102_NARROW23'):
        from vllm_sm80.distributed import p102_small23
        p102_small23.select(params)
    if os.getenv('P102_AFFINE23_SPEC'):
        from vllm.v1.worker.gpu.spec_decode import p102_conditional23
        p102_conditional23.select(params)
    line=(getattr(params,'extra_args',None)or{}).get(CHANNEL,0)
    if line and line&2 and os.getenv('P102_ISOLATED_PEER_CHECK')!='allocated-windows':raise RuntimeError('peer lane inactive')
    if getattr(runner,'_r18_qline',0)!=line:
        import logging
        logging.getLogger(__name__).info('p102 tested communication arm=%d',line)
        runner._r18_qline=line
    if bank is None:
        if requested:raise RuntimeError('DSpark calibration unavailable')
        return
    if bank.current!=requested:
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed
        with gpu_sync_allowed():
            bank.switch(requested)
        import logging
        logging.getLogger(__name__).info('p102 draft-only transition verified slot=%d',requested)

