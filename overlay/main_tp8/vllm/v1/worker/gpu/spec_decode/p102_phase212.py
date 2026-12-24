"""Single-stream handoff to the existing KV insertion, only for verified
unstructured text decode. Context writes still use the post-sample slot map.
No path uses an unaccepted prefix, previous request, or host prompt."""
import torch
from vllm.v1.worker.gpu.spec_decode.p102_join212 import Exchange
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm import p102_observe as lab
log=init_logger('vllm.ds212')
def checked_shapes(net):
    main=net.main_proj
    if not (hasattr(main,'_short_fn')and hasattr(main,'_short_weight')and
            hasattr(main,'_short_scale')and len(net.layers)==3):return False
    for block in net.layers:
        link=block.attn.fused_wqa_wkv
        if (block.attn.q_lora_rank!=1280 or getattr(link,'_p102_split',0)!=16 or
            link.weight.shape!=(5120,1792)or link.weight_scale.shape!=(1792,160)
            or link.weight.dtype!=torch.float8_e4m3fn or link.weight_scale.dtype!=torch.uint8 or
            not link.weight.is_contiguous()or not link.weight_scale.is_contiguous()):return False
    return True
class Preparation:
    def __init__(self,net,group,device,style):
        from vllm.model_executor.kernels.linear.mxfp8.mxruntime import kernel
        if not checked_shapes(net):raise RuntimeError('unrecognized DSpark context shape')
        self.net=net;self.group=group;self.mm=kernel();self.dev=device
        self.exchange=Exchange(group,device,self.project,self.finalize,style)
        self.results={};self.runs=set()
    def project(self,x):
        p=self.net.main_proj
        y=x.new_empty((len(x),640))
        rc=p._short_fn(x.data_ptr(),0,p._short_weight.data_ptr(),p._short_scale.data_ptr(),
                   y.data_ptr(),len(x),640,165,torch.cuda.current_stream(self.dev).cuda_stream)
        if rc:raise RuntimeError(('draft context projection',rc))
        return y
    def compute(self,x,attn):
        p=attn.fused_wqa_wkv
        y=x.new_empty((len(x),512))
        rc=self.mm(x.data_ptr(),0,p.weight.data_ptr()+1280*5120,
                   p.weight_scale.data_ptr()+1280*160,y.data_ptr(),len(x),512,5120,16,1,
                   torch.cuda.current_stream(self.dev).cuda_stream)
        if rc:raise RuntimeError(('draft context KV',rc))
        return attn.kv_norm(y)
    def finalize(self,full,m):
        mid=self.net.main_norm(full)
        if mid.shape!=(m,5120)or mid.dtype!=torch.bfloat16 or not mid.is_contiguous():
            raise RuntimeError('unexpected draft context norm')
        return (mid,*(self.compute(mid,layer.attn)for layer in self.net.layers))
    def done(self,m):
        values=self.exchange.finish()
        if torch.cuda.is_current_stream_capturing():
            if m in self.results:raise RuntimeError('duplicate context capture')
            self.results[m]=values
        return values
    def qualify(self,cap):
        # Replays of the cap check all ranks while using the actual group.
        # Exercise a changing join and compare to the original two gathers.
        if set(self.results)!=set(range(4,9)):raise RuntimeError('incomplete context capture')
        with gpu_sync_allowed():
            g=torch.Generator(device=self.dev);g.manual_seed(812392)
            for m in range(4,9):
                for i in range(3):
                    cap.info[18].fill_(m)
                    x=self.exchange.source[:m]
                    x.normal_(generator=g)
                    if i==1:x[::2].zero_()
                    if i==2:x.mul_(.000126)
                    cap.handles[m][0].replay()
                    ref=self.finalize(self.group.all_gather(self.project(x),dim=1),m)
                    if any(not torch.equal(v.view(torch.int16),w.view(torch.int16))for v,w in zip(ref,self.results[m])):
                        raise RuntimeError(('draft projection rehearsal mismatch',m,i))
        log.info('p102 ctx212 qualified widths=5 rounds=15')
    def can_use(self,ib,m,aux,expected):
        if (lab.current is not None or lab.decode_path not in ('fast','audit','trace') or
            not 4<=m<=8 or ib.num_tokens!=m or ib.num_tokens_after_padding!=m or
            ib.num_reqs!=1 or ib.has_prefill or ib.has_structured_output_reqs or ib.num_draft_tokens!=m-1 or
            len(ib.req_ids)!=1 or not expected or ib.req_ids[0]!=expected or
            not isinstance(aux,(list,tuple))or len(aux)!=3):return False
        if not all(v.shape==(m,5120)and v.dtype==torch.bfloat16 and v.device==self.dev and
                   v.is_contiguous() and v.data_ptr()%16==0 for v in aux):return False
        return True
    def stage(self,ib,m,aux):
        if getattr(ib,'_ctx212',None)is not None:raise RuntimeError('context already prepared')
        torch.cat(aux,dim=1,out=self.exchange.source[:m])
        ib._ctx212=(self,m,tuple(aa.data_ptr()for aa in aux),torch.cuda.current_stream(self.dev).cuda_stream)
        if m not in self.runs:
            self.runs.add(m);log.info('p102 ctx212 activated m=%d',m)
def take(sp,ib,aux,dummy):
    handoff=getattr(ib,'_ctx212',None)
    if handoff is None:return
    ib._ctx212=None
    box,m,inputs,stream=handoff
    if (dummy or box.net is not sp.model.model or ib.num_tokens!=m or
        tuple(a.data_ptr()for a in aux)!=inputs or stream!=torch.cuda.current_stream(sp.device).cuda_stream):
        raise RuntimeError('invalid draft context handoff')
    values=box.results[m]
    if lab.decode_path=='audit':
        from vllm.v1.worker.gpu.spec_decode import p102_runtime as rt
        x=sp.model.combine_hidden_states(torch.cat(aux,dim=-1))
        prior=(x,*(t.attn.kv_norm(rt.context(t.attn,x))for t in box.net.layers))
        rt.audit('ctx212',torch.stack([(a.view(torch.int16)==b.view(torch.int16)).all()for a,b in zip(values,prior)]).all(),m)
    return values

