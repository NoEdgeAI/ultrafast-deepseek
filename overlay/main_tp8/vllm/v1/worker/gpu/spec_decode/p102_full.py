"""Full-vocabulary TP8 DSpark proposal. One slice of raw logits per rank.
The target test keeps the exact same 8,192-token sector boundaries, and
a fallback sampler can request a dense, ordered cache on demand.
"""
import os,ctypes as ct,torch
from pathlib import Path
from vllm.triton_utils import triton,tl
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax
from vllm.distributed import get_tp_group

@triton.jit
def _noise(Logits,Slot,Temps,Seeds,Pos,Best,R,B:tl.constexpr,NUM:tl.constexpr,Tag=None,Delta=None,Original=None,Preceding=None):
    rr=tl.program_id(1)
    block=tl.program_id(0)
    col=block*B+tl.arange(0,B)
    k=(R+rr)*16160+col
    v=tl.load(Logits+rr*16160+col,mask=col<16160,other=-float('inf')).to(tl.float32)
    if Tag is not None:
        key=(tl.load(Original).to(tl.int64)-1)*1048576+tl.load(Preceding).to(tl.int64)
        if (tl.load(Tag)==key)&(key>=0):
            offset=tl.load(Delta+col,mask=col<16160,other=0.).to(tl.float32)
            v=(v+offset).to(tl.bfloat16).to(tl.float32)
            tl.store(Logits+col,v,mask=col<16160)
    slot=tl.load(Slot)
    seed=tl.load(Seeds+slot,mask=slot>=0,other=0)
    temp=tl.load(Temps+slot,mask=slot>=0,other=0.)
    step=tl.load(Pos)-1
    z,i=gumbel_noised_argmax(v,k,col<16160,seed,step,temp,
                          IS_DRAFTING=True,USE_FP64=False,APPLY_TEMPERATURE=True)
    tl.store(Best+rr*2*NUM+block,z)
    tl.store(Best+rr*2*NUM+NUM+block,((R+rr)*16160+block*B+i))

@triton.jit
def _resolve(Best,Out,Slot,N:tl.constexpr):
    i=tl.arange(0,8*N)
    k=(i//N)*(2*N)+i%N
    z=tl.load(Best+k)
    v,p=tl.max(z,0,return_indices=True)
    row=(p//N)*2*N+p%N
    tok=tl.load(Best+row+N).to(tl.int32)
    tl.store(Out,tl.where((tl.load(Slot)>=0)&(v>float('-inf')),tok,0))

_op=None
def kernel():
    global _op
    if _op is None:
        link=ct.CDLL(str(Path(__file__).with_name('libfull.so')))
        _op=link.score_dense
        _op.argtypes=[ct.c_void_p]*4+[ct.c_int]*3+[ct.c_void_p]
        _op.restype=ct.c_int
    return _op
def score(w,e,x,out,ctsize=128,lanes=8):
    assert w.dtype==x.dtype==e.dtype==out.dtype==torch.bfloat16
    assert w.shape==(x.numel(),256)and x.numel()==out.numel()and e.numel()==256
    assert x.is_contiguous()and out.is_contiguous()and e.is_contiguous()and w.is_contiguous()
    rc=kernel()(w.data_ptr(),e.data_ptr(),x.data_ptr(),out.data_ptr(),x.numel(),ctsize,lanes,
                torch.cuda.current_stream(x.device).cuda_stream)
    if rc:raise RuntimeError(f'dense Markov CUDA status {rc}')
def draw(logits,ids,temperature,seeds,pos,out,group=None,rank=0,block=512,bench=False,carry=None):
    n=16384//block
    parts=logits.numel()//16160
    tmp=logits.new_empty((parts,2,n),dtype=torch.float32)
    if carry is None:
        _noise[(n,parts)](logits,ids,temperature,seeds,pos,tmp,rank,block,n,num_warps=4)
    else:
        assert parts==1 and logits.dtype==torch.bfloat16
        _noise[(n,parts)](logits,ids,temperature,seeds,pos,tmp,rank,block,n,*carry,num_warps=4)
    if group is not None:tmp=group.all_gather(tmp,dim=0)
    elif bench:tmp=tmp.expand(8,-1,-1).contiguous()
    else:assert parts==8
    _resolve[(1,)](tmp,out,ids,n,num_warps=2)
    return out

class Full:
    def __init__(self,sp):
        self.group=get_tp_group()
        self.rank=self.group.rank_in_group
        self.s=self.rank*16160
        self.e=self.s+16160
        self.dev=sp.device
        from .p102_carry import Carry
        self.carry=Carry(self.dev)
        self.round_key=torch.zeros(1,dtype=torch.int32,device=self.dev)
        from .p102_guide import Guide
        self.guide=Guide(sp.device,self.group,sp.model.model.confidence_head.proj.weight)
        self.q=torch.zeros((7,16160),device=self.dev,dtype=torch.bfloat16)
        assert self.group.world_size==8 and sp.max_num_reqs==1 and sp.num_speculative_steps==7
        assert not sp.use_fp64_gumbel and sp.draft_logits is not None and sp.draft_logits.shape==(1,7,129280)
        assert sp.draft_logits.dtype in (torch.float32,torch.bfloat16)
    def forward(self,sp,head_hidden):
        hidden=head_hidden[sp.sample_indices[:7]]
        model=sp.model
        anchor=sp.input_buffers.input_ids[sp._anchor_idx[:1]]
        first=model.markov_embed(anchor)
        self.guide.record(hidden,first)
        scores=model.logits_processor(model.lm_head,model.model.norm(hidden),skip_gather=True)
        assert scores.shape==(7,16160)and scores.is_contiguous()and scores.dtype==torch.bfloat16
        w=model.model.markov_head.markov_w2.weight[self.s:self.e]
        from .p102_key import keys
        pos=keys(sp.sample_pos[:7],self.round_key,True)
        ix=sp.sample_idx_mapping[:7]
        embeds=[]
        prev=anchor
        mod=sp._p102_modifier
        if mod is not None:mod.begin(hidden)
        for i in range(7):
            x=first if i==0 else model.markov_embed(prev)
            if mod is not None:mod.modify(anchor,sp.draft_tokens,x,i)
            embeds.append(x)
            score(w,x,scores[i],self.q[i])
            prev=draw(self.q[i],ix[i:i+1],sp.temperature,sp.seeds,pos[i:i+1],
                      sp.draft_tokens[0,i:i+1],self.group,self.rank,
                      carry=(self.carry.tags[i:i+1],self.carry.values[i],sp.sample_pos[i:i+1],prev) if i else None)
        # Supply all entries consumed by rank r in the exact target verifier.
        # Other slices need not be reconstructed unless a generic sampler runs.
        cache=sp.draft_logits[0]
        cache[:,self.s:self.e].copy_(self.q)
        edge=self.group.all_gather(self.q[:,:1568].contiguous(),dim=0).view(8,7,1568)
        if self.rank<7:cache[:,self.e:self.e+1568].copy_(edge[self.rank+1])
        if sp.enable_adaptive_verification:
            conf=model.compute_confidence(hidden,torch.cat(embeds,dim=0))
            sp.draft_token_confidence_probs[0].copy_(conf.view(7))
    def all_logits(self,sp):
        z=self.group.all_gather(self.q,dim=1)
        return z.to(sp.draft_logits.dtype).view(1,7,129280)

