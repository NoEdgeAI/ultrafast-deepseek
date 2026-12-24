"""p102, isolated single-tenant lab. No diagnostics for untagged requests.
The external wrapper issues a short-lived capability only to synthetic replays.
Private activation and weight files never leave this host."""
import os,sys,re,time,json,math,logging,types,stat,traceback
from pathlib import Path
import torch
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
logger=logging.getLogger(__name__)
from vllm.v1.worker.gpu.spec_decode import p102_timing as timing
current=None
decode_path='stock'
horizon7=0
independent=False
prelude='off'
fast_host=0
bundle12=0
price12=0
price418=0
audit_counts={}
ordinary=False
eager_route=False
fast_mx=False
stable213=None
def add(req,params,slot,n,replay_ids=None):
    global current,ordinary,eager_route,fast_mx
    if current is not None:finish(current.req)
    extras=getattr(params,'extra_args',None) or {}
    global decode_path,audit_counts,horizon7,independent,prelude,fast_host
    global bundle12,price12,stable213
    stable213=None
    if (slot==0 and 22<=n<=4090 and extras.get('_p102_stable213')==n
        and extras.get('p102_order')in(1,3) and not extras.get('p102_lab')):
        stable213=[req,n,0]
    opts12=extras.get('p102_r12',0)
    bundle12=opts12&1
    price12=opts12>>1
    from vllm.p102_policy418 import selected as selected418
    global price418
    price418=selected418(extras) if price12==3 and extras.get('p102_draft_budget')=='marginal' else 0
    fast_host=extras.get("p102_fast_host",0)
    independent=False
    prelude=extras.get("p102_prelude","off")
    width=extras.get('p102_horizon')
    horizon7=width if type(width)==int and width in (4,5,6) else 0
    audit_counts={}
    mode=extras.get('p102_decode_path',os.getenv('P102_DECODE_DEFAULT','stock'))
    decode_path=mode if mode in ('fast','stock','vocab','proj','audit','trace') else 'stock'
    tag=extras.get('p102_lab')
    src=os.getenv('P102_DIAG_DIR')
    fast_mx=extras.get('p102_mx_prefill')==1
    if not src or not isinstance(tag,str) or not re.fullmatch(r'[a-f0-9]{32}',tag):return
    if extras.get('p102_private21')==1:
        from vllm.p102_consent21 import approved as local_permit
        allowed=local_permit(tag,params,n,replay_ids)
        if allowed is None:return
        path,flags=allowed
        fast_mx=True
        current=Experiment(path,flags,req,slot,n,params.temperature)
        ordinary=False;eager_route=False
        return
    root=Path(src)/tag
    try:
        q=root.stat()
        if q.st_uid!=os.getuid() or q.st_mode&0o077 or not stat.S_ISDIR(q.st_mode):return
        info=json.loads((root/'allow').read_text())
        if not isinstance(info,dict)or '_verified_history21'in info:return
    except (OSError,ValueError):return
    if (time.time()>info.get('until',0) or not 1<=n<=1048576 or
        not 0.<=float(params.temperature)<=1.5 or info.get('mode') not in
        ('profile','cut','routes','record','plain','blockstats','links','teach','probe19')):return
    if info['mode'] in ('record','blockstats')and params.temperature<.05:return
    if info['mode']=='teach':
        if info.get('synthetic')!=1:return
        dev_ok=(info.get('high19')==1 and 1<=n<4096 and
                info.get('contexts')==1 and abs(float(params.temperature)-1.)<1.e-6)
        if not dev_ok and abs(float(params.temperature)-.65)>.0001:return
    if info['mode']=='probe19':
        from vllm.p102_layer_probe import approved
        if not approved(info,params,n,replay_ids):return
    fast_mx=info.get('tile',False)
    current=Experiment(root,info,req,slot,n,params.temperature)
    if info['mode']=='probe19' and current.master:
        from vllm.p102_layer_probe import Layers
        current.layer_probe=Layers(current)
        current.layer_probe.original=list(replay_ids)
    ordinary=info['mode']=='record'
    eager_route=info['mode']=='routes'
def finish(req):
    global stable213
    if stable213 is not None and req==stable213[0]:
        if decode_path=='audit':audit_counts['stable213']=int(stable213[2])
        stable213=None
    if decode_path=='trace':timing.finish()
    if audit_counts:
        logger.info("p102 verified steps %s",audit_counts)
        audit_counts.clear()
    global current,ordinary,eager_route,fast_mx
    if current is None or current.req!=req:return
    t=current
    current=None;ordinary=False;eager_route=False
    fast_mx=os.getenv('P102_MX_ALWAYS')=='1'
    try:
        with gpu_sync_allowed():t.finish()
    except Exception:
        logger.exception('p102 measurement export failed')
class Experiment:
 def __init__(self,root,opts,req,slot,n,temp):
    from vllm.distributed import get_tensor_model_parallel_rank
    self.rank=get_tensor_model_parallel_rank()
    self.relay=None
    self.mode=opts['mode'];self.prompt=n;self.temperature=float(temp)
    self.slot=int(slot);self.req=req;self.root=root;self.steps=[]
    self.profile=self.mode in ('links','profile','cut')
    self.linked=self.mode=='links'and self.rank in (0,2)
    self.cut=self.mode=='cut' and self.rank==0
    self.master=self.rank==0
    self.watch=None;self.log=[];self.row=None;self.token_rows=0
    self.B=None;self.I=None;self.P=None;self.cuts=0;self.cut_rows=0
    self.opts=opts;self.clock=time.perf_counter()
    self.moeidx=-1;self.saved=False;self.routes=[];self.acts=[]
    self.bt=None;self.bad=0;self.candidates=None
    self.rec=self.master and self.mode in ('record','blockstats')
    self.decode=self.mode=='decode'
    self.iterations=0
    self.route=self.master and self.mode=='routes'
    self.cfg=dict(rank=self.rank,mode=self.mode,prompt=self.prompt,temp=self.temperature,tile=fast_mx)
    self.collector=None
    if self.master and self.mode=='teach':
        from vllm.v1.worker.gpu.spec_decode.p102_teacher import Collector
        self.collector=Collector(self)
    if self.rec:
        self.buf=torch.empty((10000,7,14),dtype=torch.float32,device='cuda')
        self.stat=torch.empty((10000,9),dtype=torch.float32,device='cuda')
        self.alpha=torch.tensor([.55,.7,.8,.9,1.,1.12,1.25,1.4,1.65],device='cuda')
        self.calib=torch.empty((10000,7,2,len(self.alpha)),device='cuda',dtype=torch.float32)
        self.ticks=[];self.nr=0;self.invalid=0
    if self.route:
        self.route_buf=torch.full((256,40,8,6),-1,dtype=torch.int32,device='cuda')
        self.weight_buf=torch.zeros((256,40,8,6),dtype=torch.float32,device='cuda')
        self.xs=torch.zeros((256,8,5120),dtype=torch.bfloat16,device='cuda')
        self.route_count=0;self.ri=-1
        self.prefill_moe=None
    if self.profile or self.decode:
        self.starttries=torch.cuda.memory_stats().get('num_alloc_retries',0)
    if self.cut:
        self.B=(root/'residual.bf16').open('xb',buffering=0)
        self.P=(root/'pre.f32').open('xb',buffering=0)
        self.I=(root/'prompt.i32').open('xb',buffering=0)
 def before(self,runner,ib):
    if self.mode=='probe19' and self.master:self.layer_probe.before(ib)
    if self.collector is not None:self.collector.before(runner,ib)
    n=int(ib.num_tokens)
    if self.decode:
        self.row=None
        if self.watch and ib.num_draft_tokens:
            if self.iterations<256:
                self.row=dict(times=[])
                self.mark(0);self.iterations+=1
            else:self.mark_stop()
    if self.profile:
        self.row=None
        if self.token_rows<self.prompt and n>16:
            self.row=dict(start=self.token_rows,n=n,t_host=time.perf_counter()-self.clock,
               reserve=torch.cuda.memory_reserved(),used=torch.cuda.memory_allocated(),
               tries=torch.cuda.memory_stats().get('num_alloc_retries',0)-self.starttries,times=[],links=[])
            self.steps.append(self.row)
            self.token_rows+=n
            self.mark(0)
        elif self.watch:
            self.mark_stop()
    if self.route:
        self.ri=-1
        if n==8 and self.route_count<len(self.route_buf):
            self.ri=self.route_count;self.route_count+=1
    if self.rec:
        self.candidates=None
        if n!=8 or ib.num_draft_tokens!=7 or ib.num_reqs!=1 or self.nr>=len(self.buf):
            if ib.num_draft_tokens:self.invalid+=1
            return
        rs=runner.speculator.draft_logits
        if rs is None or rs.shape[1]<7 or len(ib.logits_indices)!=8:
            self.invalid+=1;return
        tick=torch.cuda.Event(enable_timing=True);tick.record()
        self.ticks.append((tick,time.perf_counter()))
        # Fix the alternatives *before* the target forward. Only the proposal
        # input IDs and pre-temperature logits are visible here.
        sampled=ib.input_ids[ib.logits_indices][1:8].long()
        anchor=sampled.clamp(0,rs.shape[-1]-1)
        q=(rs[self.slot,:7].float()/runner.sampler.sampling_states.temperature.gpu[self.slot]).softmax(dim=-1)
        qt=q.gather(1,anchor[:,None]).squeeze(-1)
        qmask=q.scatter(1,anchor[:,None],-1.)
        scores,ids=qmask.topk(4,dim=1)
        self.candidates=(sampled,anchor,q,qt,scores,ids)
 def mark(self,stage):
    if self.row is None:return
    e=torch.cuda.Event(enable_timing=True);e.record()
    self.row['times'].append((stage,e))
    if self.watch:self.watch.marker(stage)
 def link_start(self,size,op):
    if self.row is None or not self.linked or size<131072:return None
    a=torch.cuda.Event(enable_timing=True)
    b=torch.cuda.Event(enable_timing=True)
    a.record()
    self.row['links'].append((size,op,a,b))
    return b
 def mark_stop(self):
    if self.watch:
        self.watch.marker(42)
        with gpu_sync_allowed():self.cfg['watch_off']=self.watch.finish()
        self.watch=None
 def boundary(self,y,residual,post,res,pre,ids,positions,num):
    if not self.cut or self.row is None or self.B is None:return
    from vllm.model_executor.kernels.mhc.tilelang import mhc_post_tilelang
    with gpu_sync_allowed():
        start=int(positions[0].item())
        last=int(positions[num-1].item())
        num=min(num,self.prompt-start)
        if start!=self.cut_rows or num<=0 or last-start+1!=num:
            self.cfg['cut_error']=[start,self.cut_rows,num,last];self.cut=False;return
        x=mhc_post_tilelang(y,residual,post,res)[:num]
        assert x.shape==(num,4,5120) and x.dtype==torch.bfloat16 and pre.numel()==len(y)*4
        if self.cuts==0:self.cfg['pre_meta']=[str(pre.dtype),list(pre.shape[1:])]
        x.contiguous().view(torch.uint16).cpu().numpy().tofile(self.B)
        pre[:num].float().contiguous().cpu().numpy().tofile(self.P)
        ids[:num].int().contiguous().cpu().numpy().tofile(self.I)
        self.cuts+=1
        self.cut_rows+=num
 def routing(self,idx,ids,w):
    self.moeidx=idx
    if self.route and idx==14 and len(ids)>=3000 and self.prefill_moe is None:
        self.prefill_moe=(ids.clone(),w.clone())
    if self.route and self.ri>=0 and 0<=idx<40 and ids.shape==(8,6):
        self.route_buf[self.ri,idx].copy_(ids)
        self.weight_buf[self.ri,idx].copy_(w)
 def marlin(self,module,x,w1,w2,activation):
    if not self.route or self.moeidx!=14 or w1.shape[0]!=384:return
    if self.prefill_moe is not None and len(self.prefill_moe)==2 and len(x)==len(self.prefill_moe[0]):
        self.prefill_moe+= (x.clone(),)
    if self.ri>=0 and x.shape==(8,5120):self.xs[self.ri].copy_(x)
    if self.saved or not self.opts.get('weights'):return
    params=dict(w1=w1,w2=w2,s1=module.w1_scale,s2=module.w2_scale)
    self.cfg['marlin']={k:[list(v.shape),str(v.dtype)]for k,v in params.items()}
    self.cfg['marlin'].update(activation=str(activation),config=str(module.activation_config),
           before=bool(module.router_weight_before_fc2_quant),quant_id=int(module.quant_type_id))
    with gpu_sync_allowed():
        torch.save({k:v.detach().cpu().contiguous()for k,v in params.items()},self.root/'expert14.pt')
    self.saved=True
 def verify(self,logits,drafts,out,num):
    if self.collector is not None:self.collector.verify(logits,drafts,out,num)
    if not self.rec or self.candidates is None or logits.shape[0]!=8:return
    sample,anchor,q,qt,scores,ids=self.candidates
    self.candidates=None
    actual=out.reshape(-1)[:8]
    accept=num[0].long()-1
    corr=actual[accept.clamp(0,7).view(1)].view(())
    ok=(sample>=0).all() & (sample==drafts[1:8]).all() & (((torch.arange(7,device=sample.device)>=accept)|(actual[:7]==sample)).all())
    p=logits[:7].float().softmax(dim=-1)
    pt=p.gather(1,anchor[:,None]).view(-1)
    residual=(p-q).clamp_min_(0.)
    residual_top=residual.gather(1,ids)/residual.sum(dim=-1,keepdim=True).clamp_min(1e-32)
    # Matched-prefix screening only. This never feeds logits back into sampling.
    values,ix=q.topk(1024,dim=-1,sorted=False)
    ts=p.gather(1,ix)
    scaled=values.unsqueeze(-1).pow(self.alpha)
    norm=scaled.sum(1)
    qa=scaled/norm[:,None,:]
    self.calib[self.nr,:,0,:].copy_(torch.minimum(qa,ts[:,:,None]).sum(1))
    self.calib[self.nr,:,1,:].copy_(qt[:,None].pow(self.alpha)/norm)
    hit=ids==corr
    self.buf[self.nr].copy_(torch.cat((pt[:,None],qt[:,None],scores,hit.float(),residual_top),1))
    mask=torch.arange(8,device=actual.device)<=accept
    self.stat[self.nr].copy_(torch.stack([accept.float(),ok.float(),
        ((actual==128822)&mask).any().float(),((actual==1)&mask).any().float(),
        (qt>0).all().float(),torch.isfinite(pt).all().float(),torch.isfinite(qt).all().float(),
        ((actual==128821)&mask).any().float(),(q.sum(dim=-1)-1.).abs().max()]))
    self.nr+=1
 def export_record(self):
    self.cfg.update(stored=self.nr,not_full=self.invalid,ticks=len(self.ticks))
    if not self.nr or self.nr!=len(self.ticks):return
    buf=self.buf[:self.nr].cpu().tolist()
    stats=self.stat[:self.nr].cpu().tolist()
    temp=self.calib[:self.nr].cpu()
    self.cfg['alpha']=self.alpha.cpu().tolist()
    self.cfg['overlap_min_q']=temp[:,:,0,:].mean(0).tolist()
    phase='think';pass_count=0
    with (self.root/'counts.jsonl').open('x')as f:
        for j,(step,a)in enumerate(zip(buf,stats)):
            old=phase
            if a[2]:phase='answer'
            if a[7]:phase='think'
            # Exclude the final request-truncated step and any invalid rows.
            if j==self.nr-1 or a[3] or not (a[1]and a[4]and a[5]and a[6]and 0<=a[0]<=7 and a[8]<.001):continue
            v=int(a[0])
            cc=[l+1 for l in range(4) if v<7 and step[v][6+l]]
            item=dict(phase=old if old==phase else 'mixed',accepted=v,correction=(cc[0]if cc else 0) if v<7 else None,
                ordinal=j,
                ms=self.ticks[j][0].elapsed_time(self.ticks[j+1][0]),
                host_ms=(self.ticks[j+1][1]-self.ticks[j][1])*1000,
                p=[min(1.,r[0])for r in step],q=[min(1.,r[1])for r in step],
                alt=[r[2:6]for r in step],residual=[r[10:14]for r in step],sync=temp[j].tolist())
            if item['ms']>0:
                print(json.dumps(item,allow_nan=False,separators=(',',':')),file=f)
                pass_count+=1
    self.cfg['exported']=pass_count
 def finish(self):
    if self.mode=='probe19' and self.master:self.layer_probe.finish()
    if self.collector is not None:self.collector.finish()
    if self.relay is not None:self.relay.finish()
    if self.decode:
        self.mark_stop()
        self.cfg['iterations']=self.iterations
    if self.profile:
        self.mark_stop()
        torch.cuda.synchronize()
        for fh in (self.B,self.I,self.P):
            if fh:fh.close()
        self.cfg.update(seen=self.token_rows,cut=self.cut_rows,cuts=self.cuts,
           retries=torch.cuda.memory_stats().get('num_alloc_retries',0)-self.starttries)
        with (self.root/f'blocks{self.rank}.jsonl').open('x')as f:
            for j,t in enumerate(self.steps):
                z=t['times']
                end=self.steps[j+1]['times'][0][1]if j+1<len(self.steps)else z[-1][1]
                ms={str(id):z[0][1].elapsed_time(e) for id,e in z}
                row={k:v for k,v in t.items() if k not in ('times','links')}
                if self.linked:
                    row['links']=[[size,op,z[0][1].elapsed_time(a),z[0][1].elapsed_time(b)]for size,op,a,b in t['links']]
                row.update(ms=ms,cycle=z[0][1].elapsed_time(end))
                print(json.dumps(row),file=f)
    if self.rec:self.export_record()
    if self.route:
        if self.opts.get('forecast84')==1 and self.opts.get('synthetic')==1:
            from vllm_sm80.distributed.p102_check84 import finish as _check84
            _check84(self)
        n=self.route_count
        self.cfg.update(rows=n)
        if self.prefill_moe is not None and len(self.prefill_moe)==3:
            ids,w,x=self.prefill_moe
            torch.save(dict(ids=ids.cpu(),weights=w.cpu(),xs=x.cpu()),self.root/'prefill14.pt')
            self.cfg['prefill_moe']=len(ids)
        if n:
            p=self.route_buf[:n].cpu()
            self.cfg['missing_by_layer']=(p<0).flatten(2).any(2).sum(0).tolist()
            torch.save(dict(ids=p,weights=self.weight_buf[:n].cpu(),
              xs=self.xs[:n].cpu()),self.root/'routes.pt')
    (self.root/f'rank{self.rank}.json').write_text(json.dumps(self.cfg,sort_keys=True))

def inspect191(name,x):
    if current is None or current.mode!='probe19' or not current.master:return
    from .p102_signals191 import observe
    observe(current,name,x)
