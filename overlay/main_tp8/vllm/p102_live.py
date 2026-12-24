"""Single-request live dispatcher. No diagnostic capability or trace for user requests."""
from __future__ import annotations
import os,time,re,stat,json,hashlib,logging,ctypes,struct
from pathlib import Path
import torch
import torch.distributed as dist
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm import p102_flow273 as flowt
from vllm.p102_vote313 import use313
log=logging.getLogger(__name__)
active=None
def settings():
    s=os.getenv('P102_STAGE_DIR')
    return Path(s) if s else None
def same_user(p):
    t=p.stat()
    return (t.st_uid==os.geteuid() and not t.st_mode & 0o077 and not p.is_symlink())
def signature(req):
    return hashlib.sha256(req.encode('utf-8')).hexdigest()
def atomic(folder,name,data):
    p=folder/(name+'.tmp')
    with p.open('w')as h:
        os.fchmod(h.fileno(),0o600)
        h.write(data)
    os.replace(p,folder/name)
def select(root,n,opt,pure=False,total=None,head=None):
    """Read only the service owner's local state, before the first transfer."""
    from vllm.models.deepseek_v4_1.nvidia.p102_interlink import Clock
    if not root or not root.is_dir()or not same_user(root):return
    conf=root/'selected.json'
    if not conf.is_file() or not same_user(conf) or (root/'disabled').exists():return
    m=json.loads(conf.read_text())
    label=m['peer']
    if not (isinstance(label,str)and re.fullmatch('[a-zA-Z0-9]{1,36}',label)):return
    if m.get('version')!=1 or m.get('mode')not in ('manual','auto'):return
    if not opt:
        limit=cutoff306(int(m.get('threshold',229376)),n,pure,total,head,flowt.root273)
        if m['mode']!='auto' or n<limit:return
    d=Path('/dev/shm')/f'cache-encoder-{os.getuid()}-{label}'
    if not same_user(d):return
    pid=int(m['pid'])
    if pid<=1 or not (Path('/proc')/str(pid)).is_dir():return
    os.kill(pid,0)
    if not (Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[-1].split()[19]==str(m['start'])):return
    c=Clock(d)
    try:
        if c.get(63)or c.get(62)or c.get(36)!=1 or c.get(41)!=c.get(44)or c.get(0)!=c.get(1):return
        epoch=c.get(41)+1
        if epoch>m.get('rounds',2**48):return
        return dict(folder=str(d),epoch=epoch,base=c.get(0),wide305=(c.get(35)==302),group315=(c.get(7)==315),lane333=(c.get(6)==333),ffn342=(c.get(39)==342 and c.get(47)==341))
    finally:c.close()
def consent(ok,group):
    ans=torch.tensor([int(ok)],dtype=torch.int32,device='cpu')
    dist.all_reduce(ans,op=dist.ReduceOp.MIN,group=group)
    return bool(ans.item())
def envelope(value,group):
    box=[value]
    dist.broadcast_object_list(box,src=0,group=group,device=torch.device('cpu'))
    return box[0]
def offer(req,params,ids,prompt,hit,lead_end=None,pure273=False,full273=None):
    global active
    if active is not None:
        active.finish()
        active=None
    if (prompt<32768 or hit or params is None or ids is None or len(ids)!=prompt or params.prompt_logprobs is not None
        or not os.getenv('P102_STAGE_DIR')):return
    extra=getattr(params,'extra_args',None)or {}
    if (extra.get('p102_aux')==0 or extra.get('p102_full_prefill')==1 or 'p102_lab'in extra
        or extra.get('p102_segments',2)!=2):return
    from vllm.distributed import get_tp_group
    group=get_tp_group().cpu_group
    rank=dist.get_rank(group)
    if dist.get_world_size(group)!=8:return
    root=settings()
    meta=None
    if rank==0:
        try:meta=select(root,prompt,extra.get('p102_aux')==1,pure273,full273,lead_end)
        except (OSError,ValueError,RuntimeError,KeyError,TypeError,IndexError):pass
        if meta is not None:
            total=full273 if type(full273)is int and prompt<=full273<=1048576 else prompt
            meta['total274']=total
            flowt.include273(meta,extra,total,pure273 and lead_end is None and total==full273)
            # Neither the caller nor the admission flag is enough. Recheck
            # the already-established boundary and host state on rank zero.
            if not pure273 and total>prompt:
                from vllm.p102_lead338 import admit as _pre338
                _pre338(meta,extra,ids,prompt,total,lead_end)
            if (pure273 and lead_end is None and meta.get('text274') and
                meta.get('depth305')==12 and meta.get('extra334')==2 and meta.get('front320')):
                path=flowt.root273/'pair530.mode'
                try:
                    if flowt.safe273(path):
                        rule=path.read_text().strip()
                        if rule in ('probe4096','probe5120','live4096','live5120'):
                            if rule.startswith('live') or meta.get('trace273'):
                                meta['chunk350']=int(rule[-4:])*1024
                except (ValueError,OSError,RuntimeError,UnicodeError):
                    pass
                from vllm_sm80.distributed import p102_rows380
                try:
                    p102_rows380.select(meta,flowt.root273/'rows530.mode',flowt.safe273)
                except (OSError,ValueError,UnicodeError):
                    pass
            from vllm import p102_front454 as choose454
            choose454.mark(meta,extra,pure273,lead_end,prompt,total)
    with gpu_sync_allowed():
        chosen=envelope(meta,group)
        if not chosen:return
        from vllm import p102_front454 as chosen454
        chosen454.configure(chosen,group,consent)
        state=Handoff(rank,group,req,prompt,chosen,root)
        chosen454.begin(state,chosen)
        if lead_end is not None:
            if not 65536<=lead_end<prompt:return
            state.limit=min(state.limit,(lead_end-16384)//4090)
        if chosen.get('first338')is not None:
            stop338=chosen['first338']
            if (state.limit*4090+16384>stop338 or state.limit<1 or state.depth305!=12
                or state.phase334 or state.failed or not state.mixed328):return
        if state.begin(ids):
            if chosen.get('first338')is not None:
                log.info('p102 initial338 rank=%d depth=%d blocks=%d',rank,state.depth305,state.limit)
            active=state
            flowt.start273(chosen.get('trace273'),rank)
            if state.flow273:
                log.info("flow275 accepted mode=%d rank=%d",state.flow273,rank)
def finish(req):
    global active
    if active is not None and active.key==req:
        with gpu_sync_allowed():active.finish()
        active=None
class Handoff:
 def __init__(self,rank,group,req,n,info,root):
    self.rank=rank;self.group=group;self.key=req;self.prompt=n;self.root=root
    self.folder=Path(info['folder']);self.epoch=info['epoch'];self.base=info['base']
    # Leave four complete batches of local work ahead of the decoder, including
    # the CED tail and in-flight scheduler work.
    self.limit=(n-16384)//4090
    self.flow273=info.get('flow273',0);self.text274=info.get('text274',False)
    self.depth305=info.get('depth305',14)
    self.strip308=info.get('stripe308',0)
    assert self.strip308 in (0,1,2,4,5,6)and (not self.strip308 or self.depth305<14)
    assert self.depth305 in (11,12,13,14)
    assert self.depth305==14 or (self.text274 and self.flow273==187 and info.get('wide305'))
    self.vote313=info.get('vote313',False)
    self.narrow312=info.get('narrow312',False)
    self.shadow312=info.get('shadow312',False)
    self.front320=info.get('front320',False)
    self.metrics328=[0,0,0,0]
    self.mixed328=self.front320 and self.depth305<14 and self.text274
    self.signed322=info.get('signed322',False)
    self.check320=info.get('check320',False)
    self.blocks320=0;self.checks320=0;self.drift320=0;self.items320=0;self.slots320=0
    self.cells322=0;self.tasks322=0;self.errors322=0
    self.touched312=set()
    self.batches312=0
    assert not (self.vote313 or self.narrow312)or (info.get('group315')and self.depth305<14)
    self.total274=info.get('total274',n)
    self.step=0;self.pending=None;self.ch=None
    self.phase334=info.get('extra334',0)
    self.restored334=0;self.extra342=0;self.moved342=0
    self.mx341=self.mixed328
    self.chunk350=info.get('chunk350',0)
    self.issued350=[0,0]
    self.compared350=0
    assert self.chunk350 in (0,4096*1024,5120*1024)
    self.audit341=[0,0,0,0,0]
    self.rows380=info.get("rows380",0)
    self.count380=0
    self.compared380=0
    self.used380=set()
    self.trace381=None
    self.spread381=None
    trace=info.get("trace273")
    if self.rows380 and self.check320 and trace and self.total274==524723:
        candidate=Path(trace)
        if (candidate.parent==flowt.root273 and flowt.safe273(candidate,True) and
                flowt.safe273(candidate/"tag") and flowt.safe273(candidate/"grant")):
            name,_=json.loads((candidate/"tag").read_bytes())
            if re.fullmatch(r"wideTestRows(2|6|10)Guard530",name):
                self.trace381=trace
    if self.phase334:
        assert self.text274 and self.strip308 in (1,2)and self.depth305==12 and info.get('lane333')
        assert self.phase334 in (8, 16, 24, 32, 1, 9, 17, 25, 33, 2, 10, 18, 26, 34)
        # CED for text reconstructs exactly the last 3072 decoder rows.
        # Always leave at least one complete 4090-row batch on the main workers.
        keep=(16384,8192,4096)[self.phase334&3]
        self.limit=(n-keep)//4090
        assert 1<=self.limit<=255 and n-4090*self.limit>=4096
        if self.phase334>=8:
            assert info['ffn342']and self.depth305==12
            fraction=(0,4,2,1,3)[self.phase334>>3]
            self.extra342=self.limit*fraction//4
    self.failed=False;self.active=False;self.released=False
 def note(self,name,value):
    if not self.rank:atomic(self.root,name,value)
 def begin(self,tokens):
    from vllm.models.deepseek_v4_1.nvidia.p102_interlink import Channel,ROWS
    import array
    ok=False
    try:
        self.ch=Channel(self.folder,'main',self.rank,self.depth305)
        self.ch.strip308=self.strip308
        self.c=self.ch.ctrl
        ok=(self.c.get(36)==1 and self.c.get(44)==self.epoch-1 and self.c.get(63)==0
            and self.c.get(0)==self.base and self.c.get(1)==self.base and self.limit>0)
    except (ValueError,OSError,RuntimeError):
        log.warning('p102 TP2 registration unavailable, retaining TP8')
    if not consent(ok,self.group):
        self.note('disabled','unavailable')
        self.release()
        return False
    if not self.rank:
        try:
            # The peer unlinks this private RAM file before beginning inference.
            # Both the directory and the file are owner-only.
            raw=array.array('i',tokens[:self.limit*ROWS])
            tmp=self.folder/'next.i32'
            with tmp.open('wb')as out:
                os.fchmod(out.fileno(),0o600);raw.tofile(out)
            os.replace(tmp,self.folder/'prompt.i32')
            self.c.put(40,self.limit);self.c.put(46,self.base)
            if self.c.get(39)==342:self.c.put(61,self.extra342)
            else:assert not self.extra342
            self.c.put(38,int(self.text274 and bool(self.flow273&1)))
            if self.ch.wide302:
                self.c.put(34,self.strip308)
                self.c.put(37,self.depth305)
            self.c.put(41,self.epoch)
        except (ValueError,OSError,OverflowError):
            ok=False
    if not consent(ok,self.group):
        self.note('disabled','no initial payload')
        self.release()
        return False
    self.active=True
    return True
 def inert(self,model,step,y):
    from vllm.models.deepseek_v4_1.nvidia.ced import CEDDraftContext
    request=step.plan.requests[0]
    model.ced_tail.reset(request.slot,request.start+request.query_len)
    out=y.new_zeros((y.shape[0],model.config.hidden_size))
    if model.aux_hidden_state_layers:
        step.draft_context=CEDDraftContext(positions=step.positions,
            request_indices=torch.empty(0,dtype=torch.int64,device=out.device),
            active_requests=step.plan.decoder_requests,aux_hidden_states=[])
        return out,[]
    return out
 def fail(self):
    # The scheduler drops in-flight output and restarts from zero; a failed
    # transfer can never be the source of externally visible decoder output.
    self.failed=True
    self.pending=None
    self.note('disabled','interrupted')
    self.note('retry',signature(self.key))
    if self.ch:self.c.put(57,self.epoch)
    log.warning('p102 auxiliary transfer stopped; request requires TP8 replay')
 def check305(self,model,step,positions,hashes,mask):
    from vllm.models.deepseek_v4_1.nvidia.p102_control305 import block305
    with gpu_sync_allowed():
        try:ok=block305(self,model,step,positions,hashes,mask)
        except (ValueError,AttributeError,TypeError,IndexError,AssertionError):ok=False
        if not use313(self,1,ok,consent):
            log.warning('p102 early layout rejected before skipping any layers')
            self.fail();return False
        if self.strip308&4:
            from vllm.models.deepseek_v4_1.nvidia import p102_advance308 as move
            from vllm.models.deepseek_v4_1.nvidia.p102_interlink import Abandoned
            try:
                move.heads(self.ch,self.base+self.step,model.layers[14].engram.staged_rows[:4090])
            except (Abandoned,RuntimeError,OSError,TimeoutError,ValueError,AssertionError):
                self.c.put(57,self.epoch);ok=False
            if not use313(self,2,ok,consent):
                self.fail();return False
    return True
 def forward(self,model,step,y,residual,post,res,pre,positions,hashes,mask):
    from vllm.models.deepseek_v4_1.nvidia.p102_cache_move import Snapshot
    from vllm.models.deepseek_v4_1.nvidia.p102_interlink import ROWS,Abandoned
    from vllm.model_executor.kernels.mhc.tilelang import mhc_post_tilelang
    if not self.active:return None
    if self.failed:
        if step.plan.num_decoder_tokens:raise RuntimeError('refusing to decode with interrupted cache')
        return self.inert(model,step,y)
    request=step.plan.requests[0]
    draining=self.step==self.limit
    with gpu_sync_allowed():
        if not draining and (step.plan.num_decoder_tokens or len(step.plan.requests)!=1 or not request.is_prefilling or
           request.start!=self.step*ROWS or len(positions)!=ROWS or request.query_len!=ROWS or
           step.plan.num_input_tokens!=ROWS or request.prefill_len!=self.prompt or model.use_sequence_parallel):
            if self.step==0 and self.depth305==14:
                self.active=False;self.c.put(57,self.epoch)
                return None
            self.fail();return self.inert(model,step,y)
        seq=self.base+self.step
        if not draining:
            block=model.layers[14]
            if flowt.lab273 is not None:flowt.lab273.mark('pre_inject')
            h=mhc_post_tilelang(y,residual,post,res)
            transfer=None
            if self.depth305==14:
                h=block.engram(h,hashes[:,block.engram.layer_hash_index],mask)
            else:
                from vllm.models.deepseek_v4_1.nvidia.p102_control305 import prepare305,submit305
                try:transfer=prepare305(self,model,request.start,mask)
                except (RuntimeError,ValueError,AssertionError,KeyError,IndexError,TypeError,AttributeError)as ex:
                    log.warning('p102 early metadata rejected type=%s',type(ex).__name__)
                if not use313(self,3,transfer is not None,consent):
                    self.fail();return self.inert(model,step,y)
                if self.step==0:
                    log.info('p102 early305 start rank=%d depth=%d',self.rank,self.depth305)
            if flowt.lab273 is not None:flowt.lab273.mark('injected')
        ok=True;buf=None;buffers=[]
        try:
            if not draining:
                if self.depth305<14:submit305(self.ch,seq,transfer,h)
                if self.rank==0:self.ch.send_entry(seq,h,pre)
                else:self.c.wait(0,seq+1,8.)
                if flowt.lab273 is not None:flowt.lab273.mark('sent')
            due=[]
            if self.pending is not None:due.append(self.pending)
            for previous,state in due:
                assert previous==self.base+self.restored334+len(buffers)
                buf=self.ch.receive_cache(previous)
                buffers.append((state,buf))
            if self.step and flowt.lab273 is not None:flowt.lab273.mark('received')
            # Index 60 is private to the local operator's recovery test.
            # It does not accept any client-provided value.
            ok=not self.c.get(63) and not (self.c.get(60)==self.epoch and self.step==3)
        except (Abandoned,TimeoutError,RuntimeError,OSError,AssertionError,BufferError,IndexError,TypeError,ValueError)as ex:
            self.c.put(57,self.epoch);ok=False
            log.warning('p102 early308 interrupted type=%s',type(ex).__name__)
        if not draining:del h
        if not use313(self,4,ok,consent):
            self.fail();return self.inert(model,step,y)
        for state,buf in buffers:state.rebind(model)
        if self.step and flowt.lab273 is not None:flowt.lab273.mark('rebound')
        for state,buf in buffers:
            state.apply(buf,restore=True,check=True)
            self.restored334+=1
        if self.step and flowt.lab273 is not None:flowt.lab273.mark('applied')
        self.pending=None
        if draining:
            assert self.restored334==self.limit and self.moved342==self.extra342
            if self.chunk350:
                expected=self.limit*20
                if self.issued350!=[expected,expected] or self.compared350!=(
                        expected*4090*5120 if self.check320 else 0):
                    raise RuntimeError(('paired TP8 counters',self.issued350,self.compared350,expected))
                log.info('p102 pair350 %d %d %d %d %d',self.rank,self.chunk350,
                         *self.issued350,self.compared350)
            if self.rows380:
                from vllm_sm80.distributed import p102_rows380
                p102_rows380.finish(self,log)
                from vllm import p102_front454 as complete454
                complete454.finish(self,log)
                if self.trace381:
                    from vllm.p102_range381 import save
                    save(self)
            if self.mx341:
                log.info('p102 tile341 main %d %d %d %d %d %d',self.rank,*self.audit341)
            if self.extra342:
                log.info('p102 ffn342 main %d %d %d',self.rank,self.extra342,self.moved342)
            if self.phase334:
                log.info('p102 depth334 rank=%d mode=%d restored=%d left=%d',
                        self.rank,self.phase334,self.restored334,self.prompt-ROWS*self.limit)
            if self.flow273&128:
                log.info('p102 window294 completed rank=%d batches=%d',self.rank,getattr(self,'swa294',0))
            if self.flow273&8:
                log.info("p102 metadata288 completed rank=%d batches=%d",self.rank,getattr(self,'builds288',0))
            if self.mixed328:
                log.info('p102 mixed328 main %d %d %d %d %d',self.rank,*self.metrics328)
            if self.front320:
                log.info('p102 front320 rank=%d layers=%d checks=%d differences=%d items=%d slots=%d',self.rank,
                        self.blocks320,self.checks320,self.drift320,self.items320,self.slots320)
            if hasattr(self,'tiles364'):
                log.info('p102 rows364 %d %d %d %d %d %d',self.rank,*self.tiles364)
            if self.signed322:
                log.info('p102 int322 rank=%d launches=%d checked=%d differences=%d',self.rank,
                        self.tasks322,self.cells322,self.errors322)
            if self.vote313 or self.narrow312:
                log.info('p102 step316 rank=%d consensus=%d segments=%d compared=%d touched=%d',
                         self.rank,int(self.vote313),self.batches312,int(self.shadow312),len(self.touched312))
            if self.strip308:
                log.info('p102 early308 finished rank=%d mode=%d checked=%d',self.rank,self.strip308,self.ch.checked308)
            if self.depth305<14:
                log.info('p102 early305 finished rank=%d depth=%d blocks=%d',self.rank,self.depth305,self.step)
            if flowt.lab273 is not None:flowt.lab273.freeze()
            self.active=False
            if not self.rank:
                self.c.put(58,self.epoch)
                self.c.put(59,self.limit)
                # All ranks have consumed the last packet. Wipe the private
                # RAM window before moving on to the original decoder.
                for slab in (self.ch.entry,self.ch.cache):
                    ctypes.memset(slab.addr,0,slab.size)
                if self.ch.wide302 and self.depth305<14:
                    from vllm.models.deepseek_v4_1.nvidia.p102_control305 import wipe305
                    wipe305(self.ch)
            return None
        self.pending=(seq,Snapshot(model,request.start,ROWS,save=True,depth=self.depth305))
        if flowt.lab273 is not None:flowt.lab273.mark('saved')
        self.step+=1
        return self.inert(model,step,y)
 def release(self):
    if self.ch is None:return
    ch=self.ch;self.ch=None
    try:
        if self.active and self.c.get(63)==0:self.c.put(57,self.epoch)
        torch.cuda.current_stream().synchronize()
        ch.close()
    except (RuntimeError,BufferError,OSError):
        log.warning('p102 auxiliary buffers could not be released cleanly')
        self.note('disabled','close')
 def finish(self):
    if self.released:return
    if self.active and not self.failed:
        if self.ch:self.c.put(57,self.epoch)
    self.release();self.released=True
    if flowt.lab273 is not None:flowt.end273()


def cutoff306(default,n,pure,total,head,path):
    if (default!=224000 or pure is not True or head is not None or type(n)is not int
        or type(total)is not int or not (n<=total<224000)or not (64000<=n and 65536<=total)):return default
    if n+1024<total:return default
    try:
        f=path/'cutoff306.mode'
        if (f.resolve()!=f or f.is_symlink()or not f.is_file()or f.stat().st_uid!=os.getuid()
           or f.stat().st_mode&0o077 or f.stat().st_nlink!=1 or f.stat().st_size>8):return default
        key=f.read_bytes().strip()
    except (OSError,ValueError,RuntimeError):return default
    if key in (b'65536',b'90112',b'131072') and int(key)<=total:return n
    return default
