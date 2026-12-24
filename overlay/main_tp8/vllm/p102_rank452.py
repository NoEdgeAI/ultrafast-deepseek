"""Alternative *read hints*. Copy only a separate predictor's previously
registered uint8 matrix and separate float bias. These are never the actual
router tensors. Keep both original address plans and graph addresses stable.
"""
import os,stat,hashlib,json
from pathlib import Path
ROOT=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19')
REV='530'
TABLE='a8f6b63833477bced46a6b77275b98ba2d695afd9eaaedf33ecdf359d468f368'
META='cc6ec9d1446cf673f18253f4b93778633fbb51325c7101d6c1bed95b808d3687'
FEATURES=tuple(i for i in range(40)if i not in (0,1,14))
def configured():
    f=ROOT/'route80'/('learn'+REV+'.mode')
    try:
        meta=f.lstat()
        return bool(f.resolve()==f and stat.S_ISREG(meta.st_mode) and meta.st_uid==os.getuid()
              and not meta.st_mode&0o077 and meta.st_nlink==1 and meta.st_size==3 and f.read_bytes()==b'on\n')
    except (RuntimeError,OSError):return False
def select(extra,family,level,flags,mark):
    if (type(level)is int and level==100 and family in ('tools','length','serving')and flags in ('30','36')and
        extra.get('p102_proposal','full')=='full'and extra.get('p102_r11',2)==2 and extra.get('p102_r12',7)==7
        and extra.get('p102_draft_budget','marginal')=='marginal'
        and not any(extra.get(k) for k in ('p102_lab','p102_aux','p102_private21','p102_head_key','p102_carry','p102_qhead21',mark))
        and configured()):extra[mark]=2
def checked(p,sha,limit):
    info=p.lstat()
    if (p.resolve()!=p or not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid()or info.st_nlink!=1 or
        info.st_mode&0o077 or not 0<info.st_size<=limit):raise RuntimeError('invalid address parameters')
    src=p.read_bytes()
    if hashlib.sha256(src).hexdigest()!=sha:raise RuntimeError('address manifest changed')
    return src
def data():
    from safetensors.torch import load
    src=ROOT/'route418'
    spec=json.loads(checked(src/'rank452.json',META,32768))
    assert spec['hash']==TABLE
    raw=checked(src/'public452/rank452.safetensors',TABLE,73000000)
    assert len(raw)==spec['size']
    tensors=load(raw)
    assert set(tensors)=={s+str(i)for i in FEATURES for s in 'wb'}
    return tensors,spec['controls']
class Ranked:
    def __init__(self,views):
        import torch
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed
        proposals,original=data()
        self.views=views
        assert not views.active and len(views.tensors)==len(FEATURES)
        self.bank=[]
        self.in_use=False
        seen={ptr for t in views.tensors for ptr in t[3]}
        verify=[]
        with gpu_sync_allowed():
            for index,k in enumerate(FEATURES):
                w,b=views.owner.bank[k]
                wr,reference,older,ptr=views.tensors[index]
                assert wr is w and b.device==w.device==views.owner.device and b.is_contiguous() and not b.requires_grad
                assert b.shape==(384,) and b.dtype==torch.float32 and not b._is_view()
                src=proposals['w'+str(k)]
                new=proposals['b'+str(k)]
                assert w.dtype==src.dtype==torch.uint8 and src.shape==w.shape and src.is_contiguous()
                assert new.shape==b.shape and new.dtype==b.dtype and new.is_contiguous()
                assert bool(new.isfinite().all())
                base=b.cpu().pin_memory();alternative=new.pin_memory();matrix=src.pin_memory()
                assert hashlib.sha256(base.numpy().tobytes()).hexdigest()==original[str(k)]
                check=tuple(t.data_ptr()for t in (b,base,alternative,matrix))
                assert len(set(check))==4 and not seen.intersection(check)
                seen.update(check)
                assert all(t.is_pinned()for t in (base,alternative,matrix))
                self.bank.append((b,base,alternative,matrix,check))
            for mode in (True,False):
                self.move(mode)
                verify.clear()
                for (b,base,new,matrix,_),(w,reference,old,_) in zip(self.bank,views.tensors):
                    verify.append(torch.equal(w.cpu(),matrix if mode else reference))
                    verify.append(torch.equal(b.cpu().view(torch.int32),(new if mode else base).view(torch.int32)))
                if not all(verify):raise RuntimeError('address roundtrip mismatch')
        views.logger.info('p102 predicted452 certified layers=%d',len(self.bank))
    def move(self,want):
        if self.in_use==want:return
        import torch
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed
        views=self.views
        if views.owner.flight is not None or torch.cuda.is_current_stream_capturing()or views.active:
            raise RuntimeError('cannot replace active forecast')
        with gpu_sync_allowed():
            stream=torch.cuda.current_stream(views.owner.device)
            stream.synchronize()
            for i,((b,base,new,matrix,ptr),(w,reference,older,tgt)) in enumerate(zip(self.bank,views.tensors)):
                if tuple(u.data_ptr()for u in (b,base,new,matrix))!=ptr or tuple(u.data_ptr()for u in (w,reference,older))!=tgt:
                    raise RuntimeError('read hint binding moved')
                own=views.owner.bank[FEATURES[i]]
                if b is not own[1]or w is not own[0]:raise RuntimeError('unbound read hint')
                w.copy_(matrix if want else reference,non_blocking=True)
                b.copy_(new if want else base,non_blocking=True)
            stream.synchronize()
        self.in_use=want
    def choose(self,n):
        want=type(n)is int and n==2
        if want!=self.in_use:
            if self.views.active:self.views.flip(False)
            self.move(want)
            self.views.logger.info('p102 predicted452 active=%d',int(want))
        return want
