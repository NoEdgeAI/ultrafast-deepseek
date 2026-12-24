"""Offline reader for a private 1214 DSpark-only parameter candidate.

When explicitly selected, wrap only the auxiliary DSpark weight iterator.
No object in the primary model should be passed here. This is an offline
artifact; importing this file never installs patches or changes a server.
"""
from pathlib import Path
import re,hashlib,os,stat,json
import torch
from safetensors.torch import load_file
REV='bdef624f9ddf196a50fbd6c9dd8653d01c84a932'
def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def regular(p,folder=False):
    f=p.lstat()
    if p.resolve()!=p or f.st_uid!=os.getuid()or f.st_mode&0o077:raise PermissionError('unexpected owner, link or access mode')
    if folder:
        if not stat.S_ISDIR(f.st_mode):raise ValueError('expected directory')
    elif not stat.S_ISREG(f.st_mode)or f.st_nlink!=1 or f.st_size>3*1024**2:raise ValueError('invalid input')
def allowed(key):
    m=re.fullmatch(r'mtp\.([012])\.(.+)',key)
    if not m:raise ValueError('expected auxiliary-only key')
    layer=int(m[1]);suffix=m[2]
    if layer==2 and suffix=='norm.weight':return torch.bfloat16,5120
    if suffix in ('attn_norm.weight','ffn_norm.weight'):return torch.bfloat16,5120
    if suffix=='attn.q_norm.weight':return torch.bfloat16,1280
    if suffix=='attn.kv_norm.weight':return torch.bfloat16,512
    if suffix=='attn.attn_sink':return torch.float32,64
    if re.fullmatch('hc_(attn|ffn)_scale',suffix):return torch.float32,3
    if re.fullmatch('hc_(attn|ffn)_base',suffix):return torch.float32,24
    raise ValueError('outside normalization and calibration layers')
class ProposalPatch:
 def __init__(self,directory,sha256):
    directory=Path(directory).absolute()
    regular(directory,True)
    path=directory/'draft-override.safetensors';cfg=directory/'manifest.json'
    regular(path);regular(cfg)
    if hashlib.sha256(cfg.read_bytes()).hexdigest()!=sha256:raise ValueError('unrecognized manifest')
    m=json.loads(cfg.read_text())
    if not (m['format']=='q-only-1214'and m['reference']==REV and m['target_unchanged']is True):raise ValueError('wrong base')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=m['sha256']:raise ValueError('payload check')
    values=load_file(str(path),device='cpu')
    if not 1<=len(values)<=28 or set(values)!=set(m['tensors']):raise ValueError('incomplete patch')
    for name,t in values.items():
        dtype,n=allowed(name)
        if t.dtype!=dtype or t.shape!=(n,)or not torch.isfinite(t).all():raise ValueError('invalid auxiliary vector')
        if digest(t)!=m['tensors'][name]['new']:raise ValueError('unexpected auxiliary data')
    self.values=values;self.meta=m
 def patch_draft_iter(self,weights):
    seen=set()
    for key,tensor in weights:
        if key not in self.values:
            yield key,tensor
            continue
        if key in seen:raise ValueError('duplicate input vector')
        new=self.values[key]
        if new.shape!=tensor.shape or tensor.dtype!=new.dtype:raise ValueError('shape mismatch')
        if digest(tensor)!=self.meta['tensors'][key]['old']:raise ValueError('base revision mismatch')
        seen.add(key)
        yield key,new.to(device=tensor.device)
    if seen!=set(self.values):raise ValueError('missing calibrated vectors')
def check(root,base):
    import safetensors
    root=Path(root).absolute();base=Path(base)
    sha=(root/'SHA256SUMS').read_text().splitlines()
    manifest=next(x.split()[0]for x in sha if x.endswith('  manifest.json'))
    patch=ProposalPatch(root,manifest)
    files=json.loads((base/'model.safetensors.index.json').read_text())['weight_map']
    demo=torch.arange(5)
    def source():
        yield 'head.weight',demo
        for k in patch.values:
            with safetensors.safe_open(str(base/files[k]),framework='pt',device='cpu')as f:
                yield k,f.get_tensor(k)
    paired=dict(patch.patch_draft_iter(source()))
    assert paired['head.weight']is demo and all(torch.equal(v,paired[k])for k,v in patch.values.items())
    print('validated offline',len(patch.values),'DSpark tensors',sum(z.numel()for z in patch.values.values()),'values')
if __name__=='__main__':
 import sys
 check(Path(__file__).resolve().parent,sys.argv[1])
