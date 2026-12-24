"""A private, finite set of verification-only DSpark matrix views.
Primary model storage, aliases, scale changes, embeddings and LM head
are rejected. FP8 is treated as bytes for exact copies. At most one
merged candidate is resident; all other choices restore pristine data.
"""
import os,re,json,hashlib,stat
from pathlib import Path
import torch
from safetensors.torch import load_file
REV25='bdef624f9ddf196a50fbd6c9dd8653d01c84a932'
DIM={
 'attn.fused_wqa_wkv':(5120,1792),'attn.wq_b':(1280,4096),'attn.wo_b':(1024,5120),
 'ffn.shared_experts.gate_up_proj':(5120,576),'ffn.shared_experts.down_proj':(288,5120)}
def expected(scope):
    kinds={'memory':(0,3,4),'deep':(0,1,2,3,4),'query':(0,)}
    if scope not in kinds:raise ValueError('unregistered projection scope')
    return {'model.layers.'+str(i)+'.'+k+'.weight':dims for i in range(3)
         for j,(k,dims)in enumerate(DIM.items())if j in kinds[scope]}
def ownedfile(p,size):
    st=p.lstat()
    if (p.resolve()!=p or st.st_uid!=os.getuid()or st.st_mode&0o077):
        raise PermissionError('untrusted projection path')
    if size:
        if not stat.S_ISREG(st.st_mode)or st.st_nlink!=1 or not 0<st.st_size<=size:raise PermissionError('untrusted file')
    elif not stat.S_ISDIR(st.st_mode):raise PermissionError('untrusted folder')
def bytes_hash(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
def filehash(p):
    with p.open('rb')as file:return hashlib.file_digest(file,'sha256').hexdigest()
def slot25(plan):
    where=[]
    for idx,r in enumerate(plan):
        if 'matrix'in r:
            if set(r)!={'tag','sha','matrix','norm'} or not re.fullmatch('[a-zA-Z0-9]{2,48}',r['norm'])or not re.fullmatch('[a-f0-9]{64}',r['matrix']):
                raise ValueError('invalid matrix registry')
            where.append(idx+1)
    if len(where)>1:raise ValueError('only one packed matrix candidate per trial')
    return where[0] if where else 0
def read25(directory,entry,rank):
    if rank not in range(8)or not re.fullmatch('[a-zA-Z0-9]{2,48}',entry['tag']):raise ValueError('unexpected TP shard')
    d=Path(directory).absolute()/(entry['tag']+'-matrix')
    ownedfile(d,0)
    p=d/'manifest.json';ownedfile(p,100000)
    if filehash(p)!=entry['matrix']:raise ValueError('bad projection manifest')
    m=json.loads(p.read_bytes())
    if (m['format']!='draft-matrix-25' or m['reference']!=REV25 or m['target_unchanged']is not True or
        m['tag']!=entry['tag']or m['parent']!=entry['norm']or not 0<m['scale']<=1):
        raise ValueError('unapproved matrix configuration')
    dims=expected(m['scope'])
    r=m['parts'][str(rank)]
    path=d/('rank'+str(rank)+'.safetensors')
    ownedfile(path,84<<20)
    if filehash(path)!=r['hash']:raise ValueError('bad packed data')
    tensors=load_file(str(path),device='cpu')
    if set(tensors)!=set(dims)or set(r['entries'])!=set(dims):raise ValueError('wrong set of draft matrices')
    for name,v in tensors.items():
        info=r['entries'][name]
        if (v.dtype!=torch.uint8 or tuple(v.shape)!=dims[name]or not v.is_contiguous() or
            not (v.bitwise_and(127)!=127).all().item() or info['new']!=bytes_hash(v)or info['old']==info['new']):
            raise ValueError('unrecognized packed view')
    return r['entries'],tensors
def attach25(bank,plan,root,draft,actual,avoid,used,rank):
    choice=slot25(plan)
    if not choice:return
    info,probes=read25(root,plan[choice-1],rank)
    layers=dict(draft.named_modules())
    if len(bank.entries)<1:raise RuntimeError('missing norm calibration')
    added=0
    for name,new in probes.items():
        owner=layers[name.removesuffix('.weight')]
        old=actual[name]
        address=old.untyped_storage().data_ptr()
        if address in avoid or address in used:raise RuntimeError('projection overlaps existing state')
        if (old is not owner.weight or old.dtype!=torch.float8_e4m3fn or old.requires_grad or
            not old.is_contiguous()or tuple(old.shape)!=tuple(new.shape)or old.storage_offset()!=0 or
            old.untyped_storage().nbytes()!=new.numel()or getattr(owner,'_p102_split',0)not in (4,8,16)):
            raise RuntimeError('draft layout incompatible')
        scale=owner.weight_scale
        if scale.dtype!=torch.uint8 or not scale.is_contiguous()or scale.numel()*32!=new.numel():
            raise RuntimeError('unrecognized scale layout')
        if scale.untyped_storage().data_ptr()in avoid:raise RuntimeError('draft scale aliases main')
        dst=old.detach().view(torch.uint8)
        if info[name]['old']!=bytes_hash(dst) or info[name]['scales']!=bytes_hash(scale):
            raise RuntimeError('draft base or scale mismatch')
        used.add(address)
        prior=dst.clone()
        values=[prior]*(len(plan)+1)
        values[choice]=new.to(device=old.device,copy=True)
        if not torch.equal(dst,prior)or not torch.equal(new,values[choice].cpu()):
            raise RuntimeError('projection copy failed')
        bank.entries.append((dst,values))
        added+=new.numel()
    from vllm.logger import init_logger
    init_logger('vllm.matrix25').info('p102 Q-only rank=%d packed=%d bytes=%d slot=%d',rank,len(probes),added,choice)
