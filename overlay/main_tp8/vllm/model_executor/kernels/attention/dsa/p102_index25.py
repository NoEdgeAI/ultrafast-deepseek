"""SM89 indexing for strictly one text/image request. All addresses are
established by the indexer after the native shape checks. Unsupported and
unproven geometry keeps the original implementation and top-k policy.
"""
import hashlib,ctypes as c,os,functools
from pathlib import Path
import torch
from vllm.logger import init_logger
log=init_logger('vllm.index25')
LIB={
 'flat':('libmatrix29.so','physicalRows29','e21f0a6ac00ecb1370212fe3be218bddd1e0e36d7d23e9eaefcf2ee9b89928c0'),
 'decode':('libmatrix25.so','indexWarp25','db390a3dab60f0f36bd7b37494b45cffb81e01c385c4b18f591ec37c2d790f27'),
 'prompt':('libprefill25.so','indexPrefill25','88aaaf9288f48bd6287fec3a1a13322fdd3116a622db15135dd733c470a3d764'),
 'blocks':('libcandidate25.so','indexCandidate25','426bfc4d4dceda90fe7128192f8296084dc4cbdfd76636436d1c59cf9d48a138')}
def profile():
    return os.environ.get('P102_INDEX25','')
# The original argument list and all surrounding shape checks are retained.
PLANS262={'decode':7,'flat':7,'prompt':4,'blocks':1}
@functools.lru_cache(maxsize=1)
def library262():
    path=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/index25/libconvert261.so')
    if (path.resolve()!=path or not path.is_file()or path.stat().st_uid!=os.getuid()
        or path.stat().st_mode&0o022 or path.stat().st_nlink!=1
        or hashlib.sha256(path.read_bytes()).hexdigest()!='89cedb0febcc4ba4b0ccd7509285436e4d3b3028d6780a2a73fc25bf7e325edc'):
        raise RuntimeError('index library integrity failure')
    return c.CDLL(str(path))
@functools.lru_cache(None)
def symbol(kind):
    policy=PLANS262[kind]
    fn=getattr(library262(),kind+'261')
    fn.argtypes=[c.c_void_p]*8+[c.c_int]*13+[c.c_void_p]
    fn.restype=c.c_int
    def call(*params):
        if len(params)!=21:raise TypeError('invalid index ABI')
        return fn(*params[:-1],policy,params[-1])
    log.info('p102 index262 prepared kind=%s mode=%d',kind,policy)
    return call
visited=set()
def compute(q,qs,k,w,tbl,ends,width,out,start,cu,seq,repeat,off,cand=None,extent27=None):
    flag=profile()
    if flag not in ('all','decode','prompt','dense'):return False
    pre=start is not None
    sparse=cand is not None
    if pre and flag=='decode' or not pre and flag=='prompt'or sparse and flag=='dense':return False
    m=len(q)
    flat=False
    # Some SM89 singleton decodes are expanded to one table per position.
    # A dense TP shard may start at any of those rows. Never substitute
    # table 0 for another row, even if the layout usually repeats one map.
    if (not pre and os.environ.get('P102_ROWS29')=='flat'and tbl.ndim==2 and
        type(repeat)is int and repeat==1 and type(off)is int and 0<=off and
        1<=m<=8 and off+m<=tbl.shape[0]<=8 and 1<tbl.shape[0]and
        tbl.dtype==torch.int32 and tbl.size(1)<=tbl.stride(0)<(1<<27)):
        tbl=tbl[off:off+m];off=0
        flat=True
        repeat=m
    if (q.ndim!=3 or q.shape[1:]!=(32,64)or not q.is_cuda or qs.shape!=(m,32,4)or w.shape!=(m,32)or
        not (1<=m<=1024 and 1<=width<=1048576)or w.stride(0)<32 or w.stride(1)!=1 or
        k.ndim!=3 or k.shape[1]not in (64,128)or k.shape[2]!=68 or k.stride(0)<68*k.shape[1]or
        k.stride(1)!=68 or k.stride(2)!=1 or not len(k)or k.stride(0)%16 or k.data_ptr()%16 or
        k.stride(0)*len(k)>=1<<31 or tbl.shape[0]!=(m if flat else 1) or tbl.shape[1]<1 or tbl.stride(1)!=1 or
        out.shape!=(m,width)or out.stride(0)<width or out.stride(1)!=1 or
        ends.dtype!=torch.int32 or ends.shape!=(m,)or not ends.is_contiguous()or
        w.stride(0)*m>=1<<31 or out.stride(0)*m>=1<<31 or
        torch.cuda.get_device_capability(q.device)!=(8,9)):return False
    if any(t.device!=q.device for t in (qs,k,w,tbl,ends,out)):return False
    if sparse and (width!=16384 or cand.shape!=(m,2048)or cand.stride(0)<2048 or cand.stride(1)!=1 or
            cand.device!=q.device or cand.stride(0)*m>=1<<31):return False
    if pre:
        if (cu is None or seq is None or cu.dtype!=torch.int32 or not cu.is_contiguous()or
            cu.numel()!=2 or cu.device!=q.device or seq.device!=q.device or
            start.dtype!=torch.int32 or start.shape!=(m,)or not start.is_contiguous()or start.device!=q.device or
            m<4 or not sparse and width<8192 or sparse and (m<12 or seq.numel()>8192)):return False
        kind='blocks'if sparse else'prompt'
    else:
        if type(repeat)is not int or type(off)is not int or not (0<=off and off+m<=repeat<=8 and m<=8):return False
        if not sparse and (m!=1 or width<65536):return False
        if sparse and m<2:return False
        kind='flat'if flat else'decode'
    from .dsv41_indexer import _predecode_q,_p102_boundaries
    args=symbol(kind)
    qf=_predecode_q(q,qs)
    compare442=None
    if kind=='prompt' and m>=16:
        from vllm import p102_live as _live
        owner=_live.active
        if owner is not None and owner.active and owner.flow273&1 and owner.text274 and not owner.failed:
            from vllm.p102_wide272 import window272
            if window272(qf,k,w,tbl,ends,width,out,start,cu):return True
        if m>=64 and width>=65536:
            from vllm import p102_gap442 as _gap442
            compare442=_gap442.attempt((qf,k,w,tbl,ends,start,cu,out),width)
            if compare442 is True:return True
    count=ends
    ca=None;lim=None;stride=0
    if sparse:
        ca=cand;stride=cand.stride(0)
        lim=_p102_boundaries(cand,start,ends)
        if extent27 is not None:
            assert type(extent27) is list and not extent27
            extent27.append(lim)
        if pre:count=ends-start
        sw=(128 if m<32 else 64 if m<128 else 32)if pre else 256
    elif pre:
        ca=start;lim=cu
        if m<=16:sw=512
        elif m<=80:sw=512 if width>=131072 else 256
        elif m>=128 and width<=16384:sw=32
        elif m>=192 and width<=131072:sw=64
        else:sw=256
    else:sw=4096
    values=[v.data_ptr()if v is not None else None for v in (qf,k,w,tbl,count,ca,lim,out)]
    rc=args(*values,m,width,k.size(1),tbl.size(1),k.size(0),k.stride(0),w.stride(0),out.stride(0),
        stride,tbl.stride(0)if flat else 0,64,sw,torch.cuda.current_stream(q.device).cuda_stream)
    if rc:raise RuntimeError('SM89 sparse indexing CUDA status '+str(rc))
    if compare442 is not None:_gap442.compare(compare442)
    key=kind,sparse,m if flat else 0
    if key not in visited:
        visited.add(key)
        log.info('p102 index25 branch=%s sparse=%d width=%d rows=%d page=%d',kind,int(sparse),width,m,k.size(1))
    return True
