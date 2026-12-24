"""Equivalent patch conversion for a padded, RGB, integer image.

Build the tiny conversion table with the original FP32 operations, then
use byte indices to materialize BF16 bit patterns without data-dependent
floating-point work or changes to pad, resize or image geometry.
"""
import numpy as np
import torch,os
from functools import lru_cache
@lru_cache(maxsize=1)
def table():
    colors=torch.arange(256,dtype=torch.float32,device='cpu')
    y=colors/255
    return ((y-0.5)/0.5).to(torch.bfloat16).view(torch.int16).numpy()
def patches(image,gh,gw,p):
    if image.mode!='RGB' or image.size!=(gw*p,gh*p)or min(gh,gw,p)<1:
        raise ValueError('precondition for RGB patch lookup')
    stream=np.frombuffer(image.tobytes(),dtype=np.uint8)
    if stream.size!=gh*gw*p*p*3:raise ValueError('bad pixel count')
    # HW-patch interleaving and channel order must match patch-vectors
    # of the unchanged 1214 vision stack.
    a=stream.reshape(gh,p,gw,p,3).transpose(0,2,4,1,3)
    dst=np.ascontiguousarray(table()[a])
    return torch.from_numpy(dst).view(torch.bfloat16).view(gh*gw,3,p,p)
def enabled():
    flag=os.environ.get('P102_RGB_LOOKUP')
    return bool(flag and os.path.isfile(flag))

import ctypes as ct,stat,hashlib
from pathlib import Path
@lru_cache(maxsize=1)
def entry():
    base=Path(os.environ.get('P102_VISION_DIR',Path(__file__).resolve().parent))
    target=base/'librgb21.so'
    sr=target.lstat()
    if not(stat.S_ISREG(sr.st_mode) and sr.st_uid==os.getuid() and not sr.st_mode&0o022 and target.resolve()==target):
        raise PermissionError('unsafe lookup helper')
    checksum=hashlib.sha256(target.read_bytes()).hexdigest()
    if checksum!='4d4a8c31e72202bf8dff3c891d6f8c3bb1c4898255d05976102bd479db4911f9':raise ValueError('wrong lookup build')
    f=ct.CDLL(str(target)).rgb14
    f.argtypes=[ct.c_char_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,ct.c_int,ct.c_int]
    f.restype=ct.c_int
    return f
def native(image,gh,gw,p,dst=None):
    if image.mode!='RGB' or p!=14 or image.size!=(gw*p,gh*p)or not(0<gh<=10240 and 0<gw<=10240 and gh*gw<=10240):
        raise ValueError('invalid RGB tile input')
    if dst is None:dst=torch.empty((gh*gw,3,p,p),dtype=torch.bfloat16,device='cpu')
    if dst.dtype!=torch.bfloat16 or not dst.is_contiguous()or dst.device.type!='cpu'or dst.shape!=(gh*gw,3,p,p):
        raise ValueError('invalid BF16 destination')
    buf=image.tobytes()
    lut=table()
    if lut.shape!=(256,) or lut.dtype!=np.int16 or not lut.flags.c_contiguous:raise ValueError('invalid lookup')
    if entry()(buf,len(buf),lut.ctypes.data,256,dst.data_ptr(),dst.numel(),gh,gw)!=0:raise RuntimeError('invalid raster size')
    return dst
from PIL import Image,ImageOps
from concurrent.futures import ThreadPoolExecutor
import math
def geometry(im,params,safe_resize):
    p=params.patch_size;ratio=params.max_wh_ratio
    w,h=im.size
    if ratio is not None and w>h*ratio:w=h*ratio
    if 0<w*h<params.min_pixels:
        scale=(params.min_pixels/(w*h))**.5
        w=int(w*scale);h=int(h*scale)
    lh,lw,h1,w1=safe_resize(h,w,math.ceil(h/p)*p,math.ceil(w/p)*p,p,params.downsample_ratio,params.max_n_token)
    if h1%p or w1%p or h1<=0 or w1<=0 or h1*w1>10240*p*p:raise ValueError('outside supported vision grid')
    return h1//p,w1//p,lh,lw
def assemble(images,params,resize,types,builder,workers=4):
    # Keep exactly the official layout. No part of this routine chooses
    # image order or changes which images are present in an input.
    if not isinstance(images,(tuple,list))or not 1<=len(images)<=384:return None
    if params.patch_size!=14 or params.downsample_ratio!=3:return None
    if not all(isinstance(v,Image.Image)for v in images):return None
    shapes=[geometry(v,params,resize)for v in images]
    offsets=[0]
    for h,w,_,_ in shapes:offsets.append(offsets[-1]+h*w)
    if offsets[-1]>384*10240:return None
    # Finish setting up the reference table before any workers are spawned.
    entry();table()
    dst=torch.empty((offsets[-1],3,14,14),device='cpu',dtype=torch.bfloat16)
    limit=params.max_wh_ratio
    spans=[dst[offsets[i]:offsets[i+1]]for i in range(len(images))]
    def fill(i):
        gh,gw,_,_=shapes[i]
        im=images[i].convert('RGB')
        size=(gw*14,gh*14)
        if limit is not None and im.width>=limit*im.height:im=im.resize(size)
        else:im=ImageOps.pad(im,size,color=(127,127,127))
        native(im,gh,gw,14,spans[i])
    # Do not open a lazy image in two threads. Duplicated object references
    # use the same serial order as the original loop.
    if len(images)<3 or workers<2 or len(set(map(id,images)))!=len(images):
        for i in range(len(images)):fill(i)
    else:
        with ThreadPoolExecutor(max_workers=min(workers,len(images),8),thread_name_prefix='rgb_pack')as pool:
            for _ in pool.map(fill,range(len(images))):pass
    return builder(dict(patches=dst,
        vit_grid=torch.tensor([(v[0],v[1])for v in shapes],dtype=torch.int64),
        llm_grid=torch.tensor([(v[2],v[3])for v in shapes],dtype=torch.int64),
        types=torch.cat([types(v[2],v[3])for v in shapes])))

def try_render(images,params,resize,types,builder):
    # A failure before any consumer observes the candidate is retried by the
    # unchanged input renderer. No cache or external mutable state is written.
    cfg=os.getenv('P102_RGB_LOOKUP')
    if not cfg or not isinstance(images,(list,tuple))or not images:return None
    try:
        path=Path(cfg)
        meta=path.lstat()
        if not stat.S_ISREG(meta.st_mode)or meta.st_mode&0o077 or meta.st_uid!=os.getuid()or meta.st_size>8:return None
        profile=path.read_bytes().strip()
        if profile not in (b'4',b'8'):return None
        return assemble(images,params,resize,types,builder,int(profile))
    except FileNotFoundError:
        return None
    except (AttributeError,TypeError,ValueError,RuntimeError,OverflowError,OSError)as e:
        import logging
        logging.getLogger(__name__).warning('p102 image fallback category=%s',type(e).__name__)
        return None
