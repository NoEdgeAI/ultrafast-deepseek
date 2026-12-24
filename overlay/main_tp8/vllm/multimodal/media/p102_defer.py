"""Maintain only short-lived validation facts about previously decoded local images.
Raw bytes are owned by the current request. A processor-cache miss or any
inspection recovers the original native image using the standard loader.
"""
from .base import MediaWithBytes
from collections import OrderedDict
from threading import Lock
from hashlib import sha256
import copy,os,time
seen=OrderedDict();lock=Lock();limit=2048;ttl=570.
from PIL import Image
class DeferredImage(MediaWithBytes):
    def __init__(self,loader,raw,cfg):
        self.original_bytes=raw
        self.io_config=copy.deepcopy(cfg)
        self._native=loader
        self._decoded=None
    @property
    def media(self):
        if self._decoded is None:
            result=self._native.load_bytes(self.original_bytes)
            if result.io_config!=self.io_config:
                raise ValueError('Image preparation changed during deferred load')
            self._decoded=result.media
        return self._decoded
    def __deepcopy__(self,memo):
        value=DeferredImage(self._native,self.original_bytes,self.io_config)
        memo[id(self)]=value
        return value
    def __reduce__(self):
        return (MediaWithBytes,(self.media,self.original_bytes,self.io_config))
def eligible(loader,data):
    path=os.environ.get('P102_RASTER_PLAN')
    return bool(path and 2048<=len(data)<=32*1024**2 and
                type(loader).__name__=='ImageMediaIO' and loader.image_mode=='RGB'
                and type(loader.kwargs)is dict and not loader.kwargs
                and loader.rgba_background_color==(255,255,255)and os.path.isfile(path))
def get(loader,data,cap):
    if not eligible(loader,data):return loader.load_bytes(data)
    key=(cap,Image.MAX_IMAGE_PIXELS,len(data),sha256(data).digest())
    with lock:
        now=time.monotonic()
        while seen and (next(iter(seen.values()))[0]<=now or len(seen)>limit):
            seen.popitem(last=False)
        previous=seen.pop(key,None)
        if previous is not None and previous[0]>now:
            seen[key]=(now+ttl,previous[1])
            return DeferredImage(loader,data,previous[1])
    native=loader.load_bytes(data)
    # EXIF processing and custom image modes always use the original implementation.
    obj=native.media
    if type(native) is MediaWithBytes and native.original_bytes==data and isinstance(obj,Image.Image) and obj.mode=='RGB':
        try:
            if obj.getexif():return native
        except Exception:
            return native
        if native.io_config not in (None,{'image_mode':'RGB','rgba_background_color':(255,255,255)}):return native
        with lock:
            seen[key]=(time.monotonic()+ttl,copy.deepcopy(native.io_config))
            seen.move_to_end(key)
            while len(seen)>limit:seen.popitem(last=False)
    return native

