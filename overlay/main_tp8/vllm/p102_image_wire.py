"""Lossless transport of repeated image data for the private SSH connection.
Authenticated frames are reconstructed and compared byte-for-byte by digest
before the original ASGI request is invoked. No placeholder reaches vLLM.
An optional tier for repeated blocks in long image requests uses a per-process
AES-GCM key. No content or decryption key is persisted.
"""
import asyncio,hashlib,hmac,os,struct,time,re,logging
from collections import OrderedDict
from pathlib import Path
BASE='/_r18_transport'
METHODS=('/v1/chat/completions','/v1/responses','/tokenize')
MAX=256<<20
FRAME_MAX=MAX+(1<<20)
CACHE_LIMIT=256<<20
TIMEOUT=600
HEAD=b'x-r18-frame'
PROOF=b'x-r18-proof'
# Additional lossless compression of a single authenticated frame. No shared
# dictionary and no header material. R18 verifies the original body digest too.
import ctypes as _ct,sys as _sys
_MAX_PACK=96*1024**2
def _decoder6():
    try:
        path='libbrotlidec.so.1' if _sys.platform.startswith('linux')else'/opt/homebrew/lib/libbrotlidec.dylib'
        fn=_ct.CDLL(path).BrotliDecoderDecompress
        fn.argtypes=[_ct.c_size_t,_ct.c_void_p,_ct.POINTER(_ct.c_size_t),_ct.c_void_p]
        fn.restype=_ct.c_int
        return fn
    except (OSError,AttributeError):return None
_br6=_decoder6()
def _plain6(data):
    if not data.startswith(b'MM06'):return data
    if _br6 is None or len(data)<10:raise ValueError('no support')
    size=struct.unpack_from('>I',data,4)[0]
    if not (len(data)<size<=_MAX_PACK and size>=131072):raise ValueError('bounds')
    buf=_ct.create_string_buffer(size);out=_ct.c_size_t(size)
    packed=data[8:]
    if _br6(len(packed),_ct.c_char_p(packed),_ct.byref(out),buf)!=1 or out.value!=size:raise ValueError('codec')
    if buf[:4]!=b'MM01':raise ValueError('nested')
    return buf.raw
"""Pure frame handling. Each compressed frame uses at most the current
request, and is only accepted after middleware authenticates its HMAC.
An earlier byte span may be consumed only if the whole span already exists.
No prompt, picture or network access of its own."""
import base64,ctypes as _c47,sys as _s47,struct as _sct47,re as _re47
_BOUND47=96*1024*1024
_REVERSE47=bytes(int(format(x,'08b')[::-1],2)for x in range(256))
def _lib47():
    try:
        if _s47.platform=='darwin':src='/opt/homebrew/opt/zstd/lib/libzstd.1.dylib'
        elif _s47.platform=='linux':src='/lib/x86_64-linux-gnu/libzstd.so.1'
        else:return None
        src=_c47.CDLL(src)
        size,check,unpack=src.ZSTD_getFrameContentSize,src.ZSTD_findFrameCompressedSize,src.ZSTD_decompress
        size.argtypes=check.argtypes=[_c47.c_void_p,_c47.c_size_t]
        size.restype=_c47.c_uint64;check.restype=_c47.c_size_t
        unpack.argtypes=[_c47.c_void_p,_c47.c_size_t,_c47.c_void_p,_c47.c_size_t];unpack.restype=_c47.c_size_t
        return size,check,unpack
    except (OSError,AttributeError,ValueError):return None
_z47=_lib47()
def _undo47(data,limit,msb):
    at=4
    if not 16<=len(data)<=limit+16:raise ValueError('packed size')
    size=_sct47.unpack_from('<I',data)[0]
    if size>limit or size<40:raise ValueError('window size')
    dst=bytearray(size)
    cur=0;seen=0
    while True:
        if at+12>len(data):raise ValueError('truncated')
        literal,n,d=_sct47.unpack_from('<III',data,at);at+=12
        if at+literal>len(data)or cur+literal+n>size:raise ValueError('span')
        if literal:
            dst[cur:cur+literal]=data[at:at+literal]
            cur+=literal;at+=literal
        if n==0:
            if d or cur!=size or at!=len(data):raise ValueError('tail')
            break
        if n<14 or d<8*n or d>8*cur or seen>=3000000:raise ValueError('reference')
        j,bit=divmod(cur*8-d,8);seen+=1
        if bit:
            x=int.from_bytes(dst[j:j+n+1],'little')>>bit
            dst[cur:cur+n]=x.to_bytes(n+1,'little')[:n]
        else:dst[cur:cur+n]=dst[j:j+n]
        cur+=n
    if msb:dst=dst.translate(_REVERSE47)
    if dst[:4]!=b'MM01':raise ValueError('nested')
    return dst
def _restore47(src,total):
    if not 40<=len(src)<=total<=_BOUND47:raise ValueError('extent')
    out=bytearray(src[:40])
    k=40;chunks=0;got=0
    while k<len(src):
        if k+5>len(src)or chunks>=1100:raise ValueError('header')
        mode,n=_sct47.unpack_from('>BI',src,k)
        end=k+5+n
        if not n or end>len(src)or mode>5:raise ValueError('block')
        chunks+=1
        if mode==5:
            prefix=src[k+5]
            if not 14<=prefix<=32 or n<=prefix+1 or got>=384:raise ValueError('prefix')
            a=k+6+prefix
            if not _re47.fullmatch(rb'data:image/(?:jpeg|jpg|webp|png|gif);base64,',src[k+6:a],flags=_re47.I):
                raise ValueError('kind')
            length=prefix+4*((end-a+2)//3)
            if not 2048<=length or len(out)+5+length>total:raise ValueError('output')
            out.extend(_sct47.pack('>BI',1,length));out.extend(src[k+6:a])
            out.extend(base64.b64encode(memoryview(src)[a:end]))
            got+=1
        else:
            if len(out)+5+n>total:raise ValueError('size')
            out.extend(memoryview(src)[k:end])
        k=end
    if got<1 or len(out)!=total:raise ValueError('length')
    return bytes(out)
def _decode47(data):
    if _z47 is None or len(data)<22 or data[:4]!=b'MM47':raise ValueError('support')
    limit,msb=_sct47.unpack_from('>IB',data,4)
    if limit>_BOUND47 or not len(data)<limit or msb>1:raise ValueError('limits')
    sizefn,check,unpack=_z47
    payload=data[9:]
    raw=_c47.c_char_p(payload)
    size=sizefn(raw,len(payload))
    if size>limit+16 or size<16 or check(raw,len(payload))!=len(payload):raise ValueError('frame')
    buf=_c47.create_string_buffer(size)
    if unpack(buf,size,raw,len(payload))!=size:raise ValueError('decode')
    del payload,raw
    return _restore47(_undo47(buf.raw,limit,msb),limit)


# Optional, packet-local transform. Only called after HMAC verification.
# The helper runs in a separate process. It accepts no filesystem paths.
import stat as _stat65, subprocess as _proc65, threading as _thread65, sys as _sys65
_POOL65=_thread65.BoundedSemaphore(2)
class _Unavailable65(Exception):pass
def _tool65():
    if _sys65.platform=='darwin':
        p=Path(__file__).resolve().with_name('symbols65')
        want='f065acb51df28b8d187f196ee3c653f8b20c65c98c9a4c82b3e15ca9159d21e9'
    elif _sys65.platform=='linux':
        p=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/restore65')
        want='3f5b77e49f0761ea0442cbd95b20456ac232eafdfc531c26157b49ab27a9e108'
    else:return None
    try:
        m=p.lstat()
        if (p.resolve()!=p or not _stat65.S_ISREG(m.st_mode)or m.st_uid!=os.getuid()
            or m.st_nlink!=1 or _stat65.S_IMODE(m.st_mode)!=0o700 or not 0<m.st_size<4*1024**2):return None
        if hashlib.sha256(p.read_bytes()).hexdigest()==want:return p
    except (OSError,ValueError):pass
    return None
_SUPPORT65=_tool65()is not None
def _decode65(data):
    if len(data)<25 or data[:4]!=b'MM65':raise ValueError('unsupported frame')
    plain,raw=struct.unpack_from('>II',data,4)
    if not 524288<=plain<=_BOUND47 or not len(data)<plain or not 40<=raw<=plain:raise ValueError('packet dimensions')
    exe=_tool65()
    if not exe or not _POOL65.acquire(timeout=.5):raise _Unavailable65()
    try:
        try:
            p=_proc65.run([str(exe),'expand'],input=memoryview(data)[8:],stdout=_proc65.PIPE,
                stderr=_proc65.DEVNULL,cwd='/',env={},timeout=12,close_fds=True,check=False)
        except (OSError,_proc65.TimeoutExpired):raise _Unavailable65()from None
        if p.returncode<0:raise _Unavailable65()
        if p.returncode or len(p.stdout)!=raw or p.stdout[:4]!=b'MM01':raise ValueError('invalid body')
        return _restore47(p.stdout,plain)
    finally:_POOL65.release()

class Missing(Exception):pass
class Pictures:
 def __init__(self,limit=CACHE_LIMIT,ttl=TIMEOUT):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    self.box=AESGCM(AESGCM.generate_key(bit_length=256))
    self.limit=limit;self.ttl=ttl;self.total=0;self.stored=OrderedDict();self.timer=None
 def compact(self):
    now=time.monotonic()
    while self.stored:
        k=next(iter(self.stored))
        if self.total<=self.limit and self.stored[k][0]>now:break
        self.total-=len(self.stored.popitem(last=False)[1][1])
 def expire(self):
    self.timer=None;self.compact()
    if self.stored:self.observe()
 def observe(self):
    if self.timer is None and self.stored:
        when=max(1.,next(iter(self.stored.values()))[0]-time.monotonic())
        self.timer=asyncio.get_running_loop().call_later(when,self.expire)
 def unpack(self,data):
    self.compact()
    if len(data)<40 or data[:4]!=b'MM01':raise ValueError('format')
    wanted=data[4:36];size=struct.unpack_from('>I',data,36)[0]
    if not 0<size<=MAX:raise ValueError('size')
    out=[];inc=OrderedDict();count=hits=0
    at=40;total=0
    while at<len(data):
        if at+5>len(data):raise ValueError('truncated header')
        kind,n=struct.unpack_from('>BI',data,at);at+=5
        if n>size or at+n>len(data):raise ValueError('truncated data')
        chunk=data[at:at+n];at+=n
        if kind in (1,3):
            if kind==1:
                if n<2048 or not chunk[:16].lower().startswith(b'data:image/'):raise ValueError('format')
            elif not 32768<=n<=262144:raise ValueError('block length')
            k=bytes((kind,))+hashlib.sha256(chunk).digest()
            inc[k]=chunk;count+=1
        elif kind in (2,4):
            if n!=32:raise ValueError('reference')
            k=bytes((kind-1,))+chunk
            if k in inc:chunk=inc[k]
            elif k in self.stored:
                sealed=self.stored[k][1]
                try:chunk=self.box.decrypt(sealed[:12],sealed[12:],k)
                except Exception:raise Missing() from None
            else:raise Missing()
            inc[k]=chunk;hits+=1;count+=1
        elif kind!=0:raise ValueError('tag')
        total+=len(chunk)
        if count>512 or total>size or len(out)>1100:raise ValueError('limits')
        out.append(chunk)
    if not count or total!=size or (not any(k[0]==1 for k in inc) and size<131072):raise ValueError('length')
    original=b''.join(out)
    if not hmac.compare_digest(wanted,hashlib.sha256(original).digest()):raise ValueError('digest')
    now=time.monotonic()
    for k,value in inc.items():
        prior=self.stored.pop(k,None)
        if prior is None:
            iv=os.urandom(12)
            sealed=iv+self.box.encrypt(iv,value,k)
            self.total+=len(sealed)
        else:
            sealed=prior[1]
        self.stored[k]=(now+self.ttl,sealed)
    self.compact();self.observe()
    return original,count,hits
class ImageWire:
 def __init__(self,app):
    self.app=app
    self.frames=Pictures()
    self.key=None;self.used=set();self.seq=0
    path=os.getenv('P102_WIRE_KEY')
    if path:
        f=Path(path)
        if f.is_file() and not f.is_symlink() and not(f.stat().st_mode&0o077) and f.stat().st_uid==os.getuid():
            key=f.read_bytes()
            if len(key)==32:self.key=key
 async def __call__(self,scope,receive,send):
    route=scope.get('path','')
    if scope['type']!='http' or not route.startswith(BASE+'/'):
        return await self.app(scope,receive,send)
    path=route[len(BASE):];headers=dict(scope.get('headers',[]))
    signature=headers.get(HEAD,b'')
    def proof(mark):
        return hmac.new(self.key,signature+b'/'+mark,hashlib.sha256).hexdigest().encode()
    async def reject(code,marker=None):
        h=[(b'content-type',b'application/json'),(b'cache-control',b'no-store')]
        if marker:h.append((PROOF,proof(marker)))
        await send(dict(type='http.response.start',status=code,headers=h))
        await send(dict(type='http.response.body',body=b'{"error":"transport unavailable"}'))
    if self.key is None or path not in METHODS or scope.get('method')!='POST' or len(signature)!=64:
        return await reject(404)
    pieces=[];size=0
    while True:
        event=await receive()
        if event['type']=='http.disconnect':return
        if event['type']!='http.request':return await reject(400)
        q=event.get('body',b'');pieces.append(q);size+=len(q)
        if size>FRAME_MAX:return await reject(413)
        if not event.get('more_body',False):break
    data=b''.join(pieces);pieces.clear();q=None;event=None
    check=hmac.new(self.key,path.encode()+b'\0',hashlib.sha256);check.update(data)
    if not hmac.compare_digest(signature,check.hexdigest().encode()):return await reject(403)
    try:
        if data.startswith(b'MM65'):data=await asyncio.to_thread(_decode65,data)
        elif data.startswith(b'MM47'):data=await asyncio.to_thread(_decode47,data)
        elif data.startswith(b'MM06'):data=await asyncio.to_thread(_plain6,data)
        raw,count,hits=self.frames.unpack(data)
    except _Unavailable65:return await reject(415,b'before65')
    except Missing:return await reject(412,b'miss')
    except ValueError:return await reject(400,b'invalid')
    data=None
    forwarded=[(k,v)for k,v in scope['headers'] if k not in (HEAD,PROOF,b'content-length',b'content-type',b'transfer-encoding')]
    forwarded.extend([(b'content-type',b'application/json'),(b'content-length',str(len(raw)).encode())])
    handoff=dict(scope,path=path,raw_path=path.encode(),headers=forwarded)
    async def serve():
        nonlocal raw
        if raw is not None:
            block=raw;raw=None
            return dict(type='http.request',body=block,more_body=False)
        return await receive()
    async def reply(e):
        if e['type']=='http.response.start':
            e=dict(e,headers=list(e.get('headers',[]))+[(PROOF,proof(b'ok')),(b'x-r18-prefix',b'3'),(b'x-r18-br',b'1' if _br6 is not None else b'0'),(b'x-r18-lossless',b'47'if _z47 is not None else b'0'),(b'x-r18-symbols',b'65' if _SUPPORT65 else b'0')])
        await send(e)
    return await self.app(handoff,serve,reply)

