"""Reversible 13-bit projection layout for this checkpoint, same size as R162.
Always reconstruct BF16 for target and prefill. The optional *proposal only*
read obtains a rounded 8-bit view and the exact sparse exponent correction.
Only the scheduled proposal may call the 7-row diagnostic entry point.
No engine imports or service state.
"""
from pathlib import Path
import os,hashlib,sys,json,subprocess
from patch454 import only
A=Path(__file__).resolve().parent;D=A.parent
os.umask(0o077)
PINS={
  D/'route80/tiles162.cu':'1a146c3c02138f7d178f73680b79143f551445f653e69cb5909b759b8cec5941',
  D.parent/'mat/engine.cuh':'3bce4489121e35c6c71fe772597e8e477213c78f058accef5959770eb8ced6d4',
  D.parent/'mat/unpack.cuh':'cb494ac4e739c5f580f10660a57e3f6e46b422b53607cda18b10a3a481f5d49a'}
def check():
    for p,h in PINS.items():
        assert p.resolve()==p and p.is_file() and p.stat().st_uid==os.getuid()
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h
def build():
    check()
    src=(D/'route80/tiles162.cu').read_text().replace('tiles162','planes513')
    src=only(src,'    Packet12 packets[320];','    uint2 high[320*32];\n    U low[320*32];')
    src=only(src,'Packet12*q=tile.packets;U*header=tile.map;','U*header=tile.map;')
    src=only(src,'ctrl|=(((t>>8)&0x00070007u)|((t>>12)&0x00080008u))<<(4*j);',
       '''ctrl|=(t&0x000f000fu)<<(4*j);
        b[j]=((t>>4)&0x007f007fu)|((t>>8)&0x00800080u);''')
    src=only(src,'q[local].low[lane]=','tile.high[local*32+lane]=')
    src=only(src,'q[local].ctrl[lane]=ctrl;','tile.low[local*32+lane]=ctrl;')
    i=src.index('template<bool late>');j=src.index('    if(!late||idx)',i)
    src=src[:i]+r'''template<bool late,int Mid>
__device__ __forceinline__ uint4 decode(const Tile*__restrict__ plane,int pos,U idx,
              const unsigned char*__restrict__ extra){
    int lane=pos&31;
    uint2 data=plane->high[pos];
    U control;
    if constexpr(Mid<0)control=plane->low[pos];
    uint4 r;U* v=(U*)&r;
    #pragma unroll
    for(int j=0;j<4;j++){
        U high=(j<2?data.x:data.y)>>((j&1)*8);
        U sign=(high<<8)&0x80008000u;
        U coarse=(high<<4)&0x07f007f0u;
        U exp=0x38003800u;
        U fine;
        if constexpr(Mid<0)fine=(control>>(4*j))&0x000f000fu;
        else fine=U(Mid)*0x00010001u;
        v[j]=sign|exp|coarse|fine;
    }
'''+src[j:]
    src=only(src,'decode<false>(tile.packets+local,lane,ix,tile.extra)','decode<false,-1>(&tile,local*32+lane,ix,tile.extra)')
    src=only(src,'template<int R,int V>','template<int R,int V,int Mid>')
    src=only(src,'const Packet12*q=tiles[tile].packets;','const Tile*q=tiles+tile;')
    src=only(src,'decode<(V&1)>(q+p,l,ix,extra)','decode<(V&1),Mid>(q,p*32+l,ix,extra)')
    src=only(src,'decode<(V&1)>(q+j,l,header[j],extra)','decode<(V&1),Mid>(q,j*32+l,header[j],extra)')
    src=only(src,'__global__ void restore(', 'template<int Mid>__global__ void restore(')
    src=only(src,'decode<false>(packed[tile].packets+k,lane,packed[tile].map[k],packed[tile].extra)','decode<false,Mid>(packed+tile,k*32+lane,packed[tile].map[k],packed[tile].extra)')
    src=only(src,'planes513::restore<<<','planes513::restore<-1><<<')
    src=only(src,'planes513::full<32,2><<<','planes513::full<32,2,-1><<<')
    src+=r'''
// No ability to invoke a rounded read through the target's project15 or
// expand15 entry points. Destination buffers have the full original widths.
extern "C" int recover513(const Tile*packed,unsigned*out,int valid,int mid,cudaStream_t st){
    if(!packed||!out||(valid!=16384 && valid!=14592)||uintptr_t(packed)%128||uintptr_t(out)%16)return -74;
    #define R513(M) case M:planes513::restore<M><<<81920,128,0,st>>>(packed,out,valid);break
    switch(mid){R513(7);R513(8);default:return -77;}
    return int(cudaPeekAtLastError());
}
extern "C" int test513(const unsigned*x,const Tile*q,BF*y,int m,int valid,int choice,cudaStream_t st){
    if(!x||!q||!y||m<2||m>8||(valid!=16384&&valid!=14592)||uintptr_t(q)%128||
       ((uintptr_t(x)|uintptr_t(y))&15)||choice<0||choice>17||(choice>=6&&m!=7))return -83;
    #define S513(K,R,V,M) case K:planes513::full<R,V,M><<<1024,32,0,st>>>(x,q,y,m,valid,16384);break
    #define P513(K,M) S513(K,16,2,M);S513(K+1,32,2,M);S513(K+2,16,3,M);S513(K+3,32,3,M);S513(K+4,16,0,M);S513(K+5,32,0,M)
    switch(choice){P513(0,-1);P513(6,7);P513(12,8);default:return -84;}
    return int(cudaPeekAtLastError());
}
'''
    return src.encode()
def full(x):
    hi=((x>>4)&127)|((x>>8)&128)
    flag=(~x>>11)&1
    approx=(hi&127)<<4|(hi&128)<<8|0x3800
    approx^=flag<<11
    return approx|(x&15),approx|7,approx|8
def proof():
    n=0;seen=set()
    for sign in (0,32768):
        for i in range(4096):
            v=sign|0x3000|i
            near,a,b=full(v)
            assert v==near and a==v//16*16+7 and b==v//16*16+8
            assert v>>7==a>>7==b>>7
            n+=1;seen.add(near)
    assert n==8192==len(seen)
    print('verified representable words',n,flush=True)
def compile():
    proof();q=build()
    f=A/'planes513.cu'
    if not f.exists():
        with f.open('xb')as out:out.write(q)
    assert q==f.read_bytes()
    lib=A/'libplanes513.so';assert not lib.exists()
    res=subprocess.run(['/usr/bin/nice','-n','10','/usr/local/cuda/bin/nvcc','-std=c++17','-arch=sm_89','-O3',
      '-shared','-Xcompiler=-fPIC','-Xptxas','-v','planes513.cu','-o',str(lib)],cwd=A,
      env={**os.environ,'CUDA_VISIBLE_DEVICES':''},stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=152)
    with (A/'nvcc513.log').open('xb')as log:log.write(res.stdout)
    assert res.returncode==0
    print(hashlib.sha256(q).hexdigest(),hashlib.sha256(lib.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':proof();print(len(build()))
    else:compile()
