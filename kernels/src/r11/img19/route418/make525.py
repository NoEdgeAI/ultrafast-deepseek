"""Specialize the existing prefill MMA with only the real output rows.
For H=8 QK and PV do not need the upper eight A rows or upper two
accumulators. Keep every store, split, mask, epilogue and FP32 order.
The auxiliary 32-head path instead explores nearby query register counts.
"""
from san448 import A,D,P,cp
from patch454 import only
from make521 import HDR
import json,os,hashlib,subprocess,sys,inspect
os.umask(0o077)
SOURCE=D/'route310'
ORIG=SOURCE/'libmixed328.so'
INP={ORIG:'0fff91f7d643dd667edfec8750b7027320530f390be9464ed2686662709dfae7',
 SOURCE/'mixed328.cu':'868e5722f8d9de241ea781d75357e1c63f7eddab8c935e114eecbb37237a8cee',
 SOURCE/'guard328.cu':'a297ac66989816b9e1c261383eb4476debbac24912004a915678450c6ca602ea',
 SOURCE/'test328.py':'1de1ad6b351c1b320c01eb4eeae5bcc682a76dcf38346f937833955600abbe6b',
 HDR/'deepseek_v41_mixed_sparse.cuh':'15c6bee54937de7bf7531aab4a72595e79eff942410e3e6a56faf7a0dd872555',
 HDR/'deepseek_v41_epilogue.cuh':'d1b223979602bf6d466dd7538d5b1e062b561a8b7bb3bdcc96217aa99b5a357f'}
def sources():
    for p,h in INP.items():cp.exact(p,h)
PLANS={8:[(10,l,x)for x in (0,1)for l in (32,28,24,16)]+[(11,32,1),(14,32,1),(15,32,1),(10,8,1)],
       32:[(10,l,0)for l in (32,31,30,29,28,27,26,25)]+[(14,30,0),(14,32,0),(11,30,0),(15,32,0)]}
def source():
    sources()
    x=(SOURCE/'mixed328.cu').read_text()
    split=x.index('template <typename SwaSlotT, typename GlobalSlotT, bool HasGlobal, bool FuseEpilogue, int Mode>')
    end=x.index('template<int Mode>\ncudaError_t run328',split)
    body=x[split:end]
    body=only(body,'bool FuseEpilogue, int Mode>', 'bool FuseEpilogue, int Mode, int Heads, int Cached, int Trim>')
    body=only(body,'mixed328(V41AttentionParams params)','mixed525(V41AttentionParams params)')
    body=only(body,'const int valid_heads = min(kV41HeadTile, params.num_heads - head_start);',
       '''static_assert(Heads==8 || Heads==32);
  constexpr int valid_heads=Heads==8?8:16;
  constexpr int groups=valid_heads/8;''')
    body=only(body,'constexpr int cached_query_tiles = (Mode&16)?16:(Mode&8)?32:24;','constexpr int cached_query_tiles = Cached;')
    assert body.count('for (int r = 0; r < 2; ++r)')==4
    body=body.replace('for (int r = 0; r < 2; ++r)','for (int r = 0; r < groups; ++r)')
    body=only(body,'for (int i = 0; i < 4; ++i) acc[n][i] *= alpha[i / 2];','for (int i = 0; i < 2*groups; ++i) acc[n][i] *= alpha[i / 2];')
    body=only(body,'v41_load_mma_a(smem.probs, kV41PrefillRows, k, kV41HeadTile, a);',
              'v41_load_mma_a(smem.probs, kV41PrefillRows, k, valid_heads, a);')
    assert body.count('v41_mma_bf16(')==3
    body=body.replace('v41_mma_bf16(','product525<Trim>(')
    title=r'''
template<int Cut>
__device__ __forceinline__ void product525(float *acc,const uint32_t *a,const uint32_t *b){
    if constexpr(Cut){
        // Upper rows do not influence any lower product or cross lane.
        float tmp[4]={acc[0],acc[1],0.f,0.f};
        v41_mma_bf16(tmp,a,b);
        acc[0]=tmp[0];acc[1]=tmp[1];
    }else v41_mma_bf16(acc,a,b);
}
'''
    pre=x[:split]+title+body
    task=x[x.index('} // namespace\nextern "C" int global328',end):]
    task=task[:task.index('    switch(mode){')]
    task=only(task,'int global328','int global525')
    task=only(task,'    if(!q||','''    if(tokens<33||tokens>4090||offset<0||offset>4096||slots<1||ntok>1048576||
        (heads!=8&&heads!=32)||qs<1||qs>(1LL<<30)||qh<512||qh>(1LL<<25)||
        sr<528||gr<288||sr>(1LL<<24)||gr>(1LL<<24)||sis>(1LL<<28)||gis>(1LL<<28)||
        page<64||page>128||((uintptr_t(q)|uintptr_t(lse)|uintptr_t(pos)|uintptr_t(si)|uintptr_t(gi)|
        uintptr_t(sink)|uintptr_t(group)|uintptr_t(cs))&3u))return -33;
    if(!q||''')
    task+='''    dim3 grid(tokens,(heads+15)/16);
    #define GO(M,H,N,T) mixed525<int32_t,int32_t,true,true,M,H,N,T><<<grid,kV41PrefillThreads,sizeof(Stage328),stream>>>(p)
'''
    for h,arms in PLANS.items():
        task+='    if(heads==%d){switch(mode){\n'%h
        for k,(m,n,t)in enumerate(arms):task+='      case %d:GO(%d,%d,%d,%d);break;\n'%(k,m,h,n,t)
        task+='      default:return -54;}}\n'
    return (pre+task+'''    return int(cudaPeekAtLastError());
    #undef GO
}
''').encode()
def guard():
    src=(SOURCE/'guard328.cu').read_text()
    src=only(src,'int main(){','''int main(int argc,char** argv){
    assert(argc==1||(argc==2&&!strcmp(argv[1],"short")));
    assert(getenv("SM89_525")&&!strcmp(getenv("SM89_525"),"yes"));
    cudaDeviceProp info{};TRY(cudaGetDeviceProperties(&info,0));
    size_t money,all;TRY(cudaMemGetInfo(&money,&all));
    assert(money>(3300ull<<20)&&info.major==8&&info.minor==9);''')
    src='#include <cstring>\n#include <cstdlib>\n'+src
    src=only(src,'dlopen("./libmixed328.so"','dlopen("../route310/libmixed328.so"')
    src=only(src,'    int count=0;',r'''    auto second=dlopen("./libmixed525.so",RTLD_NOW|RTLD_LOCAL);assert(second);
    auto extra=reinterpret_cast<Fn>(dlsym(second,"global525"));assert(extra);
    int count=0;
    long long compared=0;''')
    src=only(src,'    for(int h:{8,32}){','''    for(int h:{8,32})for(int which=0;which<(argc==1?5:1);which++){''')
    src=only(src,'        int tokens=33,off=3,n=38,','        int tokens=33+which*4,off=3,n=tokens+5,')
    # Exercise the same mixed valid and invalid page maps on both paths.
    pat='        TRY(cudaDeviceSynchronize());\n        for(V p:'
    addition=r'''        TRY(cudaDeviceSynchronize());
        size_t sz=size_t(n)*h*512*2;
        size_t ln=tokens*h*4;
        std::vector<unsigned char> ref(sz+ln),got(sz+ln);
        auto collect=[&](unsigned char*dst){
            if(cudaMemcpy(dst,o,sz,cudaMemcpyDeviceToHost))return 1;
            if(cudaMemcpy(dst+sz,lz,ln,cudaMemcpyDeviceToHost))return 2;
            return 0;
        };
        assert(collect(ref.data())==0);
        for(int mode=0;mode<12;mode++){
            if(argc!=1 && mode!=0&&mode!=4&&mode!=8&&mode!=11)continue;
            TRY(cudaMemset(o,0xb1,sz));TRY(cudaMemset(lz,0,ln));
            TRY(extra(q,s,g,si,gi,sk,lz,ps,cs,o,stride,512,128,512,sn,gn,sp,sr,gp,gr,1,n,pg,tokens,h,off,mode,.05f,nullptr));
            TRY(cudaDeviceSynchronize());
            assert(collect(got.data())==0);
            if(got!=ref){
                fprintf(stderr,"difference h%d case%d mode%d\n",h,which,mode);return 73;
            }
            compared+=sz+ln;
        }
        for(V p:'''
    src=only(src,pat,addition)
    src=only(src,'        count++;','        count++;\\n        printf("checked525 %d %lld\\\\n",count,compared);'.replace('\\n        ','\n        ').replace('\\\\n','\\n'))
    return src.encode()
def files():
    return [('mixed525.cu',source(),'libmixed525.so',['--use_fast_math','-Xcompiler=-fPIC','-shared']),
       ('guard525.cu',guard(),'guard525',['-ldl'])]
def build():
    for f,s,t,extra in files():
        p=A/f
        if not p.exists():
            with p.open('xb')as d:d.write(s)
        assert p.read_bytes()==s and not(A/t).exists()
        cmd=['/usr/bin/nice','-n','12','/usr/local/cuda/bin/nvcc','-arch=sm_89','-std=c++17','-O3','-Xptxas=-v',
             '-I'+str(HDR),f,'-o',t]+extra
        r=subprocess.run(cmd,cwd=A,env={**os.environ,'CUDA_VISIBLE_DEVICES':''},stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=300)
        with (A/(t+'.log')).open('xb')as g:g.write(r.stdout)
        if r.returncode:print(r.stdout[:720]);raise ValueError(t)
        print(f,cp.digest(p),t,cp.digest(A/t),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':
        for f,s,t,c in files():print(f,len(s),hashlib.sha256(s).hexdigest())
    else:build()
