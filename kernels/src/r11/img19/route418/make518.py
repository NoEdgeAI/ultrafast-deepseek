"""Gate one proposal projection from a static graph. The two kernels are
inlined from the checked R513 layout. Only one switch is read by each CTA.
A detached binary exercises graph capture, replay and every valid prefix.
"""
from pathlib import Path
import os,hashlib,sys,json,subprocess
from patch454 import only
import safe513,make513
from san448 import A,cp
os.umask(0o077)
def build():
    safe513.accepted()
    cp.exact(A/'lock515.json','0c1b739dfb9ed8148073cafd239f87d699e97e36c9c20c357aed0e710c9b0f12')
    assert json.loads((A/'lock515.json').read_bytes())['algorithm']==12
    s=make513.build().decode()
    s=s[:s.index('template<int Mid>__global__ void restore')]
    s=only(s,'template<int R,int V,int Mid>__global__ __launch_bounds__(32)',
             'template<int R,int V,int Mid>__device__ __forceinline__')
    s=s.replace('planes513','dispatch518')
    s+=r'''
__global__ __launch_bounds__(32) void choose(const U*__restrict__ x,const Tile*__restrict__ w,
                  BF*__restrict__ out,const U*__restrict__ mode,int valid){
    // The setting belongs to the request. Never update during a graph replay.
    U enabled=threadIdx.x==0?mode[0]:0;
    enabled=__shfl_sync(0xffffffffu,enabled,0);
    if(enabled==1u)full<16,2,8>(x,w,out,7,valid,16384);
    else full<32,2,-1>(x,w,out,7,valid,16384);
}
}
extern "C" int route518(const unsigned*x,const dispatch518::Tile*w,BF*out,const unsigned*gate,
                       int rows,int valid,int cols,cudaStream_t st){
    if(!x||!w||!out||!gate||rows!=7||(valid!=14592&&valid!=16384)||cols!=16384)return -151;
    if((uintptr_t(w)%128)||((uintptr_t(x)|uintptr_t(out))&15)||(uintptr_t(gate)%4))return -152;
    if(uintptr_t(x)==uintptr_t(out)||uintptr_t(w)==uintptr_t(out)||uintptr_t(out)==uintptr_t(gate))return -153;
    dispatch518::choose<<<1024,32,0,st>>>(x,w,out,gate,valid);
    return int(cudaPeekAtLastError());
}
'''
    return s.encode()
def checker():
    src=(A/'trim514.cu').read_text()
    src=only(src,'    V old=dlopen(','''    V change=dlopen("./libroute518.so",RTLD_NOW|RTLD_LOCAL);assert(change);
    auto route=(int(*)(V,V,V,V,int,int,int,S))dlsym(change,"route518");assert(route);
    V old=dlopen(''')
    src=only(src,'    std::mt19937 gen',r'''    // err is reused as the single scalar selector only while no packing is in flight.
    assert(route(left,p,ob,err,8,16384,W,s)==-151);
    assert(route(left,p,ob,err,7,16160,W,s)==-151);
    assert(route(left,p,ob,err,7,16384,W-16,s)==-151);
    assert(route(left,p+16,ob,err,7,16384,W,s)==-152);
    assert(route(left,p,ob+1,err,7,16384,W,s)==-152);
    assert(route(left,p,left,err,7,16384,W,s)==-153);
    int played=0;
    std::mt19937 gen''')
    # Alternate zero and one on the *same* graph. Reference arrays are generated
    # using the original projection on separately reconstructed exact weights.
    src=only(src,'        int valid=off==1568?14592:W;',r'''        int valid=off==1568?14592:W;
        std::vector<H> reference0,reference8;''')
    src=only(src,'                int first=mid==7?',r'''                if(m==7&&mid!=7){
                    OK(cudaStreamSynchronize(s));
                    if(mid==0)reference0=a;
                    if(mid==8)reference8=a;
                }
                int first=mid==7?''')
    src=only(src,'    }\n    // A source outside',r'''        assert(!reference0.empty()&&reference0.size()==reference8.size()&&reference0!=reference8);
        OK(cudaStreamSynchronize(s));
        cudaGraph_t graph=nullptr;
        cudaGraphExec_t active=nullptr;
        OK(cudaMemsetAsync(err,0,8,s));
        OK(route(left,p+off*8320,ob+PAD,err,7,valid,W,s));
        OK(cudaStreamSynchronize(s));
        OK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        OK(route(left,p+off*8320,ob+PAD,err,7,valid,W,s));
        OK(cudaStreamEndCapture(s,&graph));
        OK(cudaGraphInstantiate(&active,graph,nullptr,nullptr,0));
        for(unsigned code:std::vector<unsigned>{0,1,1,0,2,1,0,0xffffffffu}){
            OK(cudaMemcpyAsync(err,&code,4,cudaMemcpyHostToDevice,s));
            OK(cudaMemsetAsync(ob,0x53,b.size()*2,s));
            OK(cudaGraphLaunch(active,s));
            OK(cudaMemcpyAsync(b.data(),ob,b.size()*2,cudaMemcpyDeviceToHost,s));
            OK(cudaStreamSynchronize(s));
            if((code==1?reference8:reference0)!=b)return 83;
            played++;
        }
        OK(cudaGraphExecDestroy(active));
        OK(cudaGraphDestroy(graph));
    }
    // A source outside''')
    src=only(src,'    printf("checked513 ',r'''    printf("replayed518 %d\n",played);
    printf("checked513 ''')
    return src.encode()
def build_files():
    return [('route518.cu',build(),'libroute518.so',['-shared','-Xcompiler=-fPIC']),
            ('guard518.cu',checker(),'guard518',['-ldl'])]
def compile_all():
    for f,b,out,args in build_files():
        p=A/f
        if not p.exists():
            with p.open('xb')as w:w.write(b)
        assert p.read_bytes()==b and not (A/out).exists()
        cmd=['/usr/bin/nice','-n','10','/usr/local/cuda/bin/nvcc','-std=c++17','-arch=sm_89','-O3','-Xptxas','-v',f,'-o',out]+args
        res=subprocess.run(cmd,cwd=A,env={**os.environ,'CUDA_VISIBLE_DEVICES':''},timeout=158,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        with (A/(out+'.log')).open('xb')as w:w.write(res.stdout)
        if res.returncode:print(res.stdout[:460]);raise ValueError(out)
        print(f,cp.digest(p),out,cp.digest(A/out))
if __name__=='__main__':
    if sys.argv[1]=='check':
        for f,b,t,a in build_files():print(f,len(b),t)
    else:compile_all()
