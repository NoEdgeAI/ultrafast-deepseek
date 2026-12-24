"""Keep the rank ordering and two stream-copy sizes from R387 mode 1."""
import subprocess
from build365 import PAIR
from build384 import benchmark
from checkpoint import LAB,exact,digest
from patch350 import edit


def pair():
    exact(PAIR,"fab81b14fe5d04e4e2c3d13eff158171a55251c377f0e4b0b6f0698fc8802453")
    text=PAIR.read_text().replace("notify","signal391").replace("await_value","wait391")
    text=edit(text,"struct Context {",'#include "watch391.h"\nstruct Context {Watch391* guard;')
    text=edit(text," *out=v;", """ try{v->guard=new Watch391(reinterpret_cast<Header*>(ptr));}
 catch(...) {
    cudaStreamDestroy(v->rx);cudaEventDestroy(v->tx);cudaEventDestroy(v->rec);
    cudaHostUnregister(ptr);delete v;return -12;
 }
 *out=v;""")
    text=edit(text," CHECK(cudaHostUnregister(v->h));delete v;"," delete v->guard;\n CHECK(cudaHostUnregister(v->h));delete v;")
    return text+"\n"+(LAB/"stream391.cuh").read_text()


def bench():
    text=benchmark()
    text=edit(text,'./libpair384.so','./libpair391.so')
    text=edit(text,"using Duplex=int(*)(void*,void*,void*,void*,void*,int,int,cudaStream_t);",
                "using Duplex=Original;")
    text=edit(text,'dlsym(d.runtime,"exchange384")','dlsym(d.runtime,"raw391")')
    text=edit(text,'duplex(d.context,x,y,d.packed,d.received,2*n,chunk,d.send)',
             'duplex(d.context,x,y,2*n,chunk,d.send)')
    a=text.index("    if(mode==0 || mode==3)")
    b=text.index("    long long checked=0;",a)
    text=text[:a]+"""    schemes.emplace_back(1,2048);
"""+text[b:]
    text=edit(text,"        TRY(release(d.context));",
            """        auto good=reinterpret_cast<int(*)(void*)>(dlsym(d.runtime,"healthy391"));
        assert(good && good(d.context));
        TRY(release(d.context));""")
    return edit(text,"validated384 %lld","validated391 %lld")


def build():
    (LAB/"pair391.cu").write_text(pair())
    (LAB/"bench391.cu").write_text(bench())
    cu=["/usr/local/cuda/bin/nvcc","-O3","-std=c++17","-arch=sm_89","-Xcompiler=-fPIC"]
    subprocess.run(["g++","-std=c++17","-O3","-pthread","check391.cpp","-o","check391"],cwd=LAB,check=True)
    result=subprocess.check_output(["./check391"],cwd=LAB,text=True)
    assert result.strip()=="watch391 passed 4 cases"
    (LAB/"check391.log").write_text(result)
    subprocess.run(cu+["--shared","pair391.cu","-lcuda","-lpthread","-o","libpair391.so"],cwd=LAB,check=True)
    subprocess.run(cu+["bench391.cu","-o","bench391","-ldl"],cwd=LAB,check=True)
    for name in ("libpair391.so","bench391"):
        print(name,digest(LAB/name),flush=True)


if __name__=="__main__":
    build()
