"""Compile independent TP8 row exchange and a differential harness."""
import hashlib
import subprocess
import sys
from build348 import LAB, E, edit, source


def make():
    source("link.h","140087b838cdf7377c6a6b4acc37b1ba0fc76d69b32e9e67ecba5dd7414cc6ab")
    original = LAB.parent/"route310/bulk339.cu"
    assert hashlib.sha256(original.read_bytes()).hexdigest()=="4e70cdc8d77f4fe0363b9154a691bb10566ffb725972211f71beb88817a576ae"
    raw = original.read_text()
    raw = raw[:raw.index("template<int M,int N,int R,int S,int P,int E,int U0>")]
    raw = raw.replace("namespace dense339", "namespace dense380")
    raw = edit(raw, "    int lane=threadIdx.x&31;", """    int lane=threadIdx.x&31;
    int blocks=((m+15)/16)*kb;
    a+=blockIdx.z*m*kb*8;
    scale+=blockIdx.z*m*kb;
    result+=blockIdx.z*blocks*32;
    ex+=blockIdx.z*blocks*8;""")
    raw = edit(raw, "    constexpr int mr=16*M,nc=16*N;", """    constexpr int mr=16*M,nc=16*N;
    int blocks=((m+15)/16)*kb;
    xp+=blockIdx.z*blocks*32;
    sp+=blockIdx.z*blocks*8;
    w+=blockIdx.z*(n/16)*kb*32;
    ws+=blockIdx.z*(n/16)*kb*8;
    out+=blockIdx.z*m*n;""")
    raw += "}\n" + (LAB/"row380.cuh").read_text()
    (LAB/"row380.cu").write_text(raw)
    return raw


def build(test):
    make()
    cu = ["/usr/local/cuda/bin/nvcc","-std=c++17","-O3","-arch=sm_89",
          "-Xcompiler=-fPIC","-I"+str(E)]
    for cmd in [cu+["-c","row380.cu","-o","row380.o"],
                cu+["--shared","row380.o","-o","librow380.so"]]:
        subprocess.run(cmd,cwd=LAB,check=True)
    print("librow380",hashlib.sha256((LAB/"librow380.so").read_bytes()).hexdigest(),flush=True)
    if test:
        lib = LAB.parent/"route310/libbulk339.so"
        assert hashlib.sha256(lib.read_bytes()).hexdigest()=="c6a550a80aad248b202976dcac6a3b0fce8a7ce6ad7d8eb82bbc156a2b6f4019"
        subprocess.run(cu+["bench380.cu","row380.o",str(lib),str(E/"libbridge.so"),"-o","bench380"],
                       cwd=LAB,check=True)
        print("bench380",hashlib.sha256((LAB/"bench380").read_bytes()).hexdigest())


if __name__=="__main__":
    build("test" in sys.argv[1:])
