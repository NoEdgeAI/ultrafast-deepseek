"""SM89 score paths using shared key fragments and butterfly reductions."""
import hashlib
import subprocess
from checkpoint import LAB
from patch350 import edit
from build354 import source


def build():
    raw=source()
    a=raw.index('extern "C" int guarded354(')
    b=raw.index("        switch(option)",a)
    end=raw.index("        fallback317",b)
    code=raw[:a]+(LAB/"score389.cuh").read_text()+"\n"
    code+=edit(raw[a:b],"int guarded354(","int guarded389(")
    code+="        switch(option){\n"
    for mode in range(24):
        style=mode//8
        rows=1+mode//4%2
        warps=(2,4)[mode//2%2]
        tile=(16,32)[mode%2]
        height=warps*rows
        cols=tile*16
        template=f"{warps},{tile},{rows},{style}"
        grid=f"dim3((rows+{height-1})/{height},(count+{cols-1})/{cols})"
        code+=f"        case {mode}: gate317::grouped389<{template}><<<{grid},{32*warps},0,st>>>(p,z,offset,count,masks);break;\n"
    code+="        }\n"+raw[end:]
    return code


if __name__=="__main__":
    code=build()
    p=LAB/"score389.cu"
    p.write_text(code)
    lib=LAB/"libscore389.so"
    proc=subprocess.run(["/usr/local/cuda/bin/nvcc","-std=c++17","-O3","-arch=sm_89",
                   "-Xcompiler=-fPIC","-Xptxas=-v","--shared",str(p),"-o",str(lib)],
                   capture_output=True,text=True)
    (LAB/"score389.build").write_text(proc.stderr)
    if proc.returncode:
        print(proc.stderr[:1382])
        proc.check_returncode()
    print(hashlib.sha256(lib.read_bytes()).hexdigest())
