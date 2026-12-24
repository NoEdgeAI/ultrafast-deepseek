"""Test continuous D2H across adjacent pairs on the recorded 4090-row shape."""
import hashlib
import re
import subprocess
from build348 import inputs, edit, LAB, E


def sources():
    shared = inputs()
    gpu = shared["async348.cu"]
    cpu = shared["host348.cpp"].replace("cpu_start348", "cpu_start357").replace("cpu_release348", "cpu_release357")
    # The device-side handshake stream serializes all generations. Return both
    # segments on the completion stream only for consumers that wait on the
    # event for the same segment before issuing its next version.
    gpu = edit(gpu, "if (part==1 && (!completion || completion==stream)) return -4;",
               """if (part && (!completion || completion==stream)) return -4;""")
    gpu = edit(gpu, "part==1 ? completion : stream", "part ? completion : stream")
    for name in ("handshake", "gpu_add", "create_pipe", "release_pipe", "paired"):
        gpu = gpu.replace(name+"348", name+"357")
    test = (LAB/"pair348.cu").read_text()
    test = edit(test, "extern \"C\" void* create_pipe348();",
        """extern "C" void* create_pipe357();
extern "C" void release_pipe357(void*);
extern "C" int paired357(void*,void*,void*,void*,void*,int,int,int,int,cudaStream_t,void*,int,int,cudaStream_t);
extern "C" void* create_pipe348();""")
    test = edit(test, "void *region, *stock, *test;", "void *region, *stock, *test, *both;")
    test = edit(test, "        d.test=create_pipe348();", """        d.test=create_pipe348();
        d.both=create_pipe357();
        if (!d.both) return 6;""")
    test = edit(test, "        release_pipe348(d.test);", """        release_pipe348(d.test);
        release_pipe357(d.both);""")
    test = edit(test, "    } else {\n        CUDA(paired348", """    } else if (c.choice==2) {
        CUDA(paired357(x,y,d.region,host,d.seq,r,bytes,stride,c.workers,d.send,d.both,c.chunk,j+1,d.first));
        result=d.first;
    } else {
        CUDA(paired348""")
    # Separate event per in-flight receive. The captured graph joins all
    # streams through its last receive, including sends for the second lane.
    test = edit(test, "        if (!j) result=d.first;", "        if (j==0) result=d.first;")
    pos = test.index("    std::vector<Options> list =")
    end = test.index("    int trial=0;", pos)
    test = test[:pos] + """    std::vector<Options> list = {{0,24,2048*1024,1},{1,24,5120*1024,1}};
    if (mode==0 || mode==3) list.push_back({2,24,5120*1024,1});
    if (mode==1 || mode==2) {
        for (int k: {1536,2048,2560,3072,4096,5120,6144})
            list.push_back({2,24,k*1024,1});
    }
    if (mode==4) {
        for (int n: {16,20,24,28,32}) for (int k: {3072,4096,5120})
            list.push_back({2,n,k*1024,1});
    }
    if (mode==5) {
        for (int k: {3072,4096,5120}) list.push_back({2,24,k*1024,1});
    }
""" + test[end:]
    test = edit(test, "if (mode==2) costs={0,1100,1900,2800,3500,4150};",
                "if (mode==2) costs={0,1100,1900,2550,3125};")
    test = edit(test, "if (mode==3) costs={1200,2400};",
                "if (mode==3) costs={0,850,1530,1900,2350,3130,4620};")
    test = edit(test, "if (mode==1) costs={1400};", "if (mode==1) costs={1200,2400};")
    test = edit(test, "if (mode==5) costs={500,1650,2330,3220};",
                "if (mode==5) costs={650,1350,2130,2900};")
    test = edit(test, "mode==1?4:7,mode==1?5:7", "mode==1?5:7,mode==1?8:12")
    test = edit(test, "fprintf(stderr,\"verified %lld BF16 entries", "fprintf(stderr,\"verified357 %lld BF16 entries")
    return {"async357.cu": gpu, "host357.cpp": cpu, "bench357.cu": test}


def build():
    for file, content in sources().items():
        (LAB/file).write_text(content)
    cu = ["/usr/local/cuda/bin/nvcc", "-O3", "-std=c++17", "-arch=sm_89", "-Xcompiler=-fPIC"]
    cpp = ["g++", "-std=c++17", "-O3", "-march=native", "-ffp-contract=off", "-pthread", "-fPIC", "-Wall"]
    for cmd in [cpp+["-I"+str(E), "-c", "host357.cpp", "-o", "host357.o"],
                cu+["-I"+str(E), "-c", "async357.cu", "-o", "async357.o"],
                cu+["--shared", "host357.o", "async357.o", "-o", "libpair357.so"],
                cu+["-Xcompiler=-ffp-contract=off", "-I"+str(E), "bench357.cu", "host348.o",
                    "async348.o", "async357.o", str(E/"libbridge.so"), "-o", "bench357"]]:
        subprocess.run(cmd, cwd=LAB, check=True)
    for p in ("libpair357.so", "bench357"):
        print(p, hashlib.sha256((LAB/p).read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
