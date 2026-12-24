"""Match deployed attention arithmetic. The preceding default nvcc build
differed even on the unchanged control, so it is retained only as a negative
control. Continue to require bit-identical outputs, including workspace.
"""
from make521 import *
def changed():
    cp.exact(A/'make521.py','5cfcf786cd034258424975b688877726607a46a34d0d3a67e331473846484fa9')
    cp.exact(A/'verified521.regular','f46b94e0595e416c3e32c937686a3a4033ffc162d415a3d70506618359a2d98a')
    src=construct()
    assert src==(A/'read521.cu').read_bytes()
    check=only(checksource().decode(),'./libread521.so','./libread522.so')
    return [('read521.cu',src,'libread522.so',['--use_fast_math','-shared','-Xcompiler=-fPIC']),
            ('guard522.cu',check.encode(),'guard522',['-ldl'])]
if __name__=='__main__':
    import inspect
    env=dict(globals(),files=changed)
    exec(compile(inspect.getsource(build),'<matching arithmetic>','exec'),env)
    env['build']()
