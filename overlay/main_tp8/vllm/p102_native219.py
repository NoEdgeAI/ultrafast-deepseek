"""Optional native metadata extraction. Never accept a changed layout as
a match. The Python checks remain the fallback on any unsupported input."""
from pathlib import Path
import hashlib,importlib.util,sys,os
import torch
def read219():
    if (sys.version_info[:2]!=(3,12)or torch.__version__!='2.13.0+cu129'or
        not torch.compiled_with_cxx11_abi()):return None
    p=(Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime'))) / 'r11/img19/route80/_p102_layout219.so')
    if not p.is_file()or p.resolve()!=p:return None
    st=p.lstat()
    if st.st_uid!=os.getuid()or st.st_nlink!=1 or st.st_mode&0o022:return None
    if hashlib.sha256(p.read_bytes()).hexdigest()!='c57222622ef7beac7a6ff787d080dac0502ecd1583009bf36812d54410ba710f':return None
    spec=importlib.util.spec_from_file_location('_p102_layout219',p)
    if spec is None or spec.loader is None:return None
    view=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(view)
    x=torch.empty((8,4),device='cpu')
    if view.layout(x)==view.layout(x.t())or view.addresses(x)!=view.addresses(x.t())or view.layout(7)is not None:
        return None
    return view
try:
    metadata=read219()
except (AttributeError,ImportError,TypeError,OSError,RuntimeError):
    metadata=None
def empty(*args):return None
layout=metadata.layout if metadata is not None else empty
pointers=metadata.addresses if metadata is not None else empty

