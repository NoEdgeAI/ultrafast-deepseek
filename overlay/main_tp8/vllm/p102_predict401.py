"""Switch ONLY the already-packed address hint table at serial request boundaries.
Old readers keep identical device pointers. The production MoE router is untouched.
"""
from pathlib import Path
import hashlib
import json
import os
import re
import stat

BASE=Path(os.environ.get('ULTRAFAST_RUNTIME_DIR', str(Path.home() / 'ultrafast-deepseek/runtime')))
LABEL="530"
SHA="d0759d8efb5bcddf07e334caf75608b4a76dacf2f7e717e0229b1b1c53905e08"
ORIGINAL={'2': '6161b44b46da4cbdb9fe64ccf42c874d6e746c816c291a5ad89eca7f4e54890a', '3': 'f0f63d07f42cc08ae6d7a98f27f846a7d1df5ce88f9028fff8d7fc4380f47f4e', '4': '2ea000d76eb50452059e62a5bec34decf9cbc76198281c539190031d61f5549f', '5': '357e3915b3e2e33cad7ab785354de37eb1abbfe881eaf4498cfdff5895b39407', '6': '266d63cbde4cf2fdbbe0a72722b64c72952f2c80ff4d68e15d8f20289df8ff93', '7': '643a67257a18dcf91bdea0cbf9aeda7b80b987e672c69d3aeef77294ee4433c9', '8': '28eafc9206f46ad1471602f99c9f4fe679b31756bfe05d1c5249f1d5ccbc5b6f', '9': '92cf24da65eb0d70a1fd24fbe88f840ecb76ca06aa2d870fb71f4b6bf308ec58', '10': 'c2c5b1b750d50a8d3cf5d640f7c9fcd48131e667c1f3f2bad5f44266f6e474c5', '11': 'e8f5f13365927cc5fb94c7938b85cc4131c5279754974725a1311e01ae4c2b12', '12': 'd42a65f9a337753188d9f34c419bd0f991fbb13187233764f35d426f48ab5533', '13': '2c7738affd02c555b7869a6557e648843a99579edc695e785e1da0d7679ad8e4', '15': '75fa4d1d5ce7326e72b0fb5a7809b31d7dc1a71fb946102946e426a77f9dce58', '16': '32ab5bbbb986dbd3884cd95d02752f3428d4cfc51b53d472a3061b07f76d2c37', '17': 'c717a2fee7bdad2892014efdb3a4cbe1168e0b6c4157d3f4efb01b0c83140da1', '18': '348408f48559e4bfa71e54279e54f69adcbad9945cb2cbb5c3cb86c81fe60584', '19': '9d23c0e9777f86857c341b8aba17742cb5124ac234ced04aab7bc666d882e057', '20': 'd7beebc0e55575cf130757ef5c604c6d8ea5696ab8d09447e64a3693ada10cc6', '21': 'b5a0a08095c96a38448ada606344a2dac9fc6f5cfce0b228101f92ae9b942ca3', '22': '1e25482d07b07d9d840216996bfc2ae5f0606f41e5149db45d753d29b1a1b984', '23': '4fe6229eb31f8ea5ea8d7eb7ef8c1f91c4de9955ac068c602de1863f86addb2b', '24': '4b7724abef07c0a97a77ece89288ea4bb433bd7fdccaa7dad3f9517faee1b179', '25': 'f37bf8d1b999699730f95759c115b4f6c50e33c87de6994af633b739cafa0af7', '26': 'e62300c1d10fd914dcc6c8f0804b005ad9754332a7cf1f9ec1e7c495c5aa37f5', '27': '75f0a1542576f22c9ad2f42d6f1f841647c28bb0e21f3c2d822aae1e9fbe085d', '28': '491501f2feb6e187526f28dc7cf001c2e9cd0f0040fd1e3d8b33e09dd48de83f', '29': '2394fdc1e934bb16080048d43ca3dd75c600ba8748cbf96239d66fa34f15f5ec', '30': '9a02899411df018982beab762e92e7c5854caa844cb777292472ccf3c381872e', '31': '42128f2078de44b98a25f8e31e55f318bc3f7dbd8d1f1961f8b09e4028ea4f90', '32': 'a59cacb4a28923f00f38e035f71b3dabc61146b9ca82ed4cf33f7f18990a1e6f', '33': 'dbe593a9150084740b01a25ac709ba77c3e8737cf4dd087916958f86ff1a465f', '34': 'b8d0bf73c100bc5bf727105a79e1d76e38d72471af214a3a4036957d698b3644', '35': '0bd1ee8d79e195c549ef214178b48c1193854347d6baf686678b7925359eea5f', '36': '5b874ad19d86e8f02b806ba81dd2965205f47cc329dd73e76228428bd7fc1c56', '37': 'ce18b016282819b47f03c49584753256976f33eaa0fc1f5843e8062206429723', '38': '1474a4cdc22a5bd3d6a4a7fb27755786f68821d7f46368dd369666929db53c1f', '39': '03f142c3108ac0da75eead47eac53b995dbf093caf0987bdf723aad0028d5cda'}
MARK="_r18_prefetch_401"
FEATURES=tuple(sorted(set(range(40))-{0,1,14}))

def getfile():
    from safetensors.torch import load
    q=BASE/"head-data/route394-public/predictor394/selection.safetensors"
    st=q.lstat()
    assert q.resolve()==q and stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid()
    assert st.st_nlink==1 and not st.st_mode&0o022 and 72744960<st.st_size<72759000
    data=q.read_bytes()
    if hashlib.sha256(data).hexdigest()!=SHA:raise RuntimeError("prefetch file changed")
    results=load(data)
    assert sorted(map(int,results))==list(FEATURES)
    return results

class Views:
    def __init__(self,owner):
        import torch
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed
        from vllm.logger import init_logger
        self.logger=init_logger("vllm.predict401")
        inputs=getfile()
        assert tuple(sorted(owner.bank))==FEATURES
        self.active=False
        self.owner=owner
        from vllm.p102_hints450 import State as Read450
        self.fan450=Read450(owner)
        from vllm.p102_hints469 import State as Read469
        self.fan469=Read469(owner)
        self.tensors=[]
        seen=set()
        with gpu_sync_allowed():
            for l in FEATURES:
                orig=owner.bank[l][0]
                saved=inputs[str(l)]
                assert (orig.dtype==saved.dtype==torch.uint8 and orig.shape==saved.shape and orig.numel()==384*5120
                  and orig.is_contiguous() and saved.is_contiguous() and orig.device==owner.device and not orig.requires_grad)
                assert hashlib.sha256(orig.cpu().numpy().tobytes()).hexdigest()==ORIGINAL[str(l)]
                base=orig.cpu().pin_memory()
                other=saved.pin_memory()
                binding=tuple(t.data_ptr() for t in (orig,base,other))
                assert len(set(binding))==3 and not seen.intersection(binding) and binding[0]%128==0 and base.is_pinned() and other.is_pinned()
                seen.update(binding)
                self.tensors.append((orig,base,other,binding))
            for target in (True,False):
                self.flip(target)
                match=torch.stack([(a.cpu()==(c if target else b)).all() for a,b,c,_ in self.tensors])
                if not bool(match.all().item()):raise RuntimeError("prefetch roundtrip failed")
        from vllm.p102_rank452 import Ranked
        self.ranked452=Ranked(self)
        self.logger.info("p102 predict401 verified layers=%d table=72744960",len(self.tensors))

    def flip(self,want):
        if self.active==want:return
        import torch
        if self.owner.flight is not None or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prefetch switch during active capture")
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed
        with gpu_sync_allowed():
            torch.cuda.current_stream(self.owner.device).synchronize()
        for a,b,c,where in self.tensors:
            if tuple(v.data_ptr()for v in (a,b,c))!=where:raise RuntimeError("prefetch binding moved")
            a.copy_(c if want else b,non_blocking=True)
        with gpu_sync_allowed():
            torch.cuda.current_stream(self.owner.device).synchronize()
        self.active=want

    def select(self,params):
        self.fan450.select(self.owner,params,self.logger)
        self.fan469.select(self.owner,params,self.logger)
        v=(getattr(params,"extra_args",None)or{}).get(MARK)
        if self.ranked452.choose(v):return
        want=type(v)is int and v==1
        if want!=self.active:
            self.flip(want)
            self.logger.info("p102 predict401 active=%d",int(want))
