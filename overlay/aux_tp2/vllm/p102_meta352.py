
import os
def worker(n):
    if (os.environ.get('P102_PEER_RUNTIME')!='1' or n not in (4090,2048,2042)
        or os.environ.get('P102_STAGE_INPUT')!='post_engram'):
        return None
    from vllm.models.deepseek_v4_1.nvidia import p102_tower_probe
    peer=p102_tower_probe._peer
    if peer is None:return None
    ctrl=peer.ctrl
    if (ctrl.get(41)<=ctrl.get(42+peer.rank) or ctrl.get(35)!=302 or ctrl.get(37)!=12
        or ctrl.get(38)!=1 or ctrl.get(39)!=342 or ctrl.get(47)!=341
        or ctrl.get(34) not in (1,2) or ctrl.get(63) or ctrl.get(62)):return None
    return peer
def count(peer,index,amount):
    if getattr(peer,'epoch352',0)!=peer.ctrl.get(41):
        peer.epoch352=peer.ctrl.get(41)
        peer.count352=[0,0,0]
    peer.count352[index]+=1
    if index==0:peer.count352[2]+=amount
