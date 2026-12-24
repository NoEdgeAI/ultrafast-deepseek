"""Exponent frequency counts only on a signed, synthetic numerical audit."""
from pathlib import Path
import json
import torch
from vllm.utils.gpu_sync_debug import gpu_sync_allowed


def record(owner,index,states):
    if owner.rank not in (0,2,4,7) or owner.step % 16 != 3:
        return
    if owner.spread381 is None:
        owner.spread381=torch.zeros((10,2,256),dtype=torch.int64,device=states[0][0][0].device)
    for item in states:
        result,desc=item[0]
        assert desc is not None
        torch.cuda.current_stream(result.device).wait_event(desc[0])
        for which,values in enumerate((desc[1],result)):
            assert values.dtype==torch.bfloat16 and values.shape==result.shape and values.shape[1]==5120
            start=(index+owner.step//16)%16
            data=values.view(torch.int16)[start::16].contiguous()
            exponents=((data.reshape(-1).int()>>7)&255).long()
            owner.spread381[index-2,which].scatter_add_(0,exponents,torch.ones_like(exponents))


def save(owner):
    if owner.spread381 is None:
        return
    assert owner.check320 and owner.rows380 and owner.trace381 and owner.step==owner.limit
    with gpu_sync_allowed():
        counts=owner.spread381.cpu().tolist()
    assert len(counts)==10 and all(sum(x)>0 and sum(x)==sum(y) for x,y in counts)
    dest=Path(owner.trace381)/f"exponents{owner.rank}.json"
    with dest.open("x") as f:
        json.dump(dict(rank=owner.rank,blocks=owner.limit,frequency=counts),f)
