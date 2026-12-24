"""A native single-request prefill index map. Reuse read-only per-position
metadata across query tiles. No changes to logits, candidate or row order."""
import torch
def single288(factory,kind,world,pcp,ratio,rows,segments,loc,q_cpu,seq,compressed,lens_cpu,table,enabled):
    if (not enabled or kind!='DeepseekV41IndexerMetadataBuilder'or world!=1 or pcp!=1 or
        not 1024<=rows<=4096 or ratio not in (1,2)or len(segments)<2 or
        table.ndim!=2 or table.shape[0]!=1 or table.dtype!=torch.int32 or
        loc.shape!=(2,)or q_cpu.shape!=(2,)or loc.dtype!=torch.int32 or not loc.is_cuda or
        q_cpu.device.type!='cpu'or tuple(q_cpu.tolist())!=(0,rows)or
        seq.shape!=(1,)or compressed.shape!=(1,)or lens_cpu.shape!=(1,) or lens_cpu.device.type!='cpu'or
        seq.dtype!=torch.int32 or compressed.dtype!=torch.int32 or not seq.is_contiguous()or
        not compressed.is_contiguous()or not loc.is_contiguous()or table.stride(-1)!=1 or
        seq.device!=loc.device or compressed.device!=loc.device or table.device!=loc.device):return
    upper=int(lens_cpu[0])
    if not 1<=upper<=1048576:return
    tail=0
    for r,v in segments:
        if (r.start!=0 or r.stop!=1 or r.step not in (1,None)or v.step not in (1,None)or
            v.start!=tail or not tail<v.stop<=rows):return
        tail=v.stop
    if tail!=rows:return
    # token_to_seq has a single, constant sequence ID. Ranges use the
    # actual GPU-resident length; CPU upper bounds only size the workspace.
    dev=seq.device
    ids=torch.zeros(upper,device=dev,dtype=torch.int32)
    cu=torch.zeros(2,device=dev,dtype=torch.int32)
    cu[1:].copy_(compressed)
    ks=torch.zeros(rows,device=dev,dtype=torch.int32)
    ke=torch.arange(1-rows,1,dtype=torch.int32,device=dev)
    ke.add_(seq)
    if ratio>1:ke.div_(ratio,rounding_mode='floor')
    return [factory(block_table=table,cu_seqlen_ks=ks[v],cu_seqlen_ke=ke[v],
              cu_seq_lens=cu,token_to_seq=ids,total_seq_lens=upper,
              token_start=v.start,token_end=v.stop,num_reqs=1,skip_kv_gather=v.start>0,
              local_cu_seq_lens=cu,local_total_seq_lens=upper,max_local_total_seq_lens=upper)
            for r,v in segments]
