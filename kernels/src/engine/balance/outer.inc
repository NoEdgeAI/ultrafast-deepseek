
def outside(layer,parts,pos,ids,x,residual,post,res,carry):
    """Pipeline the remaining attention and FFN calls after full Engram injection.
    The unsharded mHC input and the shared index source at layer 14 are kept intact.
    """
    ctx=get_forward_context()
    old=ctx.attn_metadata,ctx.slot_mapping,ctx.is_padding,ctx.batch_descriptor
    def use(g):
        ctx.attn_metadata,ctx.slot_mapping,ctx.is_padding,ctx.batch_descriptor=g.metadata,g.slots,None,None
    keys=[]
    saved=getattr(layer.attn,'topk_indices_buffer',None)
    should_save=getattr(layer.attn,'indexer',None)is not None and saved is not None
    pending=[];rows=[]
    try:
        for g in parts:
            use(g)
            region=g.region
            v=launch(lambda:layer.attn(pos[region],x[region],None),g.n)
            if should_save:keys.append(saved[:g.n].clone())
            pending.append(v)
        if should_save:
            for g,key in zip(parts,keys):
                saved[g.region].copy_(key)
        for j,g in enumerate(parts):
            use(g)
            sl=g.region
            y=ready(pending[j])
            r=mhc_post_tilelang(y,residual[sl],post[sl],res[sl])
            p,s,q,m=mhc(layer,'ffn',r,carry[sl])
            v=launch(lambda:layer.ffn(q,ids[sl] if ids is not None else None),g.n)
            rows.append((v,r,p,s,m))
            pending[j]=None
        tail=tuple(torch.cat([v[i] for v in rows],dim=0)for i in range(1,5))
        result=torch.cat([ready(v[0])for v in rows],dim=0)
        return (result,)+tail
    finally:ctx.attn_metadata,ctx.slot_mapping,ctx.is_padding,ctx.batch_descriptor=old
