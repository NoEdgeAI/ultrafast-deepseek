"""Bind each tool's images to exactly the same order as 1214's tool_result blocks.
Run before either sync or async media tracking. No source mutation and no
cross-turn sorting. Last call order and unknown-id fallback mirror the model.
"""
import os
_IMAGE=frozenset(('image_url','input_image','image_pil'))
def picture(m):
    c=m.get('content')
    return isinstance(c,list)and any(isinstance(z,dict)and z.get('type')in _IMAGE for z in c)
def arranged(messages):
    p=os.environ.get('P102_BIND_MEDIA')
    if not p or os.path.exists(p)or len(messages)<3:return messages
    ids={}
    result=None
    n=len(messages);i=0
    while i<n:
        m=messages[i]
        if not isinstance(m,dict):
            i+=1;continue
        role=m.get('role')
        if role=='assistant'and m.get('tool_calls'):
            ids={}
            ts=m['tool_calls']
            if isinstance(ts,(list,tuple))and len(ts)>1:
                for j,x in enumerate(ts):
                    if isinstance(x,dict):
                        key=x.get('id')or(x.get('function')or{}).get('id')
                        if isinstance(key,str)and key:ids[key]=j
            i+=1;continue
        if not ids or role not in ('tool','user'):
            i+=1;continue
        # The template coalesces adjacent tool and user blocks. Keep every
        # user block in its slot. Only reorder complete tool results.
        items=[];start=i;media=False
        while i<n:
            x=messages[i]
            if not isinstance(x,dict)or x.get('role')not in ('tool','user')or x.get('task')is not None:break
            if x.get('role')=='tool':
                items.append(i);media=media or picture(x)
            i+=1
        if start==i:i+=1
        if len(items)<2 or not media:continue
        desired=sorted(items,key=lambda j:ids.get(messages[j].get('tool_call_id',''),0))
        if desired==items:continue
        if result is None:result=list(messages)
        for a,b in zip(items,desired):
            result[a]=messages[b]
    return messages if result is None else result

