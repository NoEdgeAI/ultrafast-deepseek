"""For tool results with images separated by captions, describe actual contiguous
runs. Never infer caption meaning, repeat extracted text, or add instructions.
Already annotated clients keep their original labeling."""
def positioned(parts):
    media_types=('image_url','input_image','image_pil')
    if any(isinstance(t,dict)and isinstance(t.get('text'),str) and
            t['text'].startswith('[Image ')and' · consecutive block 'in t['text'] for t in parts):return parts
    loc=[k for k,item in enumerate(parts)if isinstance(item,dict)and item.get('type')in media_types]
    if len(loc)<2:return parts
    blocks=[]
    for k in loc:
        if not blocks or blocks[-1][-1]+1!=k:blocks.append([])
        blocks[-1].append(k)
    if len(blocks)<2:return parts
    index=0;labels={}
    for step,b in enumerate(blocks,1):
        for j,i in enumerate(b,1):
            index+=1
            labels[i]=dict(type='text',text=f'[Image {index}/{len(loc)} · consecutive block {step}/{len(blocks)} · {j}/{len(b)} in this block]')
    result=[]
    for i,part in enumerate(parts):
        if i in labels:result.append(labels[i])
        result.append(part)
    return result
