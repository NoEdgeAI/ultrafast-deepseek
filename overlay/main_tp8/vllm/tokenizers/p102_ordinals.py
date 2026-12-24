"""Unambiguous order for uncaptioned runs of picture attachments.
The original message objects have already been deep-copied by the tokenizer."""
import os
_IMAGE_TYPES=frozenset(('image_url','input_image','image_pil'))
def label_images(messages):
    if os.environ.get('P102_NUMBER_IMAGES')!='1':
        return
    pending=[]
    def finish():
        total=len(pending)
        if total>1:
            # Reverse traversal keeps positions in the same list stable.
            for i in range(total-1,-1,-1):
                seq,k=pending[i]
                seq.insert(k,dict(type='text',text=f'Image {i+1} of {total}:'))
        pending.clear()
    for msg in messages:
        role=msg.get('role')
        if role=='tool' and os.path.isfile(os.environ.get('P102_TOOL_ORDINAL_PLAN','')):
            finish()
            blocks=msg.get('content')
            if isinstance(blocks,list):
                from .p102_tool_positions import positioned
                classified=positioned(blocks)
                if classified is not blocks:
                    msg['content']=classified
                    continue
                for k in range(len(blocks)-1,-1,-1):
                    if type(blocks[k]) is not dict or blocks[k].get('type') not in _IMAGE_TYPES:
                        continue
                    if k>0 and type(blocks[k-1]) is dict and blocks[k-1].get('type')in _IMAGE_TYPES:
                        continue
                    j=k+1
                    while j<len(blocks) and type(blocks[j]) is dict and blocks[j].get('type')in _IMAGE_TYPES:j+=1
                    pending.extend((blocks,i)for i in range(k,j))
                    finish()
            continue
        if role!='user' or not isinstance(msg.get('content'),list):
            finish()
            continue
        blocks=msg['content']
        # Resolve runs only after traversal to avoid invalidating offsets.
        # A plain-text caption between pictures ends the preceding run.
        # Process the first run together with a pending previous user message.
        cursor=0
        while cursor<len(blocks):
            part=blocks[cursor]
            if isinstance(part,dict) and part.get('type') in _IMAGE_TYPES:
                pending.append((blocks,cursor))
            else:
                before=len(blocks)
                finish()
                cursor+=len(blocks)-before
            cursor+=1
    finish()

