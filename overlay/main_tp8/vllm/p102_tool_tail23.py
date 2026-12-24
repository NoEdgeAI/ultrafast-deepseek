"""Optional serialization of the end of a single visual tool return.

The client payload and every original block remain intact. The pre-existing
tool ID and assistant call must match. No change to ordinary attachments,
parallel tool results, partial streams, or a result already ending in text.
"""
import os
from pathlib import Path
NOTE='[End of tool result. Continue with the current user request.]'
IMAGES=('image_url','input_image','image_pil')
def selected():
    path=os.getenv('P102_TOOL_TAIL23')
    if not path:return False
    p=Path(path)
    try:return p.stat().st_uid==os.getuid()and not p.is_symlink()and p.is_file()and p.stat().st_size<=8 and p.read_text().strip()=='on'
    except (OSError,UnicodeError):return False
def apply(messages,tools,options,allow=None):
    if not (selected()if allow is None else allow):return messages
    if not tools or type(messages)is not list or not messages:return messages
    if options.get('add_generation_prompt')is False or options.get('continue_final_message')or options.get('p102_tool_hint')is False:return messages
    if options.get('reasoning_effort')not in ('xhigh',75)or options.get('enable_thinking')is False or options.get('thinking')is False:return messages
    if any(not isinstance(m,dict)for m in messages):return messages
    out=None
    for j in range(1,len(messages)):
        cur=messages[j]
        if cur.get('role')!='tool':continue
        previous=messages[j-1]
        if previous.get('role')!='assistant':continue
        calls=previous.get('tool_calls')or[]
        ticket=cur.get('tool_call_id')
        if type(ticket)is not str or not ticket or not isinstance(calls,(tuple,list))or len(calls)!=1:continue
        first=calls[0]
        if not isinstance(first,dict)or first.get('id')!=ticket:continue
        if first.get('type','function')!='function'or not isinstance(first.get('function'),dict):continue
        if not first['function'].get('name'):continue
        blocks=cur.get('content')
        if type(blocks)is not list or not blocks or not all(isinstance(b,dict)for b in blocks):continue
        if blocks[-1].get('type')not in IMAGES:continue
        # Protect a separate following user turn and partial tool groups.
        if j+1<len(messages)and messages[j+1].get('role')!='assistant':continue
        if any(b.get('type')not in (*IMAGES,'text','input_text','output_text') for b in blocks):continue
        if out is None:out=list(messages)
        out[j]=dict(cur,content=blocks+[dict(type='text',text=NOTE)])
    return messages if out is None else out

