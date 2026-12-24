"""Use the type's explicit passthrough contract when the batch consists of
plain decoded images. All other inputs keep the native validation and hooks.
Use exactly the model loader on a miss. This never creates cache entries."""
from concurrent.futures import ThreadPoolExecutor
from .media.p102_defer import DeferredImage
def passthrough_only(processor,items):
    if len(items)==1 and 'image' in items:
        from .parse import ImageProcessorItems
        x=items['image']
        if type(x)is ImageProcessorItems:
            # A processor may override how embedded input metadata is handled.
            # Plain images have a side-effect-free, empty passthrough map.
            if any(type(k)is DeferredImage for k in x.data):
                return x.get_passthrough_data()
    return processor._get_hf_mm_data(items)[1]
def unpack_one(wrapper):
    value=wrapper.media
    assert value is not None
def unroll(group,positions=None):
    from .parse import ImageProcessorItems
    if type(group)is not ImageProcessorItems:return
    if positions is None:positions=range(len(group.data))
    seen=set();pending=[]
    for k in positions:
        item=group.data[k]
        if type(item) is DeferredImage and item._decoded is None and id(item)not in seen:
            pending.append(item);seen.add(id(item))
    if len(pending)>=2:
        with ThreadPoolExecutor(max_workers=min(4,len(pending)),thread_name_prefix='native_image_read')as pool:
            for _ in pool.map(unpack_one,pending):pass

def validation_items(items):
    # Presence checking must not decode already-validated image bytes.
    # Every other media type, embed and absence still follows normal indexing.
    from .parse import ImageProcessorItems
    if type(items) is not ImageProcessorItems:
        yield from items
        return
    for i,entry in enumerate(items.data):
        if type(entry) is DeferredImage:
            yield entry
        else:
            yield items[i]
