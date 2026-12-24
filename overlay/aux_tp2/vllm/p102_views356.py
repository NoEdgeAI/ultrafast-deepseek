"""Reuse the single-request causal pages inside the two auxiliary lanes."""
import copy
from dataclasses import dataclass

ROWS = 4090
LAYERS = frozenset((12, 13, 15, 16, 17, 18, 19))
FIELDS = ("slot_mapping", "is_valid_token", "token_to_req_indices",
          "prefill_swa_indices", "prefill_swa_lens")


def balanced(rows, width, elements):
    """Maximum per-rank allocation is elements. Avoid thin final tiles."""
    if rows != ROWS or width < 65536 or width > 524288:
        return None
    capacity = min(elements // width, elements // 16384)
    if capacity < 64:
        return None
    pairs = rows // 2
    count = (pairs + capacity - 1) // capacity
    edges = [2 * (i * pairs // count) for i in range(count + 1)]
    return [(slice(0, 1), slice(a, b)) for a, b in zip(edges, edges[1:])]


def for_worker(rows, width, elements, ratio):
    if ratio != 2 or rows != ROWS or width < 65536:
        return None
    from vllm.p102_meta352 import worker
    peer = worker(rows)
    if peer is None:
        return None
    import os
    from vllm.distributed import get_tp_group
    if os.environ.get("P102_SMALL_INDEX_POOL") == "1" or get_tp_group().world_size != 2:
        return None
    return balanced(rows, width, elements)


def capacity356(width, capacity, needs_blocks):
    if needs_blocks or width < 65536 or capacity < 64:
        return capacity
    from vllm.p102_meta352 import worker
    if worker(ROWS) is None:
        return capacity
    from vllm.distributed import get_tp_group
    return 2 * capacity if get_tp_group().world_size == 2 else capacity


@dataclass
class Split:
    first: int
    last: int
    meta: dict
    slots: dict


def sliced(meta, by_layer, cuts):
    """Only the non-source attention layers read these per-lane views."""
    if cuts != [0, 2048, ROWS]:
        return
    swas = {}
    for key, item in meta.items():
        if not isinstance(key, str) or not key.endswith(".swa_cache"):
            continue
        parts = key.split(".")
        if parts.count("layers") != 1:
            continue
        layer = parts[parts.index("layers") + 1]
        if not layer.isdecimal() or int(layer) not in LAYERS:
            continue
        if (int(layer) in swas or not hasattr(item, "prefill_swa_indices")
                or item.num_prefill_tokens != ROWS or item.num_decode_tokens
                or item.num_prefills != 1 or item.num_decodes or item.mm_prefix_query_ranges is not None):
            return
        for field in FIELDS:
            field_value = getattr(item, field, None)
            if field_value is None or field_value.shape[0] != ROWS:
                return
        swas[int(layer)] = (key, item)
    if swas.keys() != LAYERS:
        return
    result = []
    for first, last in zip(cuts, cuts[1:]):
        lane = dict(meta)
        views = {}
        for key, original in swas.values():
            if id(original) not in views:
                view = copy.copy(original)
                for attr in FIELDS:
                    setattr(view, attr, getattr(original, attr)[first:last])
                view.num_prefill_tokens = last - first
                views[id(original)] = view
            lane[key] = views[id(original)]
        slots = {k: x[first:last] for k, x in by_layer.items()}
        result.append(Split(first, last, lane, slots))
    return result


def compare(reference, parts):
    import torch
    checked = 0
    for old, new in zip(reference, parts, strict=True):
        assert (old.start, old.stop) == (new.start, new.stop)
        assert old.slots.keys() == new.slots.keys()
        for name, slots in old.slots.items():
            assert torch.equal(slots, new.slots[name])
            checked += slots.numel()
        for name, view in new.meta.items():
            if not isinstance(name, str) or name not in old.meta:
                continue
            original = old.meta[name]
            if hasattr(view, "block_table") and view.block_table is not None:
                assert torch.equal(view.block_table, original.block_table)
            if not name.endswith(".swa_cache") or getattr(view, "num_prefill_tokens", 0) != new.n:
                continue
            for attr in FIELDS:
                a = getattr(original, attr)
                b = getattr(view, attr)
                assert a.dtype == b.dtype and torch.equal(a, b), attr
                checked += a.numel()
    return checked


def begin(parts_cls, meta, slots, config, cuts):
    from vllm.p102_meta352 import worker
    peer = worker(ROWS)
    if peer is None:
        return None
    from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
    pairs = sliced(meta, build_slot_mappings_by_layer(slots, config), cuts)
    if pairs is None:
        return None
    if getattr(peer, "views_epoch", 0) != peer.ctrl.get(41):
        peer.views_epoch = peer.ctrl.get(41)
        peer.views_count = 0
        peer.views_checked = 0
    peer.views_count += 1
    lanes = [parts_cls(x.first, x.last, x.meta, x.slots) for x in pairs]
    return peer, lanes
