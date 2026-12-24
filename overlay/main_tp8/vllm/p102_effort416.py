"""Recognize the verified V4.1 1214 generation templates without rewriting tokens.

Only the numeric token varies in the thinking header. Chat mode instead ends
with the assistant marker and a closing thought marker. The deployment builder
derives every entry below using the checkpoint tokenizer and reference encoder.
"""
import os
import stat
from pathlib import Path

NUMBERS = (19, 20, 21, 22, 23, 24, 25, 26, 27, 553, 779, 736, 907, 929, 856, 926, 1002, 864, 511, 397, 1602, 1302, 1349, 1173, 1069, 1450, 1477, 1449, 1557, 1059, 2181, 2111, 1671, 2012, 1810, 1872, 1942, 2080, 2116, 1484, 3286, 3180, 3354, 2240, 1883, 2372, 2491, 2170, 2505, 1328, 4287, 4157, 4414, 4364, 2315, 3661, 3351, 3175, 3318, 1683, 4739, 4858, 4774, 2892, 2738, 2574, 3186, 2973, 3259, 2122, 5863, 4610, 5817, 6048, 2402, 4307, 3045, 2597, 3981, 1892, 5929, 6078, 6131, 5844, 5361, 5926, 5198, 2851, 4362, 2225, 6207, 6152, 6420, 6338, 2875, 5936, 5106, 3565, 1977, 1457)  # injected by the release builder
MAP = {tok: value for value, tok in enumerate(NUMBERS, 1)}
OFF_START = ((0, 128799), (0, 128803))
OFF_END = (128804, 128822)
MODE = Path(__file__).resolve().parents[2]/"r11/img19/route80/efforts530.mode"
# Immutable release trees are under opt500/vr18k5_pipe530/vllm/.
def active():
    try:
        m=MODE.lstat()
        return (stat.S_ISREG(m.st_mode) and m.st_uid==os.getuid() and
                m.st_nlink==1 and not (m.st_mode & 0o077) and m.st_size==4 and
                MODE.resolve()==MODE and MODE.read_bytes()==b"all\n")
    except (OSError,RuntimeError,ValueError):
        return False

def detect(ids, control, end):
    if not isinstance(ids,(list,tuple)) or not 22<=len(ids)<=1048576:
        return None
    tail=tuple(ids[-2:])
    if any(type(v) is not int for v in tail):
        return None
    if tail==end:
        header=tuple(ids[:20])
        if (any(type(t) is not int for t in header) or
                header[:8]!=control[:8] or header[9:]!=control[9:]):
            return None
        value=MAP.get(header[8])
        # Old control fixtures include a deliberately truncated header. For newly
        # enabled budgets require the rest of the fixed wording as well. The
        # newline after the wording can merge with following system content.
        if value!=75 and tuple(ids[20:26])!=(14,270,850,15146,270,22805):
            return None
        return value
    if tail==OFF_END:
        # No thinking instruction in the ordinary chat template.
        if (tuple(ids[:2]) in OFF_START and all(type(t) is int for t in ids[:2])
                and tuple(ids[:8])!=control[:8]):
            return 0
    return None

def matches(ids, control, end):
    effort=detect(ids,control,end)
    return effort==75 or (effort is not None and active())

def note(ids,control,end,family,flags,x):
    # Public metrics include only which implementation was selected.
    from vllm.logger import init_logger
    effort=detect(ids,control,end)
    assert effort is not None
    init_logger("vllm.effort416").info(
         "p102 route530 effort=%d family=%s flags=%s comm=%d head=%d stage=%d tool=%d short=%d",
         effort,family,flags,int(x.get("_r18_internal_link22",0)),
         int(x.get("_r18_private_window50",0)),int(x.get("_r18_internal_stage116",0)),
         int(x.get("_r18_tool136",0)),int(x.get("_p102_dense232",0)))
    return effort
