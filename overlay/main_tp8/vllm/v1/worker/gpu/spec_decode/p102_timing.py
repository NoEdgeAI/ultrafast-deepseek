"""Bounded opt-in, per-rank aggregate CUDA events. No model outputs."""
import torch,statistics,json,time
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.distributed import get_tp_group
log=init_logger(__name__)
rows=[]
current=None
wall=[]
def cpu(key):
    if len(wall)<72000:wall.append((key,time.perf_counter_ns()))
def done():
    from vllm import p102_clock
    p102_clock.done()
    if not wall:return
    costs={}
    for (k,a),(n,b) in zip(wall,wall[1:]):
        if k!=n:costs.setdefault(k,[]).append((b-a)*1.e-3)
    out={k:[len(s),round(statistics.median(s),2),round(statistics.mean(s),2),round(sorted(s)[int(.95*(len(s)-1))],2)]
         for k,s in costs.items()if s}
    log.info('p102 host_us rank=%d %s',get_tp_group().rank_in_group,json.dumps(out,separators=(',',':')))
    wall.clear()
def start(ib):
    global current
    current=None
    if len(rows)>=4096 or ib.num_draft_tokens<1:return
    current={'width':int(ib.num_tokens),'marks':[]}
    rows.append(current)
    mark('target')
def mark(key):
    if current is not None:
        ev=torch.cuda.Event(enable_timing=True)
        ev.record()
        current['marks'].append((key,ev))
def finish():
    global current
    current=None
    done()
    if not rows:return
    with gpu_sync_allowed():
        torch.cuda.synchronize()
        groups={}
        for i,r in enumerate(rows[:-1]):
            if i<6:continue
            times=r['marks']+[('end',rows[i+1]['marks'][0][1])]
            w=r['width']
            if len(times)<4:continue
            for (k,a),(_,b) in zip(times,times[1:]):
                groups.setdefault(k,[]).append(a.elapsed_time(b)*1e3)
            groups.setdefault('full',[]).append(times[0][1].elapsed_time(times[-1][1])*1e3)
            groups.setdefault('m'+str(w),[]).append(times[0][1].elapsed_time(times[1][1])*1e3)
        summary={k:[len(v),round(statistics.median(v),2),round(statistics.mean(v),2),
                    round(sorted(v)[int(.95*(len(v)-1))],2)]for k,v in groups.items()}
        log.info('p102 times_us rank=%d %s',get_tp_group().rank_in_group,json.dumps(summary,separators=(',',':')))
    rows.clear()
