"""A private, per-request consensus in the existing TP8/TP2 control page.
Only enter after the original process group has admitted the same job.
Cyclic data counters and the shutdown paths use different cache lines."""
import time
VOTE=48
DECISION=56
def serial(epoch,step,phase):
    if not(0<epoch<1<<48 and 0<=step<=256 and 1<=phase<=4):raise ValueError('invalid phase')
    return (epoch<<14)|(step<<4)|(phase<<1)
def agree313(c,rank,epoch,step,phase,ok,deadline=15.):
    # Release each vote and acquire it on rank zero. Rank zero cannot
    # overwrite a decision until every other rank has read it, as their
    # next vote is required before every subsequent publication.
    h=serial(epoch,step,phase)
    if not 0<=rank<=7 or c.get(41)!=epoch:raise RuntimeError('unexpected collective epoch')
    ticket=VOTE+rank
    if c.get(ticket)>=h:raise RuntimeError('reused collective slot')
    c.put(ticket,h|int(not ok))
    begin=time.monotonic();until=begin+deadline
    def pause():
        elapsed=time.monotonic()-begin
        if elapsed>.0001:time.sleep(.000025 if elapsed<.02 else .00025)
    if not rank:
        good=True
        for r in range(8):
            value=c.get(VOTE+r)
            while value<h:
                if time.monotonic()>until:
                    c.put(63,1);break
                pause()
                value=c.get(VOTE+r)
            if value!=h:good=False
        if c.get(63)or c.get(57)==epoch:good=False
        c.put(DECISION,h|int(not good))
        return good
    decision=c.get(DECISION)
    while decision<h:
        if time.monotonic()>until+2.:
            c.put(63,1)
            raise TimeoutError('collective coordinator unavailable')
        pause()
        decision=c.get(DECISION)
    if decision not in (h,h+1):
        c.put(63,1);raise RuntimeError('unmatched collective decision')
    return decision==h
def use313(owner,phase,ok,fallback):
    if not getattr(owner,'vote313',False)or not owner.active or not owner.ch or not owner.ch.wide302:
        return fallback(bool(ok),owner.group)
    return agree313(owner.c,owner.rank,owner.epoch,owner.step,phase,ok)
