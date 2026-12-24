"""Per-request policy. Candidate selectors may only reduce the count of verified proposals."""
import numpy as np
_DEFAULTS=np.array([10.9,11.45,12.03,12.62,13.25,13.86,14.64,15.22])
def choose(request,capacity,costs,expected,normal):
    if capacity<=0 or not isinstance(request,str):return normal
    # Isolated single-slot target-only diagnostic. The engine still builds
    # the regular proposal but admission is zero. No draft token is consumed.
    if request=='k0':return 0
    if request in ('k3','k4','k5','k6','k7'):return min(capacity,int(request[1:]))
    if request in ('flat','steep'):
        weight=.55 if request=='flat' else 1.6
        adjusted=costs[0]+np.maximum(costs-costs[0],0)*weight
        return min(capacity,max(0,int(np.argmax(expected/adjusted))))
    if capacity>7 or request not in ('empirical','band','trim','dense','bounded'):return normal
    if len(expected)!=capacity+1 or expected[0]!=1:return normal
    base=_DEFAULTS[:len(expected)]
    if request=='empirical':
        result=int(np.argmax(expected/base))
    elif request=='band':
        result=7 if expected[-1]>=4.0 else (5 if expected[-1]>=3 else 4)
    elif request=='trim':
        result=7 if expected[-1]>=5.0 else min(5,max(3,normal))
    elif request=='dense':
        result=max(5,normal) if expected[-1]<4.5 else 7
    else:
        result=max(3,int(np.argmax(expected/base)))
    return min(capacity,max(0,result))
