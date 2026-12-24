"""Single-request test controls. Only the count of verified draft proposals changes."""
import numpy as np
def choose(request,capacity,costs,expected,normal):
    if capacity<=0:return normal
    if isinstance(request,str)and request in ('k3','k4','k5','k6','k7'):
        return min(capacity,int(request[1:]))
    if isinstance(request,str)and request in ('flat','steep'):
        weight=.55 if request=='flat' else 1.6
        adjusted=costs[0]+np.maximum(costs-costs[0],0)*weight
        result=int(np.argmax(expected/adjusted))
        return min(capacity,max(0,result))
    return normal
