"""Sequential cache replay with a frozen calibration split. Count initial fills and prefetch reads."""
import json
import time
from collections import Counter
from traces import read,OUT

def replay(windows,cap,decay=None,prefetch=False):
    hits=loads=requests=predicted=0
    for history in windows:
        cache=[]
        freq=[0.]*128
        previous=()
        for row in history:
            if prefetch and previous:
                guess=max((e for e in range(128) if e not in cache),key=freq.__getitem__)
                if guess not in cache and freq[guess]>=1.1:
                    cache=[guess]+cache[:cap-1]
                    loads+=1
                    predicted+=1
            matched=len(set(row).intersection(cache))
            hits+=matched
            requests+=len(row)
            loads+=len(row)-matched
            cache=[*row,*(e for e in cache if e not in row)]
            if decay is not None:
                freq=[x*decay for x in freq]
                for x in row:freq[x]+=1
                cache.sort(key=freq.__getitem__,reverse=True)
            del cache[cap:]
            previous=row
    return hits,loads,requests,predicted

def main():
    traces=[]
    for i in range(8):
        layers,_=read(i)
        traces.append({k:list(map(tuple,v['ids'].tolist())) for k,v in layers.items()})
        del layers
    train={k:[r[k] for r in traces[:4]] for k in traces[0]}
    held={k:[r[k] for r in traces[4:]] for k in traces[0]}
    def score(hist,policy,cap):
        return sum(replay(w,cap,policy)[1] for w in hist.values())
    sweep={str(x):score(train,x,16) for x in [0.3,0.5,0.65,0.75,0.8,0.85,0.9,0.95,0.98,1.]}
    decay=float(min(sweep,key=sweep.get))
    # Multiple-choice knapsack. Choose a single capacity per layer under the total slot budget.
    states={0:(0,[])}
    for w in train.values():
        costs={cap:replay(w,cap,decay)[1] for cap in range(8,33,4)}
        nxt={}
        for used,(cost,path) in states.items():
            for cap,value in costs.items():
                if used+cap<=16*len(train):
                    nxt[used+cap]=min(nxt.get(used+cap,(10**9,[])),(cost+value,path+[cap]))
        states=nxt
    _,caps=states[16*len(train)]
    capacities=dict(zip(train,caps))
    records={}
    for name,dynamic,policy,prefetch in [('lru',False,None,False),('decay',False,decay,False),('adaptive',True,decay,False),('prefetch',True,decay,True)]:
        t=time.perf_counter_ns()
        results=[replay(w,capacities[k] if dynamic else 16,policy,prefetch) for k,w in held.items()]
        elapsed=time.perf_counter_ns()-t
        hits,loads,requests,extra=map(sum,zip(*results))
        assert loads==requests-hits+extra
        records[name]=dict(hits=hits,loads=loads,requests=requests,extra=extra,ns_per_request=elapsed/requests)
    horizons=Counter()
    for windows in held.values():
        for rows in windows:
            weights=[0.]*128
            for i,row in enumerate(rows[:-8]):
                weights=[v*decay for v in weights]
                for x in row:weights[x]+=1
                guess=max(range(128),key=weights.__getitem__)
                horizons['predictions']+=1
                for n in (1,2,4,8):
                    horizons[str(n)]+=int(any(guess in future for future in rows[i+1:i+1+n]))
    (OUT/'cache.json').write_text(json.dumps(dict(train_loads=sweep,decay=decay,capacity=capacities,held=records,reuse=horizons),indent=2)+'\n')
if __name__=='__main__':main()
