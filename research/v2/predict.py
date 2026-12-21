"""Predict next-route experts for a bounded per-layer cache. No lookahead."""
from collections import Counter
import json
from pathlib import Path
from routes import LAYERS,load


def stream(train):
    freq=Counter()
    transitions=[Counter() for _ in range(128)]
    for window in train:
        for row in window:
            freq.update(row)
        for prev,row in zip(window,window[1:]):
            for x in prev:
                transitions[x].update(row)
    return freq,transitions


def replay(windows,cap,mode):
    freq,transitions=stream(windows[:4])
    hot=[k for k,_ in freq.most_common(cap)]
    hits=loads=total=0
    for history in windows[4:]:
        cache=hot.copy()
        prev=None
        recent={}
        for row in history:
            if mode=='predict' and prev:
                scores=Counter()
                for x in prev:
                    scores.update(transitions[x])
                proposal=scores.most_common(1)
                if proposal and proposal[0][0] not in cache:
                    cache=[proposal[0][0]]+cache[:cap-1]
                    loads+=1
            matched=len(set(row)&set(cache))
            hits+=matched
            total+=len(row)
            loads+=len(row)-matched
            if mode=='retain':
                candidates=list(dict.fromkeys([*row,*cache]))
                score=Counter()
                for x in row:
                    score.update(transitions[x])
                # Retain likely successors already resident. Preserve recency on ties.
                cache=sorted(candidates,key=lambda x:score[x],reverse=True)[:cap]
            elif mode=='decay':
                # Update after serving this token. Keep scores after eviction.
                candidates=list(dict.fromkeys([*row,*cache]))
                for x in recent:
                    recent[x]*=0.8
                for x in row:
                    recent[x]=recent.get(x,0)+1
                cache=sorted(candidates,key=lambda x:recent.get(x,0),reverse=True)[:cap]
            elif mode!='static':
                cache=(list(row)+[x for x in cache if x not in row])[:cap]
            assert len(cache)<=cap and len(cache)==len(set(cache))
            prev=row
    return hits,loads,total


if __name__=='__main__':
    records=[]
    for variant in ['v1','v2b']:
        traces=[load(Path('results/v2/diverse'),f'{variant}-{i:02}')[0] for i in range(8)]
        for cap in (8,16,32):
            for mode in ('static','lru','predict','retain','decay'):
                results=[replay([w[k] for w in traces],cap,mode) for k in LAYERS]
                hits,loads,total=map(sum,zip(*results))
                records.append(dict(model=variant,capacity=cap,policy=mode,hits=hits,
                                    requests=total,hit_rate=hits/total,loads=loads,
                                    prefetches=loads-(total-hits)))
    print(json.dumps(records,indent=2))
