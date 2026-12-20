"""Compare V1 and V2b expert selections without publishing text or expert IDs."""
from pathlib import Path
import argparse
import json
from routes import LAYERS,counts,load,prepare

def stats(freq):
    return dict(unseen=freq.count(0),under_5=sum(c<5 for c in freq),
                under_10=sum(c<10 for c in freq),median=sorted(freq)[len(freq)//2],
                maximum=max(freq),selections=sum(freq))

def compare(folder,windows):
    if not 1<=windows<=32:
        raise ValueError('expected 1 to 32 windows')
    prepare(folder)
    variants=('v1','v2b')
    totals={v:{k:[0]*128 for k in LAYERS} for v in variants}
    common={k:[0]*7 for k in LAYERS}
    tokens=0
    checkpoints=[]
    for i in range(windows):
        samples={}
        peaks={}
        for v in variants:
            name=f'{v}-{i:02}'
            if not (folder/(name+'.ok')).exists():
                raise ValueError('unfinished '+name)
            ids,pairs,peak=load(folder,name)
            if v=='v1':
                expected=pairs
            elif pairs!=expected:
                raise ValueError('input mismatch')
            samples[v]=ids
            peaks[v]=peak
            for k,rows in ids.items():
                totals[v][k]=[x+y for x,y in zip(totals[v][k],counts(rows))]
        tokens+=len(expected)+1
        for k in LAYERS:
            for a,b in zip(samples['v1'][k],samples['v2b'][k],strict=True):
                common[k][len(set(a)&set(b))]+=1
        cumulative={v:stats([n for row in totals[v].values() for n in row]) for v in variants}
        for v in variants:
            assert cumulative[v]['selections']==tokens*6*len(LAYERS)
        checkpoints.append(dict(records=4*(i+1),tokens=tokens,peak=peaks,coverage=cumulative))
    def overlap(hist):
        return dict(shared_histogram=hist,exact_sets=hist[6]/sum(hist),
                    shared_fraction=sum(n*i for i,n in enumerate(hist))/(6*sum(hist)))
    by_layer={k:dict(v1=stats(totals['v1'][k]),v2b=stats(totals['v2b'][k]),
                     **overlap(common[k])) for k in LAYERS}
    both_unseen=sum(x==0 and y==0 for k in LAYERS for x,y in zip(totals['v1'][k],totals['v2b'][k]))
    hist=list(map(sum,zip(*common.values())))
    assert sum(hist)==tokens*len(LAYERS)
    return dict(checkpoints=checkpoints,layers=by_layer,both_unseen=both_unseen,**overlap(hist))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--windows',type=int,default=32)
    args=p.parse_args()
    print(json.dumps(compare(args.folder,args.windows),indent=2,allow_nan=False))
