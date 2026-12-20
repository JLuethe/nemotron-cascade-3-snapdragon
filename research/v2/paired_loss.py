"""Document-level paired bootstrap for matched mean negative log likelihood in nats."""
import argparse
import csv
import json
import math
from random import Random
from statistics import fmean


def estimate(rows, iterations=10000, seed=42):
    data={}
    for row in rows:
        doc,model=row['document'],row['model']
        if not doc or not model or doc in data.setdefault(model,{}):
            raise ValueError('empty or duplicate document/model key')
        val=float(row['mean_nll'])
        if not math.isfinite(val) or val<0 or int(row['tokens'])<=0:
            raise ValueError('invalid document loss')
        data[model][doc]=(int(row['tokens']),val)
    base=data.pop('v1')
    if not data or len(base)<2:
        raise ValueError('need a candidate and at least two documents')
    results={}
    for model,scores in data.items():
        if scores.keys()!=base.keys() or any(scores[d][0]!=base[d][0] for d in base):
            raise ValueError('unpaired documents or token counts')
        delta=[scores[d][1]-base[d][1] for d in sorted(base)]
        rng=Random(seed)
        samples=sorted(fmean(rng.choices(delta,k=len(delta))) for _ in range(iterations))
        results[model]=dict(documents=len(delta),mean_delta_nats=fmean(delta),
                            percentile_95=[samples[int(iterations*p)] for p in (.025,.975)])
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csvfile',type=argparse.FileType('r'))
    print(json.dumps(estimate(csv.DictReader(p.parse_args().csvfile)),indent=2))
