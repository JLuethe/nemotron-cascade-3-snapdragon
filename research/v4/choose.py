"""Choose only from calibration. Report later outcomes after freezing selection."""
import csv,json
from collections import defaultdict
from pathlib import Path
rows=defaultdict(dict)
for r in csv.DictReader(Path('research/v4/domain.csv').open()):
    slot=int(r['slot'])
    domain=int(r['domain'])
    assert domain not in rows[slot]
    rows[slot][domain]=r
assert len(rows)==134 and all(len(a)==8 for a in rows.values())
def select(a):
    train=[float(a[d]['full_gain']) for d in range(4)]
    return sum(x>0 for x in train)>=2 and min(train)>=0
eligible=[k for k,v in rows.items() if select(v)]
loss=defaultdict(dict)
for r in csv.DictReader(Path('research/v4/loss.csv').open()):
    k,d=int(r['slot']),int(r['domain'])
    assert d not in loss[k]
    loss[k][d]=(int(r['predictions']),float(r['nll']))
assert set(loss)=={0,22,84,91,70}
assert all(set(a)==set(range(4)) and all(a[d][0]==loss[0][d][0]>0 for d in a) for a in loss.values())
delta={k:[a[d][1]-loss[0][d][1] for d in range(4)] for k,a in loss.items() if k}
selected=[k for k,v in delta.items() if k in eligible and sum(v)<0 and sum(x<0 for x in v)>=2]
def summary(keys):
    return {side:{'count':len(group),'valid_gain':sum(float(r['full_gain']) for r in group),
                  'valid_diagonal':sum(float(r['diagonal_gain']) for r in group),
                  'negative':sum(float(r['full_gain'])<0 for r in group)}
        for side in ['up','down'] for group in [[rows[k][d] for k in keys for d in range(4,8)
                                            if '_'+side+'_' in rows[k][d]['name']]]}
print(json.dumps(dict(eligible=len(eligible),delta=delta,slots=selected,extra_bytes=len(selected)*623616,all_candidates=summary(rows),
                      selected=summary(selected)),indent=2))
