"""Evaluate the frozen shortlist. Do not select new candidates on this split."""
import csv
import math
from pathlib import Path
import sys

slots=(0,22,84,91,70)


def read(path,start):
    values={}
    with path.open() as f:
        for row in csv.DictReader(f):
            key=int(row['slot']),int(row['domain'])-start
            n,loss=int(row['predictions']),float(row['nll'])
            if key in values or n<1 or not 0<loss<math.inf:
                raise ValueError('bad probe row')
            values[key]=n,loss
    if set(values)!={(s,d) for s in slots for d in range(4)}:
        raise ValueError('missing or unexpected probe')
    baseline=sum(values[0,d][0] for d in range(4))
    if baseline!=(383 if start else 370):
        raise ValueError('history count mismatch')
    for s in slots:
        if any(values[s,d][0]!=values[0,d][0] for d in range(4)):
            raise ValueError('unpaired histories')
        delta=[values[s,d][1]-values[0,d][1] for d in range(4)]
        yield s,sum(delta),sum(x<0 for x in delta),math.exp(sum(values[s,d][1] for d in range(4))/baseline),*delta


if __name__=='__main__':
    rows=[(split,*r) for split,path,start in [('calibration',Path('research/v4/loss.csv'),0),
          ('heldout',Path(sys.argv[1]),4)] for r in read(path,start)]
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('split slot delta_nll improved_histories ppl delta_0 delta_1 delta_2 delta_3'.split())
    out.writerows(rows)
