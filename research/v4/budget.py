"""Leave one calibration history out. No held-out deployment data selects a slot."""
import csv
from itertools import combinations
from pathlib import Path
import sys

from heldout import read, slots


def sweep(rows):
    delta={s:r[3:] for s,*r in rows if s}
    for fold in range(4):
        train=[i for i in range(4) if i!=fold]
        for limit in range(5):
            def cost(group,d):
                return sum(delta[s][d] for s in group)
            for policy in ('total','worst'):
                def score(group):
                    loss=[cost(group,d) for d in train]
                    return (sum(loss) if policy=='total' else max(loss),len(group),group)
                possible=(g for n in range(limit+1) for g in combinations(slots[1:],n))
                best=min(possible,key=score)
                yield fold,limit*623616,policy,'+'.join(map(str,best)) or 'base',len(best)*623616,cost(best,fold)


if __name__=='__main__':
    rows=list(read(Path('research/v4/loss.csv'),0))
    records=list(sweep(rows))
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('excluded bytes_limit policy selected bytes_used additive_delta_nll'.split())
    out.writerows(records)
