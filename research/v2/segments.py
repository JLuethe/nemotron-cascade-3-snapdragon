"""Estimate equal-size chunk statistics from the pinned tool's cumulative log."""
from pathlib import Path
import re
from statistics import mean
import csv
import sys

def chunks(file):
    values=[]
    total=0.
    for line in Path(file).read_text().splitlines():
        if not re.match(r'^ *\d+ +\d+\.\d+ ±',line):
            continue
        fields=line.split()
        index=int(fields[0])
        assert index==len(values)+1
        cumulative=float(fields[7])*index
        values.append(cumulative-total)
        total=cumulative
    assert len(values)==40
    return values

def check(file,means):
    with open(file) as f:
        rows=list(csv.DictReader(f))
    for ci in sorted({int(row['chunk']) for row in rows}):
        group=[r for r in rows if int(r['chunk'])==ci]
        assert [int(row['position']) for row in group]==list(range(256,511))
        measured=mean(float(r['kl']) for r in group)
        # The upstream means are rounded to 5 decimal places before differencing.
        tolerance=(2*ci-1)*0.000005+0.00001
        if abs(measured-means[ci-1])>tolerance:
            raise ValueError((ci,measured,means[ci-1]))
        peak=max(group,key=lambda r:float(r['kl']))
        print(file,ci,measured,peak,file=sys.stderr)

if __name__=='__main__':
    root=Path(sys.argv[1])
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['corpus','chunk','v1_estimated','v2b_estimated','delta'])
    for corpus in ['code','wiki']:
        a,b=[chunks(root/f'{model}-{corpus}-40.log') for model in ('v1','v2b')]
        for model,values in [('v1',a),('v2b',b)]:
            tail=root/f'{model}-{corpus}-tail.csv'
            if tail.exists():
                check(tail,values)
        for i,(x,y) in enumerate(zip(a,b),1):
            out.writerow([corpus,i,round(x,5),round(y,5),round(y-x,5)])
