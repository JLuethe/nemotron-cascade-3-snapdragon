import csv
from pathlib import Path
rows=list(csv.DictReader(Path('research/v4/calibration.csv').open()))
assert len(rows)==536 and len(set((r['slot'],r['domain']) for r in rows))==536
for side in ['up','down']:
    a=[r for r in rows if r['side']==side]
    def change(group,metric):
        x,y=[sum(float(r[k+'_'+metric]) for r in group) for k in ('v2a','v2b')]
        return round(100*(x/y-1),3)
    print(side,len(a)//4,change(a,'weight'),change(a,'output'),
          [change([r for r in a if int(r['domain'])==d],'output') for d in range(4,8)])
