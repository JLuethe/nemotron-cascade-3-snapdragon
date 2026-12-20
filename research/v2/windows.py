"""Prepare short disjoint CPU controls and score paired probe output."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from paired_loss import estimate
from splits import generate

def prepare(source,dest):
    record=json.loads(Path(__file__).with_name('split-check.json').read_text())
    dest.mkdir(exist_ok=False,parents=True)
    (dest/'routing.txt').write_text('\n\n'.join(list(generate())[:4]))
    manifest={}
    for kind,pattern in [('wiki',r'^ = [^=\n]+ = *$'),('code',r'^# file: .+$')]:
        data=(source/(kind+'.txt')).read_bytes()
        if hashlib.sha256(data).hexdigest()!=record['evaluation'][kind]['sha256']:
            raise ValueError('wrong corpus')
        documents=[part.strip() for part in re.split(pattern,data.decode(),flags=re.M)[1:]
                   if len(part.strip())>=240]
        if len(documents)<4:
            raise ValueError('too few documents')
        for i,doc in enumerate(documents[:4]):
            name=kind+str(i)
            raw=doc[:240].encode()
            manifest[name]=hashlib.sha256(raw).hexdigest()
            (dest/(name+'.txt')).write_bytes(raw)
    if len(set(manifest.values()))!=8:
        raise ValueError('duplicate evaluation prefix')
    (dest/'windows.json').write_text(json.dumps(manifest,indent=2)+'\n')

def parse(path):
    lines=path.read_text().splitlines()
    label,n,value=lines.pop().split()
    rows=[list(map(int,line.split()[1:])) for line in lines if line.startswith('pair ')]
    if label!='loss' or int(n)!=len(rows) or any(len(r)!=3 for r in rows):
        raise ValueError('invalid score log')
    return [r[:2] for r in rows],[r[2] for r in rows],float(value)

def report(folder):
    rows=[]
    counts={}
    manifest=json.loads((folder/'windows.json').read_text())
    if len(manifest)!=8:
        raise ValueError('incomplete evaluation')
    for doc,sha in manifest.items():
        if hashlib.sha256((folder/(doc+'.txt')).read_bytes()).hexdigest()!=sha:
            raise ValueError('changed document')
        for name in ['v1','v2b']:
            pairs,top,loss=parse(folder/(name+'-'+doc+'.log'))
            if name=='v1':
                control,ref=pairs,top
            else:
                if pairs!=control:
                    raise ValueError('token histories differ')
                counts[doc]=sum(x!=y for x,y in zip(ref,top))
            rows.append(dict(document=doc,model=name,tokens=len(pairs),mean_nll=loss))
    data=estimate(rows)
    with (folder/'scores.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(dict(bootstrap=data,top1_mismatches=counts),indent=2,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--prepare',type=Path)
    a=p.parse_args()
    if a.prepare:
        prepare(a.prepare,a.folder)
    else:
        report(a.folder)
