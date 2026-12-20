"""Measure routing coverage and paired expert overlap across synthetic histories."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
from splits import generate

HERE=Path(__file__).parent
REFERENCE=json.loads((HERE/'coverage.json').read_text())
LAYERS=sorted(map(int,REFERENCE))

def prepare(folder):
    docs=list(generate())
    digest=sha256(('\n\n'.join(docs)+'\n').encode()).hexdigest()
    assert digest==json.loads((HERE/'split-check.json').read_text())['sha256']
    for i in range(32):
        path=folder/f'{i:02}.txt'
        data='\n\n'.join(docs[i*4:i*4+4])
        if path.exists():
            assert path.read_text()==data
        else:
            path.write_text(data)

def load(folder,name):
    log=(folder/(name+'.log')).read_text().splitlines()
    raw=(folder/(name+'.bin')).read_bytes()
    err=(folder/(name+'.err')).read_text(errors='replace')
    peak=float(re.search(r'Sampled peak ([\d.]+)',err)[1])
    assert peak<80 and float(re.search(r'sensors, ([\d.]+) C',err)[1])<58
    offset=0
    ids={}
    pairs=[]
    for line in log:
        if line.startswith('pair '):
            pairs.append(tuple(map(int,line.split()[1:3])))
        if not line.startswith('ids '):
            continue
        layer,n,start=map(int,line.split()[1:])
        assert layer not in ids and layer in LAYERS and start==offset and 1<n<=256
        offset+=n*24
        if offset>len(raw): raise ValueError("truncated expert tensor")
        rows=list(struct.iter_unpack('<6i',raw[start:offset]))
        assert all(len(set(row))==6 and min(row)>=0 and max(row)<128 for row in rows)
        ids[layer]=rows
    assert sorted(ids)==LAYERS and offset==len(raw)
    assert all(len(rows)==len(pairs)+1 for rows in ids.values())
    assert log[-1].split()[:2]==['loss',str(len(pairs))]
    return ids,pairs,peak

def counts(rows):
    counter=Counter(e for row in rows for e in row)
    return [counter[e] for e in range(128)]

def check(folder,name):
    ids,pairs,peak=load(folder,name)
    if name=='v1-00':
        for layer,rows in ids.items():
            assert counts(rows)==REFERENCE[str(layer)]['counts']
    print(name,len(pairs)+1,peak)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--check')
    args=p.parse_args()
    prepare(args.folder)
    if args.check:
        check(args.folder,args.check)
