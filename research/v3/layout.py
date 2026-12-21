"""Construct two contiguous projection banks and check original expert indexing."""
import csv
from pathlib import Path
from collections import defaultdict

def layout(limit=80<<20):
    with Path(__file__).with_name('sensitivity.csv').open() as f:
        rows=list(csv.DictReader(f))
    blocks=1856*2688//32
    delta=4*blocks
    banks=defaultdict(list)
    index={}
    used=0
    for r in sorted(rows,key=lambda r:-float(r['train_gain'])):
        key=r['tensor'],int(r['expert'])
        assert key not in index
        size=18
        if float(r['train_gain'])>0 and used+delta<=limit:
            size=22
            used+=delta
        bank=banks[key[0],size]
        index[key]=(size,len(bank)*blocks*size)
        bank.append(key[1])
    assert len(index)==5888 and len(set(t for t,_ in index))==46
    for (name,expert),(size,offset) in index.items():
        assert 0<=expert<128 and offset%32==0
        assert banks[name,size][offset//(blocks*size)]==expert
    assert used<=limit
    return index,banks,used

if __name__=='__main__':
    assert layout(0)[2]==0
    index,banks,used=layout()
    assert sum(s==22 for s,_ in index.values())==134
    print(len(index),len(banks),used)
