"""Inspect actual per-expert counts in the saved calibration matrix."""
import json
import re
import sys
import numpy as np
from lab import OUT, sha, require
sys.path.insert(0,'llama.cpp/gguf-py')
from gguf import GGUFReader

data=OUT/'calibrated'
matrix=data/'importance.gguf'
reader=GGUFReader(str(matrix))
counts={}
for tensor in reader.tensors:
    match=re.fullmatch(r'blk\.(\d+)\.ffn_(up|down)_exps\.weight\.counts',tensor.name)
    if not match:
        continue
    layer,direction=match.groups()
    values=tensor.data.flatten()
    require(len(values)==128 and np.isfinite(values).all() and (values>=0).all(),'invalid counts')
    counts.setdefault(layer,{})[direction]=values.tolist()
require(len(counts)==23,'expected 23 routed layers')
missing={}
total=0
for layer,pair in counts.items():
    require(pair['up']==pair['down'],'routing mismatch')
    total+=sum(pair['up'])
    unseen=[i for i,n in enumerate(pair['up']) if n==0]
    if unseen:
        missing[layer]=unseen
log=(data/'train.log').read_text()
chunks,size=map(int,re.search(r'computing over (\d+) chunks, n_ctx=(\d+)',log).groups())
require(total==chunks*size*6*len(counts),'unexpected selection count')
print(json.dumps(dict(matrix=sha(matrix),train=sha(data/'train.txt'),chunks=chunks,context=size,
                      peak_c=float(re.search(r'Sampled peak ([\d.]+)',log)[1]),
                      selections=int(total),unseen=missing),indent=2))
