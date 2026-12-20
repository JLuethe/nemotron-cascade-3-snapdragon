"""Validate V1 routing and compare down projections on captured squared ReLU."""
from pathlib import Path
import argparse
import ctypes as c
import json
import numpy as np
from slice_check import sample, roundtrip

def load(log,raw,layers):
    offset=0
    output={}
    for line in log.read_text().splitlines():
        if not line.startswith(('ids ','act ')):
            continue
        kind,layer,count,start=line.split()
        layer,count,start=int(layer),int(count),int(start)
        if start!=offset or layer not in layers or not 1<=count<=256 or (layer,kind) in output:
            raise ValueError('invalid trace header')
        ids=kind=='ids'
        shape=(count,6) if ids else (count,6,1856)
        x=np.memmap(raw,mode='r',offset=start,dtype='<i4' if ids else '<f4',shape=shape)
        if ids:
            if x.min()<0 or x.max()>=128 or (np.diff(np.sort(x),axis=1)==0).any():
                raise ValueError('invalid expert id')
        elif not np.isfinite(x).all() or x.min()<0:
            raise ValueError('invalid squared activation')
        offset+=x.nbytes
        output[layer,kind]=x
    if (offset!=raw.stat().st_size or len(output)!=2*len(layers)
            or len({len(x) for x in output.values()})!=1):
        raise ValueError('incomplete trace')
    return output

def evaluate(args):
    config=json.loads((args.source/'config.json').read_text())
    layers=[i for i,ch in enumerate(config['hybrid_override_pattern']) if ch=='E']
    assert len(layers)==23
    traces=load(args.log,args.raw,layers)
    index=json.loads((args.source/'model.safetensors.index.json').read_text())['weight_map']
    lib=c.CDLL(str(args.library.resolve()))
    result={}
    for layer in layers:
        ids,act=traces[layer,'ids'],traces[layer,'act']
        counts=np.bincount(ids.flatten(),minlength=128)
        ordered=sorted(np.flatnonzero(counts).tolist(),key=lambda e:(counts[e],e))
        row=dict(counts=counts.tolist(),unseen=np.flatnonzero(counts==0).tolist())
        result[layer]=row
        for label,e in [('rare',ordered[0]),('frequent',ordered[-1])]:
            name=f'backbone.layers.{layer}.mixer.experts.{e}.down_proj.weight'
            path=args.source/index[name]
            if not path.exists():
                raise FileNotFoundError(path)
            w=sample(path,name,32)
            inputs=act[ids==e].astype(float).T
            original=w.astype(float)@inputs
            if not np.linalg.norm(original)>0:
                raise ValueError('zero projection')
            row[label]=dict(expert=e,selected=int(counts[e]))
            for kind,block in [('q4_0',18),('iq4_nl',18),('q5_0',22)]:
                restored,_=roundtrip(lib,w,kind,block)
                row[label][kind]=dict(weight=float(np.linalg.norm(restored-w)/np.linalg.norm(w.astype(float))),
                     projection=float(np.linalg.norm(restored@inputs-original)/np.linalg.norm(original)))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['source','library','log','raw']:
        p.add_argument(key,type=Path)
    print(json.dumps(evaluate(p.parse_args()),indent=2,allow_nan=False))
