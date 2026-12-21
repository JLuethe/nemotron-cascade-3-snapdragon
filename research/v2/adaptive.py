"""Allocate a Q5_0 budget by measured IQ4_NL error reduction on calibration rows."""
from pathlib import Path
import ctypes as c
import json
import sys
import numpy as np
from slice_check import roundtrip
from lab import OUT,sha
sys.path.insert(0,'llama.cpp/gguf-py')
from gguf import GGUFReader


def choose(gains,budget):
    if budget<0 or budget>len(gains) or not np.isfinite(gains).all():
        raise ValueError('invalid allocation')
    return set(np.argsort(-np.asarray(gains),kind='stable')[:budget].tolist())


def main():
    lib=c.CDLL(str(Path(sys.argv[1]).resolve()))
    matrix=OUT/'calibrated/importance.gguf'
    assert sha(matrix)==json.loads((OUT/'v2a.json').read_text())['matrix']
    tensors={t.name:t.data for t in GGUFReader(str(matrix)).tensors}
    weights=GGUFReader('models/v2-bf16.gguf')
    entries=[]
    for tensor in weights.tensors:
        name=tensor.name
        if not name.endswith(('_up_exps.weight','_down_exps.weight')):
            continue
        counts=tensors[name+'.counts'].reshape(128)
        scales=tensors[name+'.in_sum2'].reshape(128,-1)
        assert tensor.tensor_type.name=='BF16' and tensor.data.shape[0]==128
        for expert in range(128):
            # Train and validate on disjoint adjacent rows to limit disk traffic.
            x=(tensor.data[expert,:8].view('<u2').astype('<u4')<<16).view('<f4')
            assert x.shape==(8,scales.shape[1]) and np.isfinite(x).all()
            w=scales[expert].astype(float)
            scores=[]
            for kind,size in [('iq4_nl',18),('q5_0',22)]:
                y,_=roundtrip(lib,x,kind,size)
                scores.append(((y-x)**2 @ w).reshape(2,4).sum(axis=1))
            entries.append((name,expert,float(counts[expert]),scores))
    assert len(entries)==46*128
    loss=np.array([r[-1] for r in entries])
    gains=loss[:,0,0]-loss[:,1,0]
    assert np.isfinite(loss).all()
    budget=len(entries)//8
    adaptive=choose(gains,budget)
    frequency=choose([r[2] for r in entries],budget)
    layers=gains.reshape(46,128).sum(axis=1)
    groups=choose(layers,budget//128)
    layer={128*i+j for i in groups for j in range(128)}
    extra=1856*2688//8
    result=dict(rows_per_split=4,units=len(entries),unit_extra_bytes=extra,policies={})
    for key,selection in [('iq4_nl',set()),('frequency',frequency),('tensor',layer),
                          ('adaptive',adaptive),('q5_0',set(range(len(entries))))]:
        mask=np.array([int(i in selection) for i in range(len(entries))])
        ratio=loss[np.arange(len(entries)),mask].sum(axis=0)/loss[:,0].sum(axis=0)
        result['policies'][key]=dict(promoted=len(selection),extra_bytes=len(selection)*extra,
                                    train_ratio=ratio[0],held_out_ratio=ratio[1])
    result['tensor_gains']={entries[j*128][0]:float(score) for j,score in enumerate(layers)}
    result['promotions']={name:[i for i in range(128) if j+i in adaptive]
                          for j,(name,*_) in enumerate(entries) if j%128==0}
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
