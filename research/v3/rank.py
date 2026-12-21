"""Compare 32 rows per expert, using disjoint conversations AND disjoint rows."""
import ctypes as c
import json
import os
import sys
import numpy as np
from traces import D, OUT, read
sys.path.insert(0,'llama.cpp/gguf-py')
from gguf import GGUFReader

def codec(lib,x,kind):
    block,size={'iq4_nl':(32,18),'q5_0':(32,22),'q4_K':(256,144),'q6_K':(256,210)}[kind]
    width=x.shape[1]
    if width%block:
        x=np.pad(x,((0,0),(0,block-width%block)))
    encoded=np.empty(x.size//block*size,dtype='u1')
    y=np.empty_like(x)
    for name,a,b in [('quantize_row_'+kind+'_ref',x,encoded),('dequantize_row_'+kind,encoded,y)]:
        f=getattr(lib,name)
        f.argtypes=[c.c_void_p,c.c_void_p,c.c_int64]
        f.restype=None
        f(a.ctypes.data,b.ctypes.data,x.size)
    assert np.isfinite(y).all()
    return y[:,:width]

def stats():
    scores={}
    for i in range(8):
        layers,_=read(i)
        for l,row in layers.items():
            ids=row['ids'].ravel()
            for side,width in [('up',2688),('down',1856)]:
                key=f'blk.{l}.ffn_{side}_exps.weight'
                if key not in scores:scores[key]=np.zeros((2,128,width),dtype=np.float64)
                act=np.repeat(row['up'],6,axis=0) if side=='up' else row['act'].reshape(-1,width)
                np.add.at(scores[key][i//4],ids,act.astype(float)**2)
        del layers
    return scores

def evaluate():
    lib=c.CDLL(os.environ['V1']+'/build/bin/libggml-base.so')
    weights=GGUFReader('models/v2-bf16.gguf')
    scores=stats()
    records=[]
    for t in weights.tensors:
        if t.name not in scores:continue
        assert t.tensor_type.name=='BF16'
        # Deterministic stratified row pairs. Avoid treating adjacent calibration rows as validation.
        ix=np.linspace(0,t.data.shape[1]-1,32,dtype=int)
        for e in range(128):
            x=(t.data[e,ix].view('<u2').astype('<u4')<<16).view('<f4')
            assert x.shape==(32,scores[t.name].shape[2]) and x.flags.c_contiguous
            values=[]
            for kind in ('iq4_nl','q5_0','q4_K','q6_K'):
                diff=(x-codec(lib,x,kind)).astype(float)**2
                values.append([float(diff[i::2].sum(0)@scores[t.name][i,e])*t.data.shape[1]/16 for i in range(2)])
            records.append((t.name,e,values))
    assert len(records)==5888
    loss=np.array([r[2] for r in records])
    gain=loss[:,0,0]-loss[:,1,0]
    assert np.isfinite(loss).all()
    order=np.argsort(-gain,kind='stable')
    tensor_gain=gain.reshape(46,128).sum(1)
    tensors=np.argsort(-tensor_gain,kind='stable')
    names=[r[0] for r in records[::128]]
    report={'tensors':[names[j] for j in tensors],'coverage':(loss[:,0,:]>0).sum(0).tolist(),'budgets':[]}
    unit=2688*1856//8
    for mib in (0,80,160,320,438,768,1536,2048):
        for mode in ('expert','tensor','padded_K'):
            pick=np.zeros(len(records),dtype=bool)
            if mode=='expert':
                pick[order[:mib*2**20//unit]]=True
                pick &= gain>0
            elif mode=='tensor':
                pick.reshape(46,128)[tensors[:mib*2**20//(unit*128)]]=True
            else:
                widths=np.array([2688 if '_up_' in r[0] else 1856 for r in records])
                blocks=(widths+255)//256*(2688*1856//widths)
                base=int((blocks*144).sum()-len(records)*unit*18//4)
                budget=mib*2**20-base
                if budget<0:continue
                k_gain=loss[:,2,0]-loss[:,3,0]
                for j in np.argsort(-k_gain/blocks):
                    if k_gain[j]>0 and budget>=blocks[j]*66:
                        pick[j]=True
                        budget-=int(blocks[j]*66)
            fmt=pick.astype(int)+(2 if mode=='padded_K' else 0)
            ratio=loss[np.arange(len(fmt)),fmt].sum(0)/loss[:,0].sum(0)
            cost=mib*2**20-budget if mode=='padded_K' else int(pick.sum())*unit
            report['budgets'].append(dict(mib=mib,mode=mode,extra=cost,promoted=int(pick.sum()),train=ratio[0],held=ratio[1]))
    with (OUT/'sensitivity.csv').open('w') as f:
        print('tensor,expert,train_gain,held_gain',file=f)
        for i in order:
            print(f'{records[i][0]},{records[i][1]},{gain[i]:.10g},{loss[i,0,1]-loss[i,1,1]:.10g}',file=f)
    (OUT/'allocation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__': evaluate()
