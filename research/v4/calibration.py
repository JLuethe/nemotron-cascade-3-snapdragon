"""Hold routes and activations fixed. Decode the actual V2a and V2b IQ4_NL blocks."""
from pathlib import Path
import csv,os,sys,json
sys.path.insert(0,'research/v3')
from rank import read,c,np,GGUFReader

def tensors(path):return {t.name:t for t in GGUFReader(str(path)).tensors}
ref=tensors('models/v2-bf16.gguf')
variants=[tensors(Path('results/v2/calibrated/location').read_text().strip()),tensors('models/v2b.gguf')]
lib=c.CDLL(os.environ['V1']+'/build/bin/libggml-base.so')
decode=lib.dequantize_row_iq4_nl
decode.argtypes=[c.c_void_p,c.c_void_p,c.c_int64]
decode.restype=None
traces=[read(i)[0] for i in range(4,8)]
records=json.loads(Path('results/v3/mixed/index.json').read_text())['records']
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('slot,side,layer,expert,domain,hits,v2a_weight,v2b_weight,v2a_output,v2b_output'.split(','))
for k,(name,e,width,_) in enumerate(records,1):
    layer=int(name.split('.')[1])
    side='up' if '_up_' in name else 'down'
    mat=ref[name]
    ix=np.linspace(0,mat.data.shape[1]-1,64,dtype=int)[1::2]
    x=(mat.data[e,ix].view('<u2').astype('<u4')<<16).view('<f4')
    assert x.shape==(32,width) and mat.tensor_type.name=='BF16'
    errors=[]
    for variant in variants:
        t=variant[name]
        assert t.tensor_type.name=='IQ4_NL'
        a=np.ascontiguousarray(t.data[e,ix])
        assert a.nbytes==x.size//32*18
        y=np.empty_like(x,order='C')
        decode(a.ctypes.data,y.ctypes.data,y.size)
        assert np.isfinite(y).all()
        errors.append((x-y).astype(float))
    for d,trace in enumerate(traces,4):
        r=trace[layer]
        i,j=np.where(r['ids']==e)
        act=(r['up'][i] if side=='up' else r['act'][i,j]).astype(float)
        assert act.shape==(len(i),width)
        w.writerow([k,side,layer,e,d,len(i),*[np.square(z).sum() for z in errors],
                    *[np.square(act@z.T).sum() for z in errors]])
