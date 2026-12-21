"""Use routed activation second moments without forming a dense covariance matrix."""
from pathlib import Path
import sys,json,re,os,csv
sys.path.insert(0,'research/v3')
from rank import read,codec,c,np,GGUFReader
root=Path('results/v3/mixed')
index=json.loads((root/'index.json').read_text())['records']
weight={t.name:t for t in GGUFReader('models/v2-bf16.gguf').tensors}
lib=c.CDLL(os.environ['V1']+'/build/bin/libggml-base.so')
acts=[read(i)[0] for i in range(8)]
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['slot','name','expert','domain','routed','diagonal_gain','full_gain'])
for slot,(name,e,width,offset) in enumerate(index):
    layer=int(name.split('.')[1])
    tensor=weight[name]
    ix=np.linspace(0,tensor.data.shape[1]-1,64,dtype=int)
    x=(tensor.data[e,ix].view('<u2').astype('<u4')<<16).view('<f4')
    assert x.shape==(64,width) and np.isfinite(x).all()
    errors=[(x-codec(lib,x,k)).astype(float) for k in ['iq4_nl','q5_0']]
    for domain,trace in enumerate(acts):
        group=trace[layer]
        ii,jj=np.where(group['ids']==e)
        data=group['up'][ii] if '_up_' in name else group['act'][ii,jj]
        data=data.astype(float)
        assert data.shape==(len(ii),width)
        # Odd rows and disjoint conversations reserved for validation.
        d0,d1=[d[int(domain>=4)::2] for d in errors]
        diag=float(((d0*d0-d1*d1).sum(axis=0)*(data*data).sum(axis=0)).sum())
        full=float(np.square(data@d0.T).sum()-np.square(data@d1.T).sum())
        assert np.isfinite([diag,full]).all()
        writer.writerow([slot+1,name,e,domain,len(ii),diag,full])
