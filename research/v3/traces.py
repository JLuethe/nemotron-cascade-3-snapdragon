"""Read checked per-token observations. Raw captures stay private."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import numpy as np
D=Path('results/v3')
OUT=Path('research/v3')
def read(i):
    assert (D/f'{i}.ok').exists()
    p=D/f'{i}.bin'
    if p.exists():
        data=p.read_bytes()
    else:
        data=subprocess.check_output(['zstd','-qdc',str(p)+'.zst'])
    assert (D/f'{i}.txt').read_text().strip()==(OUT/'conversations.txt').read_text().strip().split('\n---\n')[i]
    pos=0
    layers={}
    lines=(D/f'{i}.log').read_text().splitlines()
    for line in lines:
        if not line.startswith(('ids ','up ','act ')):continue
        kind,layer,n,start=line.split()
        n=int(n)
        assert int(start)==pos and 1<n<=256
        shape={'ids':(n,6),'up':(n,2688),'act':(n,6,1856)}[kind]
        x=np.frombuffer(data,dtype='<i4' if kind=='ids' else '<f4',offset=pos,count=int(np.prod(shape))).reshape(shape)
        assert np.isfinite(x).all()
        if kind=='ids':assert x.min()>=0 and x.max()<128 and all(len(set(r))==6 for r in x)
        stage=layers.setdefault(int(layer),{})
        assert kind not in stage
        stage[kind]=x
        pos+=x.nbytes
    assert len(layers)==23 and pos==len(data) and all(set(x)=={'ids','up','act'} for x in layers.values())
    assert all(len(x)==n for row in layers.values() for x in row.values())
    assert int(lines[-1].split()[1])==n-1
    return layers,dict(case=i,tokens=n,loss=float(lines[-1].split()[2]),sha256=hashlib.sha256(data).hexdigest(),
        peak=float(re.search(r'Sampled peak ([\d.]+)',(D/f'{i}.err').read_text(errors='replace'))[1]))

if __name__=='__main__':
    meta=[]
    for i in range(8):
        layers,record=read(i)
        meta.append(record)
        path=D/f'{i}.bin'
        if path.exists():
            compressed=Path(str(path)+'.zst')
            subprocess.run(['zstd','-1','-q',str(path)],check=True)
            assert hashlib.sha256(subprocess.check_output(['zstd','-qdc',compressed])).hexdigest()==record['sha256']
            path.unlink()
        print(record,flush=True)
    (OUT/'capture.json').write_text(json.dumps(meta,indent=2)+'\n')
