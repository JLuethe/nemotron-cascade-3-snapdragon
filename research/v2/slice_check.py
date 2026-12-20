"""Small CPU quantization checks on verified original BF16 expert slices."""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
import struct
import numpy as np


def sample(path, name, rows):
    with path.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]
        if not 0<n<32*1024**2:
            raise ValueError('invalid header size')
        meta=json.loads(f.read(n))[name]
        height,width=meta['shape']
        start,end=meta['data_offsets']
        if meta['dtype']!='BF16' or end-start!=height*width*2 or width%32 or not 0<rows<=height:
            raise ValueError('unexpected tensor type or shape')
        f.seek(8+n+start)
        raw=f.read(rows*width*2)
    return (np.frombuffer(raw,dtype='<u2').astype('<u4')<<16).view('<f4').reshape(rows,width)


def roundtrip(lib,x,kind,block):
    encoded=np.zeros(x.size//32*block,dtype='u1')
    decoded=np.zeros_like(x)
    for fn,a,b in [(f'quantize_row_{kind}_ref',x,encoded),(f'dequantize_row_{kind}',encoded,decoded)]:
        func=getattr(lib,fn)
        func.argtypes=[c.c_void_p,c.c_void_p,c.c_int64]
        func.restype=None
        func(a.ctypes.data,b.ctypes.data,x.size)
    if not np.isfinite(decoded).all():
        raise ValueError('nonfinite reconstruction')
    return decoded.astype(float),encoded.nbytes


def evaluate(x,lib):
    # Common seeded probes. These are not captured model activations.
    probes=np.random.default_rng(20261220).standard_normal((x.shape[1],16))
    def relative(a,b):
        return float(np.linalg.norm(a-b)/np.linalg.norm(b))
    info={}
    for kind,block in [('q4_0',18),('iq4_nl',18),('q5_0',22)]:
        y,n=roundtrip(lib,x,kind,block)
        info[kind]=dict(bytes=n,weight_relative_l2=relative(y,x.astype(float)),
                        probe_relative_l2=relative(y@probes,x@probes))
    return info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('library',type=Path)
    p.add_argument('--rows',type=int,default=32)
    args=p.parse_args()
    lib=c.CDLL(str(args.library.resolve()))
    # Only finalized shards previously verified by scripts/download.py.
    manifest=json.loads((args.source.parent/'manifest.json').read_text())
    index=json.loads((args.source/'model.safetensors.index.json').read_text())['weight_map']
    result={}
    for entry in manifest:
        name=entry['rfilename']
        path=args.source/name
        if not name.endswith('.safetensors') or not path.is_file():
            continue
        if path.stat().st_size!=entry['size']:
            raise ValueError('shard size mismatch')
        for direction in ('down','up'):
            names=sorted(k for k,v in index.items() if v==name and '.experts.' in k and k.endswith(direction+'_proj.weight'))
            if names:
                key=names[0]
                x=sample(path,key,args.rows)
                result[key]=dict(shape=x.shape,slice_fp32_sha256=hashlib.sha256(x).hexdigest(),
                                 results=evaluate(x,lib))
    if not result:
        raise ValueError('no finalized expert shards')
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
