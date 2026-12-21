"""Create a standalone stock GGUF sharing unchanged extents on Btrfs."""
from pathlib import Path
import os
import sys
import json
import struct
import ctypes as c
import fcntl
import hashlib
import numpy as np
sys.path.insert(0,'llama.cpp/gguf-py')
from gguf import GGUFReader

def share(src,out,start,end):
    assert end>=start and (out.tell()-start)%4096==0
    src.seek(start)
    n=min(end-start,(-start)%4096)
    out.write(src.read(n))
    length=(end-start-n)//4096*4096
    if length:
        # FICLONERANGE. No fallback to deep copying.
        fcntl.ioctl(out.fileno(),0x4020940D,struct.pack('=qQQQ',src.fileno(),start+n,length,out.tell()))
        out.seek(length,1)
        src.seek(start+n+length)
    out.write(src.read(end-src.tell()))

def main():
    root=Path('research/v3')
    name=json.loads((root/'allocation.json').read_text())['tensors'][0]
    base=Path('models/v2b.gguf')
    tmp=base.with_name('v3.partial')
    target=base.with_name('v3.gguf')
    assert not target.exists() and not tmp.exists()
    g=GGUFReader(str(base))
    source=GGUFReader('models/v2-bf16.gguf')
    old,=[t for t in g.tensors if t.name==name]
    bf,=[t for t in source.tensors if t.name==name]
    assert old.tensor_type.name=='IQ4_NL' and bf.tensor_type.name=='BF16' and old.n_bytes==359202816
    delta=old.n_elements//32*4
    assert delta%4096==0 and delta==79822848
    lib=c.CDLL(os.environ['V1']+'/build/bin/libggml-base.so')
    fn=lib.quantize_row_q5_0_ref
    fn.argtypes=[c.c_void_p,c.c_void_p,c.c_int64]
    fn.restype=None
    digest=hashlib.sha256()
    with base.open('rb',buffering=0) as src,tmp.open('xb',buffering=0) as out:
        header=bytearray(src.read(g.data_offset))
        for t in g.tensors:
            k=t.field.offset+8+len(t.name.encode())+4+8*len(t.shape)
            typ,off=struct.unpack_from('<IQ',header,k)
            assert typ==int(t.tensor_type) and off+g.data_offset==t.data_offset
            if t.name==name:struct.pack_into('<I',header,k,6)
            if t.data_offset>old.data_offset:struct.pack_into('<Q',header,k+4,off+delta)
        out.write(header)
        share(src,out,g.data_offset,old.data_offset)
        assert out.tell()==old.data_offset
        for expert in range(128):
            x=(bf.data[expert].view('<u2').astype('<u4')<<16).view('<f4')
            assert x.size==2688*1856 and np.isfinite(x).all()
            packed=np.empty(x.size//32*22,dtype='u1')
            fn(x.ctypes.data,packed.ctypes.data,x.size)
            digest.update(packed)
            assert out.write(packed)==packed.nbytes
        assert out.tell()==old.data_offset+old.n_bytes+delta
        share(src,out,old.data_offset+old.n_bytes,base.stat().st_size)
        os.fsync(out.fileno())
    assert tmp.stat().st_size==base.stat().st_size+delta
    check=GGUFReader(str(tmp))
    assert len(g.tensors)==len(check.tensors)
    for a,b in zip(g.tensors,check.tensors):
        assert a.name==b.name and tuple(a.shape)==tuple(b.shape)
        if a.name==name:
            assert b.tensor_type.name=='Q5_0' and hashlib.sha256(b.data).digest()==digest.digest()
        else:
            assert a.tensor_type==b.tensor_type and a.n_bytes==b.n_bytes
            assert np.array_equal(a.data.ravel()[:64],b.data.ravel()[:64])
            assert np.array_equal(a.data.ravel()[-64:],b.data.ravel()[-64:])
    os.link(tmp,target)
    tmp.unlink()
    print(json.dumps(dict(tensor=name,bytes=target.stat().st_size,delta=delta,sha256_tensor=digest.hexdigest()),indent=2))
if __name__=='__main__':main()
