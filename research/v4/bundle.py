"""Build a sparse two-file package. Never alter the original GGUF or the full sidecar."""
import os,sys,json,ctypes as c,hashlib,fcntl,struct
from pathlib import Path
sys.path.insert(0,'llama.cpp/gguf-py')
from gguf import GGUFReader
source=Path('models/v2b.gguf')
old=Path('results/v3/mixed')
plan=json.loads(Path('research/v4/selection.json').read_text())
records=json.loads((old/'index.json').read_text())
target=Path('models/v4-private')
stage=target.with_suffix('.partial')
assert not target.exists() and not stage.exists()
assert 0<len(plan['slots'])<=134
stage.mkdir()
tensors={t.name:t for t in GGUFReader(str(source)).tensors}
lib=c.CDLL(None,use_errno=True)
punch=lib.fallocate
punch.argtypes=[c.c_int,c.c_int,c.c_longlong,c.c_longlong]
payload=3429888
routes=[]
with source.open('rb') as base,(stage/'base.data').open('xb+') as dst,(old/'weights.bin').open('rb') as hi,(stage/'experts.data').open('xb+') as extra:
    assert hashlib.file_digest(hi,'sha256').hexdigest()==records['sha256']
    fcntl.ioctl(dst,0x40049409,base.fileno())
    for i,key in enumerate(plan['slots']):
        name,e,width,start=records['records'][key-1]
        tensor=tensors[name]
        assert tensor.tensor_type.name=='IQ4_NL' and tensor.n_bytes==128*2806272
        offset=tensor.data_offset+e*2806272
        assert offset>=0 and offset+2806272<=source.stat().st_size
        if punch(dst.fileno(),3,offset,2806272): raise OSError(c.get_errno(),'hole punch')
        hi.seek(start)
        block=hi.read(payload)
        assert len(block)==payload and extra.write(block)==payload
        routes.append([name,e,width,i*payload])
    for file in [dst,extra]:os.fsync(file.fileno())
    for key,(_,e,_,start) in zip(plan['slots'],routes):
        name,_,_,src=records['records'][key-1]
        offset=tensors[name].data_offset+e*2806272
        dst.seek(offset)
        assert not any(dst.read(2806272))
        hi.seek(src);extra.seek(start)
        assert hi.read(payload)==extra.read(payload) and len(os.pread(extra.fileno(),payload,start))==payload
    extra.seek(0)
    digest=hashlib.file_digest(extra,'sha256').hexdigest()
manifest=dict(records=routes,sha256=digest,extra=len(routes)*(payload-2806272),
              base_bytes=source.stat().st_size,active_bytes=source.stat().st_size+plan['extra_bytes'])
(stage/'index.json').write_text(json.dumps(manifest))
stage.rename(target)
print(len(routes),manifest['active_bytes'],digest)
