"""Generate only selected Q5_0 banks. Leave the entire V2b file untouched."""
from build import GGUFReader,c,os,np,Path,json,hashlib
from layout import layout
import re
root=Path('results/v3/mixed')
root.mkdir()
src={t.name:t for t in GGUFReader('models/v2-bf16.gguf').tensors}
base={t.name:t for t in GGUFReader('models/v2b.gguf').tensors}
lib=c.CDLL(os.environ['V1']+'/build/bin/libggml-base.so')
fn=lib.quantize_row_q5_0_ref
fn.argtypes=[c.c_void_p,c.c_void_p,c.c_int64]
fn.restype=None
index,banks,extra=layout()
records=[]
digest=hashlib.sha256()
with (root/'weights.tmp').open('xb') as out:
    for name,e in sorted(index):
        if index[name,e][0]!=22: continue
        assert re.fullmatch(r'blk\.\d+\.ffn_(up|down)_exps\.weight',name)
        assert base[name].tensor_type.name=='IQ4_NL' and src[name].tensor_type.name=='BF16'
        assert tuple(src[name].shape)==tuple(base[name].shape)
        x=(src[name].data[e].view('<u2').astype('<u4')<<16).view('<f4')
        assert x.size==2688*1856 and x.flags.c_contiguous and np.isfinite(x).all()
        packed=np.empty(x.size//32*22,dtype='u1')
        fn(x.ctypes.data,packed.ctypes.data,x.size)
        records.append([name,e,int(src[name].shape[0]),out.tell()])
        digest.update(packed)
        assert out.write(packed)==packed.nbytes
    assert len(records)==134 and out.tell()==459604992
    out.flush()
    os.fsync(out.fileno())
(root/'weights.tmp').rename(root/'weights.bin')
manifest=dict(records=records,extra=extra,sha256=digest.hexdigest())
(root/'index.json').write_text(json.dumps(manifest))
print(len(records),extra,digest.hexdigest())
