"""Recover stock whole-bank V3 via the mixed executor on top of V2b."""
from build import GGUFReader,Path,hashlib,json
from cpu_module import compile_module
from runpy import run_path
m=Path('research/v3')
target=json.loads((m/'model.json').read_text())
t,=[t for t in GGUFReader('models/v3.gguf').tensors if t.name==target['tensor']]
assert t.name=='blk.47.ffn_up_exps.weight' and t.tensor_type.name=='Q5_0'
assert hashlib.sha256(t.data).hexdigest()==target['sha256_tensor']
cfg=run_path(str(m/'build-mixed.py'))
out=Path('results/v3/recovery')
out.mkdir()
(out/'routes.h').write_text('static const struct {const char *name; int width; int slots[128];} routes[]={{"blk.47.ffn_up_exps.weight",2688,{'+','.join(map(str,range(1,129)))+'}}};')
def reference(s,i):
    return (cfg['transform'](s,i).replace('results/v3/mixed/weights.bin','models/v3.gguf')
            .replace('459604992',str(target['bytes'])+'ULL')
            .replace('mixed_data+(size_t)','mixed_data+'+str(t.data_offset)+'ULL+(size_t)'))
compile_module(out.resolve(),reference)
