"""Specialize b12973 dispatch without modifying any shared checkout."""
import hashlib
import json
import re
from pathlib import Path
from layout import layout
import sys
v4=sys.argv[1:]==['--v4']
probe=sys.argv[1:]==['--probe']
d=Path('models/v4-private' if v4 else 'results/v3/mixed')
output=Path('results/v4/module') if v4 else d
if probe:output=Path('results/v4/probe')
output.mkdir(exist_ok=True)
weights=d/('experts.data' if v4 else 'weights.bin')
index=json.loads((d/'index.json').read_text())
with weights.open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()==index['sha256']
routes={}
for i,(name,e,width,offset) in enumerate(index['records']):
    assert re.fullmatch(r'blk\.\d+\.ffn_(up|down)_exps\.weight',name)
    assert width in (1856,2688) and 0<=e<128 and offset==i*3429888
    slots=routes.setdefault((name,width),[0]*128)
    assert not slots[e]
    slots[e]=i+1
expected=sorted(k for k,v in layout()[0].items() if v[0]==22)
if v4:
    slots=json.loads(Path('research/v4/selection.json').read_text())['slots']
    expected=[expected[key-1] for key in slots]
assert expected and [(r[0],r[1]) for r in index['records']]==expected
assert weights.stat().st_size==len(expected)*3429888
with (output/'routes.h').open('w') as f:
    print('static const struct {const char *name; int width; int slots[128];} routes[]={',file=f)
    for (name,width),slots in routes.items():
        print('{"%s",%d,{%s}},'%(name,width,','.join(map(str,slots))),file=f)
    print('};',file=f)
from cpu_module import compile_module

def transform(text,i):
    end=text.index('    ggml_compute_forward_mul_mat_id_scale(params, dst);',i)
    part=text[i:end]
    def change(old,new):
        nonlocal part
        assert part.count(old)==1,old
        part=part.replace(old,new)
    change('    // reset current_chunk','    const int *slots=route_for(src0);\n    // reset current_chunk')
    change('if (ggml_compute_forward_mul_mat_id_tiled(','''int slot=slots ? slots[cur_a] : 0;
            if(ith==0 && mixed_data) {
                if(slot) routed+=cne1;
                else native+=cne1;
            }
            if (!slot && ggml_compute_forward_mul_mat_id_tiled(''')
    pos=part.index('        const char * src0_cur =')
    part=part[:pos]+'''        struct ggml_tensor promoted;
            const struct ggml_tensor *weight=src0;
            const char *src0_cur=(const char *)src0->data+cur_a*nb02;
            if(slot) {
                promoted=*src0;
                promoted.type=GGML_TYPE_Q5_0;
                promoted.nb[0]=ggml_type_size(promoted.type);
                promoted.nb[1]=ggml_row_size(promoted.type,ne00);
                promoted.nb[2]=promoted.nb[1]*ne01;
                GGML_ASSERT(promoted.nb[2]==3429888);
                promoted.ne[2]=1;
                promoted.nb[3]=promoted.nb[2];
                src0_cur=mixed_data+(size_t)(slot-1)*promoted.nb[2];
                promoted.data=mixed_data+(size_t)(slot-1)*promoted.nb[2];
                weight=&promoted;
            }'''+part[part.index('\n',pos):]
    change('dst, src0, src1, ids, cur_a,','dst, weight, src1, ids, cur_a,')
    text=text[:i]+Path('research/v3/mixed.h').read_text()+part+text[end:]
    if probe:
        key='int slot=slots ? slots[cur_a] : 0;'
        assert text.count(key)==1
        text=text.replace(key,key+' if(slot && slot!=atoi(getenv("V4_TEST_SLOT")?getenv("V4_TEST_SLOT"):"0"))slot=0;')
    if v4:
        text=text.replace('results/v3/mixed/weights.bin',str(weights)).replace('459604992',str(weights.stat().st_size))
        text=text.replace('if (!getenv("CASCADE_MIXED")) return;', 'GGML_ASSERT(getenv("CASCADE_MIXED"));')
    return text

compile_module(output.resolve(),transform)
