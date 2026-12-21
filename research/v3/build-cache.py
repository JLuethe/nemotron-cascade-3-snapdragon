"""Private b12973 CPU module, reusing only the original link inputs."""
from pathlib import Path
import json
import os
import shlex
import subprocess

root=Path(os.environ['V1'])
src=root/'llama.cpp'
out=Path('results/v3/resident').resolve()
out.mkdir()
pin=subprocess.check_output(['git','rev-parse','HEAD'],cwd=src,text=True).strip()
if pin!='59b716523f1ba73be12a9f0f51eb4c072b7fa523':
    raise ValueError(pin)
unit=src/'ggml/src/ggml-cpu/ggml-cpu.c'
entry,=[r for r in json.loads((root/'build/compile_commands.json').read_text()) if Path(r['file'])==unit]
cwd=Path(entry['directory'])
text=unit.read_text()
i=text.index('static void ggml_compute_forward_mul_mat_id(')
j=text.index('    // reset current_chunk',i)
k=text.index('        const char * src0_cur =',j)
end=text.index('\n',k)
text=(text[:i]+Path('research/v3/resident.h').read_text()+text[i:j]+
      '    struct expert_bank *bank=bank_for(src0,ids);\n    if(bank && ith==0) prepare_bank(bank,src0,matrix_row_counts);\n'+
      text[j:k].replace('if (ggml_compute_forward_mul_mat_id_tiled(', 'if (!bank && ggml_compute_forward_mul_mat_id_tiled(')+
      '        const char * src0_cur = bank ? (const char *)bank->data + bank->map[cur_a]*nb02 : (const char *)src0->data+cur_a*nb02;'+text[end:])
copy=out/'ggml-cpu.c'
copy.write_text(text)
cc=shlex.split(entry['command'])
obj=cc[cc.index('-o')+1]
cc[cc.index('-o')+1]=str(out/'prefix.o')
cc[cc.index(str(unit))]=str(copy)
subprocess.run(cc,cwd=cwd,check=True)
ld=shlex.split((cwd/'CMakeFiles/ggml-cpu.dir/link.txt').read_text())
ld[ld.index(obj)]=str(out/'prefix.o')
ld[ld.index('-o')+1]=str(out/'libggml-cpu.so.1')
ld=[arg for arg in ld if not arg.startswith('-Wl,--dependency-file=')]
subprocess.run(ld,cwd=cwd,check=True)
