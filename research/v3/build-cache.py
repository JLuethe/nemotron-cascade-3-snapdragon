from pathlib import Path
d=Path('results/v3/resident')
d.mkdir()
from cpu_module import compile_module

def transform(text,i):
    j=text.index('    // reset current_chunk',i)
    k=text.index('        const char * src0_cur =',j)
    end=text.index('\n',k)
    text=(text[:i]+Path('research/v3/resident.h').read_text()+text[i:j]+
          '    struct expert_bank *bank=bank_for(src0,ids);\n    if(bank && ith==0) prepare_bank(bank,src0,matrix_row_counts);\n'+
          text[j:k].replace('if (ggml_compute_forward_mul_mat_id_tiled(', 'if (!bank && ggml_compute_forward_mul_mat_id_tiled(')+
          '        const char * src0_cur = bank ? (const char *)bank->data + bank->map[cur_a]*nb02 : (const char *)src0->data+cur_a*nb02;'+text[end:])
    return text

compile_module(d.resolve(),transform)
