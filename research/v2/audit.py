"""Create a V2b rule inventory from V1 metadata, or compare preserved tensor bytes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from gguf import GGUFReader

rules = [
    (r"blk\.\d+\.ffn_(up|down)_exps\.weight","IQ4_NL"),
    (r"blk\.\d+\.(ssm_(in|out)|attn_(q|k|v|output)|ffn_(up|down)_shexp)\.weight","Q8_0"),
    (r"(output|token_embd)\.weight","Q8_0"),
]


def inventory(reader):
    result = {}
    for t in reader.tensors:
        name, dtype = t.name,t.tensor_type.name
        matches = [kind for regex,kind in rules if re.fullmatch(regex,name)]
        if dtype=="F32":
            matches.append("F32")
        if name in result or len(matches)!=1:
            raise ValueError(f"invalid rule assignment for {name}")
        target=matches[0]
        if dtype != ("Q4_0" if target=="IQ4_NL" else target):
            raise ValueError(f"unexpected V1 encoding for {name}")
        result[name]=dict(shape=list(map(int,t.shape)),control=dtype,target=target)
    if Counter(row['target'] for row in result.values())!={"F32":237,"Q8_0":118,"IQ4_NL":46}:
        raise ValueError("unexpected layout")
    return result


def verify(reader,control,layout):
    tensors = {t.name:t for t in reader.tensors}
    if len(tensors)!=len(reader.tensors) or tensors.keys()!=layout.keys():
        raise ValueError("tensor set changed")
    for t in control.tensors:
        dest=tensors[t.name]
        row=layout[t.name]
        if dest.tensor_type.name!=row['target'] or tuple(dest.shape)!=tuple(t.shape):
            raise ValueError(t.name)
        if row['control']==row['target']:
            def digest(tensor):
                return hashlib.sha256(memoryview(tensor.data).cast('B')).hexdigest()
            value = digest(dest)
            if digest(t)!=value:
                raise ValueError(f"changed payload {t.name}")
            row["shared_sha256"]=value


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control",type=Path)
    parser.add_argument("--candidate",type=Path)
    args=parser.parse_args()
    control=GGUFReader(str(args.control))
    layout=inventory(control)
    if args.candidate:
        verify(GGUFReader(str(args.candidate)),control,layout)
    print(json.dumps(dict(control_is_quantization_source=False, tensors=layout),sort_keys=True,indent=2))
