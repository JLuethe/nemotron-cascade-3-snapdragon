"""Translate the expert scorecard into a stock ggml whole-tensor recipe."""
import json
from pathlib import Path
import re
import sys
from lab import quant_command

def plan(record,capacity):
    units=record['unit_extra_bytes']*128
    choices=record['tensor_gains']
    if capacity<0 or len(choices)!=46:
        raise ValueError('unexpected budget or tensor count')
    order=sorted(choices,key=choices.get,reverse=True)
    selected=[k for k in order[:capacity//units] if choices[k]>0]
    if not all(re.fullmatch(r'blk\.\d+\.ffn_(up|down)_exps\.weight',k) for k in choices):
        raise ValueError('invalid tensor name')
    target=Path('models/v2-adaptive.gguf')
    args=quant_command('v2b',target,threads=4)
    # Emit exact patterns for every expert tensor, avoiding overlapping overrides.
    del args[1:5]
    rules=[]
    for k in sorted(choices):
        rules.extend(['--tensor-type','^'+re.escape(k)+'$='+('q5_0' if k in selected else 'iq4_nl')])
    return dict(extra_bytes=len(selected)*units,selected=selected,argv=args[:1]+rules+args[1:])

if __name__=='__main__':
    print(json.dumps(plan(json.loads(Path(sys.argv[1]).read_text()),int(sys.argv[2])*2**20),indent=2))
