"""Check complete token histories, including early EOG decisions."""
from pathlib import Path
import re
import sys
import shlex


def read_case(folder):
    if (folder/'exit').read_text().strip() != '0':
        raise ValueError('unsuccessful case')
    command = shlex.split((folder/'command').read_text())
    markers = [i for i, arg in enumerate(command) if arg.startswith('CASCADE_TOKEN_FILE=')]
    if len(markers)!=1 or markers[0]<1 or len(command)!=markers[0]+8:
        raise ValueError('missing capture settings')
    marker = markers[0]
    if command[marker+1:marker+3]!=['bash','-ec'] or command[marker+4]!='_':
        raise ValueError('unexpected capture wrapper')
    settings = command[:marker]+command[marker+1:marker+5]
    hashes = [s.partition(' ')[0] for s in (folder/'identity').read_text().splitlines()]
    legacy = 'sha256sum "$1" "$2" > "$3/identity"; exec "$1" "$2"'
    current = legacy.replace(' >', ' "$LD_LIBRARY_PATH"/lib{llama,ggml,ggml-base,ggml-cpu}.so >')
    expected = {legacy:2,current:6}.get(command[marker+3])
    if len(hashes)!=expected or not all(re.fullmatch('[0-9a-f]{64}',x) for x in hashes):
        raise ValueError('missing executable or model identity')
    rows = (folder/'tokens').read_text().splitlines()
    if len(rows)!=12:
        raise ValueError('expected eight inputs and four responses')
    answers = [s.split()[:3] for s in (folder/'out').read_text().splitlines() if s.startswith('answer ')]
    prompts, outputs = [], []
    for i in range(8):
        kind, case, length, *ids = rows.pop(0).split()
        if kind!='input' or int(case)!=i or not 2<=len(ids)==int(length)<=256:
            raise ValueError('malformed input')
        prompts.append(tuple(map(int,ids)))
        if i>=4:
            kind, case, length, stop, *ids = rows.pop(0).split()
            stop = int(stop)
            if (kind!='generated' or int(case)!=i-4 or not 1<=len(ids)==int(length)<=16
                    or stop < -1 or (stop==-1)!=(len(ids)==16)):
                raise ValueError('invalid answer or termination')
            if not answers or answers.pop(0)!=['answer',case,length]:
                raise ValueError('inconsistent answer count')
            outputs.append((tuple(map(int,ids)),stop))
    if answers or any(min(seq)<0 for seq in prompts+[ids for ids,_ in outputs]):
        raise ValueError('extra answers or invalid IDs')
    return hashes,prompts,outputs,settings


def compare(a,b):
    ha,pa,oa,sa=read_case(a)
    hb,pb,ob,sb=read_case(b)
    if sa!=sb:
        raise ValueError('different launch settings')
    if ha!=hb or pa!=pb:
        raise ValueError('different binary, model or prompt IDs')
    for i,((x,sx),(y,sy)) in enumerate(zip(oa,ob)):
        if x!=y:
            first=next((j for j,(u,v) in enumerate(zip(x,y)) if u!=v),min(len(x),len(y)))
            raise ValueError(f'answer {i} first divergence at {first}')
        if sx!=sy:
            raise ValueError(f'answer {i} different termination at {len(x)}')
    return sum(len(ids)+(stop!=-1) for ids,stop in oa)


if __name__=='__main__':
    print(compare(*map(Path,sys.argv[1:])), 'greedy decisions matched across four answers')
