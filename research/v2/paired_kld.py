"""Guard externally. Use immutable V1 BF16 logits and one candidate per command."""
import argparse
import json
import os
from pathlib import Path
import sys
from lab import sha, V1_SHA, OUT, require

sys.path.insert(0,'benchmarks')
import kld

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path,help='V1 results/kld')
    p.add_argument('v1',type=Path)
    p.add_argument('model',choices=['v1','v2b','v2a'])
    p.add_argument('corpus',choices=['code','wiki'])
    p.add_argument('--chunks',type=int,choices=[1,2,4,40],default=1)
    a=p.parse_args()
    require(set(os.sched_getaffinity(0))=={0,1,2,3},'pin the entire process to cores 0-3')
    os.environ.update(CPUS='0-3',THREADS='4')
    stamp=json.loads((OUT/'v2b.json').read_text())
    model=a.v1 if a.model=='v1' else Path('models/v2b.gguf')
    if a.model=='v2a':
        stamp=json.loads((OUT/'v2a.json').read_text())
        model=Path((OUT/'calibrated/location').read_text().strip())
    expected=V1_SHA if a.model=='v1' else stamp['sha256']
    key=f'{a.model}-{a.corpus}-{a.chunks}'
    log=OUT/(key+'.log')
    dest=OUT/(key+'.json')
    require(not log.exists() and not dest.exists(),'inspect existing run before proceeding')
    require(sha(model)==expected,'model checksum mismatch')
    require(stamp['reference']==json.loads((OUT/'reference.json').read_text())['sha256'],
            'reference receipt mismatch')
    kld.chunks=40
    kld.exe=Path('build/bin/llama-perplexity')
    meta=dict(ref_sha=stamp['reference'],ctx=512,chunks=40,batch=2048,binary=sha(kld.exe),threads='12')
    corpus=a.base/'corpus'/(a.corpus+'.txt')
    stamps=kld.saved_references(a.base,meta,{a.corpus:corpus})
    # The pinned reader loads all 40 input sequences before applying --chunks.
    kld.chunks=a.chunks
    kld.batch=512
    text=kld.run(model,log,'--kl-divergence-base',a.base/f'base-{a.corpus}.kld','--kl-divergence')
    require(f'computing over {a.chunks} chunks, n_ctx=512, batch_size=512, n_seq=1' in text,
            'unexpected execution dimensions')
    result=dict(model=a.model,sha256=expected,reference=stamps[a.corpus],corpus=a.corpus,
                chunks=a.chunks,scored=255*a.chunks,threads=4,batch=512,stats=kld.stats(text))
    kld.save(dest,result)
    print(json.dumps(result['stats']))

if __name__=='__main__':
    main()
