from pathlib import Path
import json
import math
import re
root=Path('results/v3')

def evaluate(base):
    assert (root/(base+'.ok')).exists()
    log=(root/(base+'.log')).read_text().splitlines()
    err=(root/(base+'.err')).read_text(errors='replace')
    rows=[r.split() for r in log if r.startswith('nll ')]
    replies=[r.split(maxsplit=4) for r in log if r.startswith('answer ')]
    assert len(rows)==len(replies)==4
    count=sum(int(r[2]) for r in rows)
    nll=sum(float(r[3]) for r in rows)
    answers=[r[4].strip() if len(r)>4 else '' for r in replies]
    gold=['180','45','6','84']
    tok=sum(int(r[2]) for r in replies)
    wall=sum(float(r[3]) for r in replies)
    info=next(r.split() for r in log if r.startswith('rss '))
    return dict(predictions=count,nll=nll,ppl=math.exp(nll/count),
                correct=sum(x==y for x,y in zip(answers,gold)),answers=answers,decode_tokens=tok,
                seconds=wall,tok_s=tok/wall,rss_kib=int(info[1]),major_faults=int(info[3]),
                peak=float(re.search(r'Sampled peak ([\d.]+)',err)[1]),
                loss_by_case=[float(r[3])/int(r[2]) for r in rows])
if __name__=='__main__':
    out={name:evaluate(name) for name in ['v1','v2a','v2b','v3','bank']}
    assert len({r['predictions'] for r in out.values()})==1
    print(json.dumps(out,indent=2,allow_nan=False))
