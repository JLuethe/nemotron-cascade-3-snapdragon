"""Compare completed runs or explicitly requested thermally interrupted WikiText prefixes."""
import json
import argparse
import re
from lab import OUT, require
from pathlib import Path
from segments import chunks
from statistics import mean

def grouped(corpus):
    # Compare consecutive groups of five. Account for rounding of the running means.
    a,b=[chunks(OUT/f'v2{v}-{corpus}-40.log') for v in 'ab']
    groups=[]
    for start in range(0,40,5):
        end=start+5
        delta=mean(a[start:end])-mean(b[start:end])
        bound=(start+end)*1e-5/5
        groups.append(dict(end=end,delta=round(delta,7),rounding_bound=round(bound,7)))
    return groups


def get(path):
    return json.loads(path.read_text())

def peak(stage):
    log=(OUT/(stage+'.guard')).read_text(errors='replace')
    return float(re.search(r'Sampled peak ([\d.]+)',log)[1])

def running(corpus,variant):
    text=(OUT/f'v2{variant}-{corpus}-40.log').read_text()
    require('computing over 40 chunks, n_ctx=512, batch_size=512, n_seq=1' in text,'shape')
    rows=[]
    for line in text.splitlines():
        if not re.match(r'^ *\d+ +\d+\.\d+ ±',line):
            continue
        fields=line.split()
        require(int(fields[0])==len(rows)+1 and len(fields)==18,'incomplete row')
        rows.append(dict(ppl=float(fields[1]),mean=float(fields[7]),top=float(fields[14])))
    return rows

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--partial-wiki',action='store_true')
args=parser.parse_args()
receipt=get(OUT/'v2a.json')
matrix=get(Path('research/v2/evidence/v2a-matrix.json'))
require(receipt['matrix']==matrix['matrix'] and receipt['training']==matrix['train'],'calibration mismatch')
result={k:receipt[k] for k in ('matrix','command','pin','reference','bytes','sha256')}
result['build_peak']=peak('v2a-build')
build=(OUT/'v2a-build.guard').read_text(errors='replace')
missing=re.findall(r'did not find imatrix data for (\S+)',build)
experts=[k for k in receipt['types'] if '_exps.weight' in k]
require(len(experts)==46 and not set(experts).intersection(missing),'routed tensor matrix lookup failed')
require('loaded 185 importance matrix entries' in build,'matrix not loaded')
result['missing_entries']=missing
result['expert_tensors']=len(experts)
for corpus in ('wiki','code'):
    if corpus=='wiki' and args.partial_wiki:
        guard=(OUT/'v2a-wiki-40.guard').read_text(errors='replace')
        require('Stopped. thermal stop at' in guard,'expected thermal interruption')
        a,b=[running(corpus,v) for v in 'ab']
        n=len(a)
        require(0<n<40 and len(b)==40,'prefix mismatch')
        result[corpus]=dict(status='partial, thermal stop',completed_chunks=n,scored=255*n,
                            peak=peak('v2a-wiki-40'),v2a=a[-1],v2b=b[n-1],
                            cumulative_v2a=a,cumulative_v2b=b[:n])
        continue
    a,b=[get(OUT/f'v2{v}-{corpus}-40.json') for v in 'ab']
    for key in ['reference','corpus','chunks','scored','threads','batch']:
        require(a[key]==b[key],key)
    require(a['scored']==10200 and a['sha256']==receipt['sha256'],'candidate mismatch')
    require(b['sha256']==get(OUT/'v2b.json')['sha256'],'control mismatch')
    result[corpus]=dict(scored=a['scored'],peak=peak('v2a-'+corpus+'-40'),
                        v2a=a['stats'],v2b=b['stats'],kl_groups=grouped(corpus),
                        difference={k:a['stats'][k]-b['stats'][k] for k in ('mean','ppl','top','p99')})
print(json.dumps(result,indent=2,allow_nan=False))
