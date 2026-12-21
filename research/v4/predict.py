"""One-ahead predictions on V3 text histories. No weights or activation values exported."""
import json,sys
from collections import Counter
sys.path.insert(0,'research/v3')
from traces import read

def train(pairs):
    freq=Counter()
    counts=[Counter() for _ in range(128)]
    for source,target in pairs:
        freq.update(target)
        for expert in source:
            counts[expert].update(target)
    # Shrink conditional counts towards each destination layer's marginal.
    prior=[freq[e]*6/sum(freq.values()) for e in range(128)]
    table=[]
    for counter in counts:
        total=sum(counter.values())/6
        table.append([(counter[e]+8*prior[e])/(total+8) for e in range(128)])
    return max(range(128),key=prior.__getitem__),table

def predict(source,table):
    values=[sum(v)/6 for v in zip(*(table[i] for i in source))]
    best=max(range(128),key=values.__getitem__)
    return best,values[best]

def layout(rows):
    # Pair frequently co-selected experts inside this layer only.
    pairs=Counter()
    for row in rows:
        ordered=sorted(row)
        for i,x in enumerate(ordered):
            for y in ordered[:i]:
                pairs[x,y]+=1
    order=[]
    for pair,_ in pairs.most_common():
        if all(x not in order for x in pair):order.extend(pair)
    order.extend(x for x in range(128) if x not in order)
    return {x:i for i,x in enumerate(order)}

def main():
    histories=[]
    for i in range(8):
        layers,_=read(i)
        histories.append({k:v['ids'].tolist() for k,v in layers.items()})
        del layers
    summary={}
    keys=sorted(histories[0])
    for kind in ['same_layer_next_token','next_routed_layer_same_token']:
        counts=Counter()
        for j,k in enumerate(keys):
            if j==0 and kind.startswith('next'):continue
            def pairs(group):
                for h in group:
                    if kind.startswith('same'):yield from zip(h[k],h[k][1:])
                    else:yield from zip(h[keys[j-1]],h[k])
            prior,table=train(pairs(histories[:4]))
            placement=layout([row for h in histories[:4] for row in h[k]])
            for src,dst in pairs(histories[4:]):
                best,score=predict(src,table)
                counts.update(observations=1,common_ids=len(set(src)&set(dst)),prior_hits=int(prior in dst),
                              hits=int(best in dst),issued=int(score>=.2),confident_hits=int(score>=.2 and best in dst))
                if kind.startswith('same'):
                    for label,order in [('native',range(128)),('paired',placement)]:
                        counts[label+'_pairs']+=6-len({order[x]//2 for x in dst})
        summary[kind]=dict(counts)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
