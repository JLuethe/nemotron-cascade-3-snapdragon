"""Build a small synthetic routing diagnostic independent of the V1 test corpora."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import re


def generate(seed=42):
    rng=random.Random(seed)
    for i in range(128):
        a,b,c=rng.sample(range(10,900),3)
        yield [
            f"A shipment of {a} red and {b} blue badges arrives at station {c}. "
            f"The register now lists {a+b} badges. How many badges are red? {a}.",
            f"def batch_{a}(values):\n    return [v * {b} + {c} for v in values if v < {a}]",
            json.dumps(dict(site=i,observed=[a,b,c],peak=max(a,b,c),unit="rpm")),
            f"De Seattle à Portland, le train {a} transporte {b} personnes. "
            f"Il reste {c} places disponibles dans les voitures de tête.",
        ][i%4]


def passages(text):
    words=re.findall(r'\w+',text.casefold())
    return {' '.join(words[i:i+12]) for i in range(len(words)-11)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('evaluation',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    lines=list(generate())
    assert len(lines)==len(set(lines))
    raw=('\n\n'.join(lines)+'\n').encode()
    train=passages(raw.decode())
    report=dict(records=len(lines),sha256=sha256(raw).hexdigest(),passages=len(train),evaluation={})
    for kind in ('code','wiki'):
        source=(args.evaluation/(kind+'.txt')).read_bytes()
        overlap=train & passages(source.decode())
        report['evaluation'][kind]=dict(sha256=sha256(source).hexdigest(),overlap=len(overlap))
        if overlap:
            raise ValueError(f"shared passage in {kind}")
    args.output.write_bytes(raw)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
