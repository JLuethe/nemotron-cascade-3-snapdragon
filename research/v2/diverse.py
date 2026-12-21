"""Prepare independent four-document routing windows and verify holdout separation."""
import sys
from pathlib import Path
from hashlib import sha256
import json
from splits import passages, generate

source = Path(__file__).with_suffix('.txt')
docs = [s.replace(r'\n', '\n') for s in source.read_text().splitlines()]
assert len(docs) == len(set(docs)) == 32
folder = Path(sys.argv[2])
folder.mkdir(exist_ok=True, parents=True)
report = {'records': len(docs), 'sha256': sha256(source.read_bytes()).hexdigest()}
train = passages('\n\n'.join(docs))
for kind in ('wiki', 'code'):
    data = (Path(sys.argv[1]) / (kind+'.txt')).read_bytes()
    overlap = train & passages(data.decode())
    if overlap:
        raise ValueError(kind)
    report[kind] = dict(sha256=sha256(data).hexdigest(), overlap=len(overlap))
assert not train & passages('\n\n'.join(generate()))
for i in range(8):
    path = folder / f'{i:02}.txt'
    content = '\n\n'.join(docs[i*4:i*4+4])
    if path.exists() and path.read_text() != content:
        raise ValueError(path)
    path.write_text(content)
print(json.dumps(report, indent=2))
