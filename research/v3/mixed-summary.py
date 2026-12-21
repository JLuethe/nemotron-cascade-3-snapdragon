"""Sanitize the runtime records and verify that all expected routing calls were counted."""
from summary import evaluate,json,re,root
m=evaluate('mixed')
hit,other=map(int,re.search(r'mixed routed (\d+) native (\d+)',(root/'mixed.err').read_text(errors='replace')).groups())
assert hit and other and hit+other==156492
meta=json.loads((root/'mixed/index.json').read_text())
assert len(meta['records'])==134
print(json.dumps(dict(metrics=m,q5_routes=hit,unmodified_routes=other,sha256=meta['sha256'],
                      overlay_bytes=(root/'mixed/weights.bin').stat().st_size,
                      extra_active_bytes=meta['extra']),indent=2))
