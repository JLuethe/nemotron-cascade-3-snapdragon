"""Compare coverage on paired histories, including equal token prefixes per window."""
from pathlib import Path
import json
from routes import LAYERS, counts, load
from route_report import stats


def sample(folder, index):
    models = {}
    for v in ('v1','v2b'):
        name = f'{v}-{index:02}'
        if not (folder / (name+'.ok')).exists():
            raise ValueError(name)
        ids, pairs, peak = load(folder, name)
        if models and pairs != reference:
            raise ValueError('mismatched token histories')
        reference = pairs
        models[v] = (ids, peak)
    return models


def coverage(history, variant, limits):
    freq = []
    for k in LAYERS:
        freq.extend(counts(row for window, limit in zip(history, limits, strict=True)
                           for row in window[variant][0][k][:limit]))
    assert len(freq) == len(LAYERS)*128
    return freq


if __name__ == '__main__':
    base = Path('results/v2')
    original = [sample(base/'routes', i) for i in range(32)]
    varied = [sample(base/'diverse', i) for i in range(8)]
    def lengths(windows):
        return [len(w['v1'][0][LAYERS[0]]) for w in windows]
    limits = list(map(min, lengths(original[:8]), lengths(varied)))
    result = dict(lengths=lengths(varied), matched=limits, layers=LAYERS,
                  peak=max(peak for window in varied for _,peak in window.values()))
    for v in ('v1','v2b'):
        old = coverage(original, v, lengths(original))
        new = coverage(varied, v, lengths(varied))
        result[v] = dict(original=stats(old), diverse=stats(new),
                         combined=stats([a+b for a,b in zip(old,new,strict=True)]),
                         matched_original=stats(coverage(original[:8],v,limits)),
                         matched_diverse=stats(coverage(varied,v,limits)))
    print(json.dumps(result,indent=2))
