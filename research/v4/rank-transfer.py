"""Choose slots on histories 0-3, score selected output-error reductions on 4-7."""
import csv
from pathlib import Path
import math
from statistics import median
import sys


def read():
    table = {}
    with Path(__file__).with_name('domain.csv').open() as f:
        for r in csv.DictReader(f):
            slot, d = int(r['slot']), int(r['domain'])
            side = r['name'].split('.')[2]
            if side not in ('ffn_up_exps', 'ffn_down_exps'):
                raise ValueError(side)
            key = (side.split('_')[1], slot)
            gains = tuple(float(r[t+'_gain']) for t in ('diagonal', 'full'))
            if d in table.setdefault(key, {}) or not all(map(math.isfinite, gains)):
                raise ValueError('duplicate or invalid gain')
            table[key][d] = gains
    if len({k[1] for k in table}) != 134 or any(set(v) != set(range(8)) for v in table.values()):
        raise ValueError('incomplete panel')
    return table


def sweep(table):
    for side in ('up', 'down'):
        slots = {i: values for (s,i),values in table.items() if s == side}
        sizes = [sum(abs(v[d][1]) for v in slots.values()) for d in range(4)]
        scores = {}
        for i,v in slots.items():
            scores[i] = (sum(v[d][0] for d in range(4)), sum(v[d][1] for d in range(4)),
                         median(v[d][1]/sizes[d] for d in range(4)))
        for count in (1, 2, 4, 8):
            for j,policy in enumerate(('diagonal', 'full', 'median_share')):
                chosen = sorted(slots, key=lambda i: (-scores[i][j], i))[:count]
                gains = [sum(slots[i][d][1] for i in chosen) for d in range(4,8)]
                yield [side,count,policy,' '.join(map(str,chosen)),*(round(x,6) for x in gains+[sum(gains)])]


if __name__ == '__main__':
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('side count policy slots h4 h5 h6 h7 total'.split())
    writer.writerows(sweep(read()))
