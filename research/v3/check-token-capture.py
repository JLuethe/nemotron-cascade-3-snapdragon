"""Run after token-check.sh, passing its private workspace."""
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import sys

compare=run_path(str(Path(__file__).with_name('token-check.py')))['compare']
case=Path(sys.argv[1])/'first'
with TemporaryDirectory() as temp:
    other=Path(temp)
    def restore():
        for name in ('out','exit','identity','tokens'):
            (other/name).write_bytes((case/name).read_bytes())
    def reject(name,data,expected):
        restore()
        (other/name).write_text(data)
        try:
            compare(case,other)
        except ValueError as e:
            assert expected in str(e),str(e)
        else:
            raise AssertionError('bad capture accepted')
    restore()
    assert compare(case,other)>0
    rows=(case/'tokens').read_text().splitlines()
    reject('tokens','\n'.join(rows[:-1]),'expected eight')
    reject('exit','1','unsuccessful')
    reject('identity','0'*64+'\n'+'1'*64,'different binary')
    for i,expected in [(0,'prompt IDs'),(-1,'answer 3 first divergence')]:
        parts=rows[i].split()
        parts[-1]=str(int(parts[-1])+1)
        changed=rows.copy()
        changed[i]=' '.join(parts)
        reject('tokens','\n'.join(changed),expected)
    print('reference and five rejection checks passed')
