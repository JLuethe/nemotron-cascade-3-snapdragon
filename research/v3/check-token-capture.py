"""Run after token-check.sh, passing its private workspace."""
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import sys
import shlex

compare=run_path(str(Path(__file__).with_name('token-check.py')))['compare']
case=Path(sys.argv[1])/'first'
with TemporaryDirectory() as temp:
    other=Path(temp)
    def restore():
        for name in ('out','exit','identity','tokens','command'):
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
    reject('identity','0'*64+(case/'identity').read_text()[64:],'different binary')
    for i,expected in [(0,'prompt IDs'),(-1,'answer 3 first divergence')]:
        parts=rows[i].split()
        parts[-1]=str(int(parts[-1])+1)
        changed=rows.copy()
        changed[i]=' '.join(parts)
        reject('tokens','\n'.join(changed),expected)
    reject('command',(case/'command').read_text().replace('-M 380','-M 390'),'different launch settings')
    restore()
    parts=rows[-1].split()
    assert parts[:4]==['generated','3','16','-1']
    # Identical ID stream, but the last ID is now a stop rather than emitted.
    parts[2:4]=['15',parts.pop()]
    (other/'tokens').write_text('\n'.join(rows[:-1]+[' '.join(parts)]))
    (other/'out').write_text((case/'out').read_text().replace('answer 3 16 ','answer 3 15 '))
    try:
        compare(case,other)
    except ValueError as e:
        assert 'answer 3 first divergence at 15' in str(e),str(e)
    else:
        raise AssertionError('stop counted as emitted')
    restore()
    with TemporaryDirectory() as temp2:
        second=Path(temp2)
        for folder in (other,second):
            command=(case/'command').read_text()
            identity=(case/'identity').read_text()
            if len(identity.splitlines())==2:
                args=shlex.split(command)
                args[-5]=args[-5].replace(' >', ' "$LD_LIBRARY_PATH"/lib{llama,ggml,ggml-base,ggml-cpu}.so >')
                command=shlex.join(args)
                identity+=''.join(c*64+'\n' for c in 'abcd')
            (folder/'command').write_text(command)
            (folder/'identity').write_text(identity)
            for name in ('out','exit','tokens'):
                (folder/name).write_bytes((case/name).read_bytes())
        assert compare(other,second)>0
        for bad in (identity.splitlines()[:2],identity.splitlines()[:-1]+['e'*64]):
            (second/'identity').write_text('\n'.join(bad))
            try:
                compare(other,second)
            except ValueError:
                pass
            else:
                raise AssertionError('missing or differing library identity accepted')
    print('legacy-compatible and six-hash checks passed, nine invalid pairs rejected')
