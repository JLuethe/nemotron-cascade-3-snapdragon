"""Build a volatile V2a candidate when disk space is limited. Run under guard.py."""
from pathlib import Path
import json
import shutil
import subprocess
import tempfile
from lab import OUT, BF, PIN, GIB, require, save, sha, quant_command, validate

receipt=OUT/'v2a.json'
data=OUT/'calibrated'
matrix=data/'importance.gguf'
require(not receipt.exists() and not (data/'location').exists(),'inspect previous candidate first')
require('Sampled peak' in (data/'train.log').read_text(),'missing guard marker')
require(subprocess.check_output(['git','-C','llama.cpp','rev-parse','HEAD'],text=True).strip()==PIN,'source mismatch')
require(shutil.disk_usage('/dev/shm').free>20*GIB,'insufficient shared memory')
require(int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])>34*1024**2,'low memory')
ref=json.loads((OUT/'reference.json').read_text())['sha256']
require(sha(BF)==ref,'BF16 mismatch')
require(sha(Path('models/v2b.gguf'))==json.loads((OUT/'v2b.json').read_text())['sha256'],'source mismatch')
folder=Path(tempfile.mkdtemp(prefix='cascade-',dir='/dev/shm'))
model=folder/'v2a.gguf'
(data/'location').write_text(str(model))
cmd=quant_command('v2a',model,matrix,4)
subprocess.run(cmd,check=True)
types=validate(model,'v2a')
save(receipt,dict(pin=PIN,reference=ref,sha256=sha(model),bytes=model.stat().st_size,
                  matrix=sha(matrix),training=sha(data/'train.txt'),types=types,
                  command=[arg if arg!=str(model) else 'v2a.gguf' for arg in cmd]))
