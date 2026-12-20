"""Exercise download recovery with a fake 13-shard endpoint. No network access."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest
from unittest.mock import patch

script=Path(__file__).resolve().parents[1]/'scripts/download.py'
data=b'abcdefghijk'
files=[dict(rfilename=f'{i}.safetensors',size=len(data),lfs={'sha256':hashlib.sha256(data).hexdigest()})
       for i in range(13)]

class Resume(unittest.TestCase):
    def exercise(self,code):
        calls=[]
        def transfer(args):
            self.assertIn('--http1.1',args)
            self.assertEqual(args[args.index('-C')+1],'-')
            dest=Path(args[args.index('-o')+1])
            if dest.name=='0.safetensors.part':
                calls.append(dest.stat().st_size if dest.exists() else 0)
                if len(calls)==1:
                    dest.write_bytes(data[:3])
                    return subprocess.CompletedProcess(args,code)
                with dest.open('ab') as f:
                    f.write(data[3:])
            else:
                dest.write_bytes(data)
            return subprocess.CompletedProcess(args,0)
        def manifest(args):
            return json.dumps(dict(sha=args[-1].split('/')[-1].split('?')[0],siblings=files))
        cwd=Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            try:
                with patch('subprocess.run',transfer),patch('subprocess.check_output',manifest),patch('time.sleep'),patch('builtins.print'):
                    if code==23:
                        with self.assertRaises(subprocess.CalledProcessError):
                            runpy.run_path(str(script))
                        self.assertEqual(calls,[0])
                        self.assertFalse(Path('models/source/0.safetensors').exists())
                    else:
                        runpy.run_path(str(script))
                        self.assertEqual(calls,[0,3])
                        self.assertEqual(Path('models/source/0.safetensors').read_bytes(),data)
            finally:
                os.chdir(cwd)

    def test_truncated(self):
        for code in (18,35,56,92):
            with self.subTest(code=code):
                self.exercise(code)

    def test_local_write_error(self):
        self.exercise(23)

if __name__=='__main__':
    unittest.main()
