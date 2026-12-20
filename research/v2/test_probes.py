"""Synthetic validation of route decoding, sizes, token pairing and truncated logs."""
from pathlib import Path
import unittest
import tempfile
import numpy as np
from routing import load
from windows import parse
from paired_loss import estimate

class ProbeTests(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.log=Path(td.name)/'log'
        self.raw=Path(td.name)/'raw'
        self.log.write_text('ids 1 2 0\nact 1 2 48\n')
        with self.raw.open('wb') as f:
            np.arange(12,dtype='<i4').tofile(f)
            np.ones((2,6,1856),dtype='<f4').tofile(f)

    def test_ids(self):
        tr=load(self.log,self.raw,[1])
        self.assertEqual(int(tr[1,'ids'][1,5]),11)
        self.assertEqual(tr[1,'act'].shape,(2,6,1856))
        with self.raw.open('r+b') as f:
            f.write((1).to_bytes(4,'little'))
        with self.assertRaises(ValueError):
            load(self.log,self.raw,[1])

    def test_partial(self):
        with self.raw.open('r+b') as f:
            f.truncate(128)
        with self.assertRaises(ValueError):
            load(self.log,self.raw,[1])

    def test_loss(self):
        self.log.write_text('pair 1 2 3\nloss 1 1.2\n')
        self.assertEqual(parse(self.log),([[1,2]],[3],1.2))
        self.log.write_text('pair 1 2 3\nloss 2 1.2\n')
        with self.assertRaises(ValueError):
            parse(self.log)

    def test_unpaired(self):
        rows=[dict(model=model,document=doc,tokens=10,mean_nll=1.0)
              for model in ['v1','v2b'] for doc in ['a','b']]
        self.assertEqual(estimate(rows,100)['v2b']['percentile_95'],[0,0])
        with self.assertRaises(ValueError):
            estimate(rows[:-1])

if __name__=='__main__':
    unittest.main()
