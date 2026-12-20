import struct
import tempfile
import unittest
from pathlib import Path
from routes import LAYERS, load
from route_report import compare

class RouteTests(unittest.TestCase):
    def setUp(self):
        directory=tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder=Path(directory.name)
        for model in ('v1','v2b'):
            base=self.folder/(model+'-00')
            rows=[]
            buf=bytearray()
            for layer in LAYERS:
                rows.append(f'ids {layer} 2 {len(buf)}')
                for i in range(2):
                    buf.extend(struct.pack('<6i',*range(6) if model=='v1' else range(1,7)))
            rows.extend(['pair 7 8 9','loss 1 0.5'])
            base.with_suffix('.bin').write_bytes(buf)
            base.with_suffix('.log').write_text('\n'.join(rows))
            base.with_suffix('.err').write_text('Preflight 102 sensors, 42.5 C\nSampled peak 55.0 C')
            base.with_suffix('.ok').touch()

    def test_shifted(self):
        d=compare(self.folder,1)
        self.assertEqual(d['both_unseen'],121*23)
        self.assertEqual(d['exact_sets'],0)
        self.assertEqual(d['shared_fraction'],5/6)
        self.assertEqual(d['checkpoints'][0]['coverage']['v1']['selections'],23*12)

    def test_invalid_tensor(self):
        p=self.folder/'v1-00.bin'
        raw=p.read_bytes()
        for bad in (raw[:-4],raw+bytes(4),bytes(8)+raw[8:],struct.pack('<i',128)+raw[4:]):
            p.write_bytes(bad)
            with self.assertRaises((AssertionError,ValueError)):
                load(self.folder,'v1-00')

    def test_mismatch(self):
        p=self.folder/'v2b-00.log'
        p.write_text(p.read_text().replace('pair 7','pair 6'))
        with self.assertRaises(ValueError):
            compare(self.folder,1)

    def test_missing_checkpoint(self):
        (self.folder/'v2b-00.ok').unlink()
        with self.assertRaises(ValueError):
            compare(self.folder,1)

if __name__=='__main__':
    unittest.main()
