"""Offline fixtures only. No weight files, network, compiler or inference required."""
from pathlib import Path
import subprocess
import os
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "research/v2"), str(root / "benchmarks")]
import lab
import kld


class V2Tests(unittest.TestCase):
    def test_plan_and_execution_guard(self):
        for action in ("plan", "prepare", "build", "quality", "cpu"):
            result = subprocess.run([sys.executable, "research/v2/lab.py", action],
                                    cwd=root, capture_output=True, text=True)
            if action == "plan":
                self.assertEqual(result.returncode, 0)
                self.assertIn("No jobs started", result.stdout)
            else:
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("--execute", result.stderr)

    def test_interrupted_candidate(self):
        with tempfile.TemporaryDirectory() as folder:
            old = Path.cwd()
            try:
                os.chdir(folder)
                Path("models").mkdir()
                lab.OUT.mkdir(parents=True)
                lab.BF.write_bytes(b"reference")
                lab.save(lab.OUT/"reference.json", {"sha256":lab.sha(lab.BF)})
                v1=Path("models/speed-mixed.gguf")
                v1.write_bytes(b"control")
                partial=Path("models/v2b.partial.gguf")
                def interrupt(cmd,check):
                    self.assertEqual(cmd[-1],"2")
                    partial.write_bytes(b"partial")
                    raise InterruptedError
                with patch.object(lab,"space"), patch.object(subprocess,"run",side_effect=interrupt):
                    with self.assertRaises(InterruptedError):
                        lab.build("v2b",None,2)
                    with self.assertRaisesRegex(SystemExit,"incomplete"):
                        lab.build("v2b",None,2)
                self.assertEqual(v1.read_bytes(),b"control")
                self.assertEqual(partial.read_bytes(),b"partial")
                self.assertFalse(Path("models/v2b.gguf").exists())
                self.assertFalse((lab.OUT/"v2b.json").exists())
            finally:
                os.chdir(old)

    def test_recipes(self):
        for name, (up, down, calibrated, _) in lab.RECIPES.items():
            matrix = Path("calibration.gguf") if calibrated else None
            command = lab.quant_command(name, Path("output"), matrix)
            self.assertEqual("--imatrix" in command, calibrated)
            self.assertIn("ffn_up_exps=" + up.lower(), command)
            self.assertIn("ffn_down_exps=" + down.lower(), command)
            self.assertEqual(command[-4:], [str(lab.BF), "output", up, "12"])
            tensors = {f"norm{i}": "F32" for i in range(237)}
            tensors.update({f"shared{i}": "Q8_0" for i in range(118)})
            for i in range(23):
                tensors[f"blk.{i}.ffn_up_exps.weight"] = up
                tensors[f"blk.{i}.ffn_down_exps.weight"] = down
            lab.check_map(tensors, name)
            tensors["blk.1.ffn_down_exps.weight"] = "Q4_0"
            with self.assertRaises(SystemExit):
                lab.check_map(tensors, name)
        for name, matrix in [("v2a", None), ("v2b", Path("imatrix"))]:
            with self.assertRaises(SystemExit):
                lab.quant_command(name, Path("out"), matrix)

    def test_partial_and_receipt(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(lab, "space"):
            previous = Path.cwd()
            self.addCleanup(os.chdir, previous)
            os.chdir(folder)
            lab.OUT.mkdir(parents=True)
            lab.BF.parent.mkdir()
            lab.BF.write_bytes(b"fixture")
            lab.save(lab.OUT / "reference.json", {"sha256": lab.sha(lab.BF)})

            def fake_quantize(cmd, check):
                Path(cmd[-3]).write_bytes(b"candidate")

            with patch.object(lab.subprocess, "run", fake_quantize):
                with patch.object(lab, "validate", side_effect=ValueError):
                    with self.assertRaises(ValueError):
                        lab.build("v2b", None)
                self.assertFalse(Path("models/v2b.gguf").exists())
                Path("models/v2b.partial.gguf").rename("models/rejected.gguf")
                with patch.object(lab, "validate", return_value={}):
                    lab.build("v2b", None)
                receipt = json.loads((lab.OUT / "v2b.json").read_text())
                self.assertEqual(lab.sha(Path("models/v2b.gguf")), receipt["sha256"])
                with self.assertRaises(SystemExit):
                    lab.build("v2b", None)
            os.chdir(previous)

    def test_cpu_pair(self):
        rows = lab.configs(Path("control"), Path("models/v2b.gguf"))
        self.assertEqual(rows[1]["control"], rows[0]["name"])
        self.assertEqual([r["model"] for r in rows], ["control", "models/v2b.gguf"])

    def test_read_only(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(kld, "chunks", 1):
            base = Path(folder)
            texts = {}
            stamps = {}
            meta = {"chunks": 1, "binary": "pinned"}
            for name in ("code", "wiki"):
                txt = base / (name + ".txt")
                txt.write_text(name)
                texts[name] = txt
                logits = base / f"base-{name}.kld"
                logits.write_bytes(name.encode())
                stamps[name] = dict(meta=dict(meta, corpus_sha=kld.sha(txt)), sha256=kld.sha(logits))
                kld.save(base / f"base-{name}.json", stamps[name])
            kld.save(base / "base-complete.json", stamps)
            with patch.object(kld, "valid", return_value=True):
                self.assertEqual(kld.saved_references(base, meta, texts), stamps)
                with self.assertRaises(ValueError):
                    kld.saved_references(base, dict(meta, binary="other"), texts)
                (base / "base-code.kld").write_bytes(b"xxxx")
                before = {p: p.read_bytes() for p in base.iterdir()}
                with self.assertRaises(ValueError):
                    kld.saved_references(base, meta, texts)
                self.assertEqual(before, {p: p.read_bytes() for p in base.iterdir()})
            self.assertFalse(kld.valid(base / "base-code.kld"))


if __name__ == "__main__":
    unittest.main()
