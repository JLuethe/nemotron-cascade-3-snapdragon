"""Check structural parity against the local BF16 GGUF before cleanup."""

import hashlib
from pathlib import Path
from gguf import GGUFReader


def signature(path):
    r = GGUFReader(str(path))
    shapes = {t.name: tuple(map(int, t.shape)) for t in r.tensors}
    assert len(shapes) == len(r.tensors) == 401
    end = 0
    for t in sorted(r.tensors, key=lambda t: t.data_offset):
        assert t.data_offset % r.alignment == 0 and t.data_offset >= end
        end = t.data_offset + t.n_bytes
    assert 0 <= path.stat().st_size - end < r.alignment
    fields = {}
    for k, v in r.fields.items():
        if k.startswith(("tokenizer.", "nemotron_h_moe.", "general.architecture")):
            h = hashlib.sha256()
            for part in v.parts:
                h.update(part.tobytes())
            fields[k] = h.hexdigest()
    assert "tokenizer.chat_template" in fields and "tokenizer.ggml.tokens" in fields
    print(path.name, len(shapes), len(fields), end, flush=True)
    return shapes, fields


if __name__ == "__main__":
    ref = signature(Path("models/speed-bf16.gguf"))
    for name in ("cascade-3-Q4_K_M", "speed-q40", "speed-mixed"):
        shapes, fields = signature(Path("models/" + name + ".gguf"))
        assert shapes == ref[0]
        assert fields == ref[1], [
            k for k in set(fields) | set(ref[1]) if fields.get(k) != ref[1].get(k)
        ]
    print("All structural checks passed")
