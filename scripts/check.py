"""Validate the GGUF metadata and tensor boundaries without loading weights."""
import sys
from pathlib import Path
from gguf import GGUFReader

path = Path(sys.argv[1])
reader = GGUFReader(str(path))
for field, expected in {
    "general.architecture": "nemotron_h_moe",
    "nemotron_h_moe.block_count": 52,
    "nemotron_h_moe.expert_count": 128,
    "nemotron_h_moe.expert_used_count": 6,
}.items():
    if reader.fields[field].contents() != expected:
        raise ValueError(field)
if not reader.fields["tokenizer.chat_template"].contents():
    raise ValueError("Missing chat template")
if len(reader.fields["tokenizer.ggml.tokens"].data) != 131072:
    raise ValueError("Unexpected vocabulary")
if "--vocab-only" not in sys.argv:
    if len(reader.tensors) < 52 or max(t.data_offset + t.n_bytes for t in reader.tensors) > path.stat().st_size:
        raise ValueError("Incomplete weights")
    if "Q4_K_M" in path.name and not any(t.tensor_type.name == "Q4_K" for t in reader.tensors):
        raise ValueError("Missing Q4_K weights")
print(path, len(reader.tensors), "tensors, metadata OK")
