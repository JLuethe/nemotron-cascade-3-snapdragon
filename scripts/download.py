"""Fetch the pinned checkpoint with resumable downloads and digest checks."""

import hashlib
import json
from pathlib import Path
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

repo = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
revision = "69f8b672dd1512d2c3025183798d2276ef400c52"
root = Path("models/source")
root.mkdir(parents=True, exist_ok=True)
manifest = json.loads(
    subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--retry",
            "4",
            f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true",
        ]
    )
)
assert manifest["sha"] == revision
files = [
    x
    for x in manifest["siblings"]
    if x["rfilename"].endswith((".json", ".jinja", ".safetensors"))
]
assert sum(x["rfilename"].endswith(".safetensors") for x in files) == 13
Path("models/manifest.json").write_text(json.dumps(files, indent=2))


def fetch(item):
    name = item["rfilename"]
    assert Path(name).name == name
    dest = root / name
    part = dest.with_suffix(dest.suffix + ".part")
    if not dest.exists():
        if part.exists() and part.stat().st_size > item["size"]:
            part.unlink()
        print("Downloading", name, flush=True)
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        for attempt in range(7):
            if part.exists() and part.stat().st_size == item["size"]:
                break
            # A fresh curl process discovers the current offset after a truncated stream.
            transfer = subprocess.run(
                ["curl", "--http1.1", "-fsSL", "--connect-timeout", "30",
                 "--speed-limit", "1024", "--speed-time", "90",
                 "-C", "-", "-o", str(part), url])
            if transfer.returncode == 0:
                break
            if transfer.returncode not in (6, 7, 18, 28, 35, 52, 55, 56, 92) or attempt == 6:
                transfer.check_returncode()
            print("Resuming", name, "after curl exit", transfer.returncode, flush=True)
            time.sleep(min(2 ** attempt, 30))
    path = dest if dest.exists() else part
    if path.stat().st_size != item["size"]:
        if path == part:
            part.unlink()
        raise ValueError(f"Wrong size for {path}")
    with path.open("rb") as f:
        if "lfs" in item:
            valid = (
                hashlib.file_digest(f, "sha256").hexdigest() == item["lfs"]["sha256"]
            )
        else:
            valid = (
                hashlib.sha1(f"blob {item['size']}\0".encode() + f.read()).hexdigest()
                == item["blobId"]
            )
    if not valid:
        if path == part:
            part.unlink()
        raise ValueError(f"Digest mismatch for {path}")
    if path == part:
        part.rename(dest)
    print("Verified", name, flush=True)


with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(fetch, sorted(files, key=lambda x: x["size"])))
