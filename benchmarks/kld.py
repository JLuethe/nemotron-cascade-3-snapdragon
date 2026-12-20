"""Reference log probabilities and paired quantization quality. Never removes weights."""

import fcntl
import hashlib
import json
import os
import re
import struct
import subprocess as sp
import sys
import urllib.request
import zipfile
import io
import shutil
from pathlib import Path

out = Path("results/kld")
chunks = int(os.getenv("CHUNKS", 40))
batch = int(os.getenv("BATCH", 2048))
exe = Path(os.getenv("PERPLEXITY", "build/bin/llama-perplexity"))
wiki_sha = "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(p, obj):
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2))
    temp.replace(p)


def corpora():
    d = out / "corpus"
    d.mkdir(exist_ok=True)
    code, wiki = d / "code.txt", d / "wiki.txt"
    src = Path("llama.cpp")
    files = [
        src / "convert_hf_to_gguf.py",
        *sorted((src / "gguf-py/gguf").glob("*.py")),
    ]
    if files[0].exists():
        code.write_text(
            "".join(f"# file: {f.relative_to(src)}\n{f.read_text()}\n" for f in files)
        )
    if not wiki.exists() or sha(wiki) != wiki_sha:
        with urllib.request.urlopen(
            "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip",
            timeout=120,
        ) as r:
            with zipfile.ZipFile(io.BytesIO(r.read())) as z:
                wiki.write_bytes(z.read("wikitext-2-raw/wiki.test.raw"))
    if sha(wiki) != wiki_sha:
        raise ValueError("WikiText checksum mismatch")
    return {"code": code, "wiki": wiki}


def valid(p):
    if not p.exists():
        return False
    with p.open("rb") as f:
        h = f.read(20)
    return h == struct.pack(
        "<8sIii", b"_logits_", 512, 131072, chunks
    ) and p.stat().st_size == 20 + chunks * (2048 + 255 * 131076 * 2)


def run(model, log, *args):
    cmd = [
        "taskset",
        "-c",
        os.getenv("CPUS", "6-17"),
        str(exe),
        "-m",
        str(model),
        "-ngl",
        "0",
        "--no-repack",
        "--fit",
        "off",
        "--check-tensors",
        "-c",
        "512",
        "-b",
        str(batch),
        "-ub",
        str(batch),
        "-t",
        os.getenv("THREADS", "12"),
        "-tb",
        os.getenv("THREADS", "12"),
        "--chunks",
        str(chunks),
        *map(str, args),
    ]
    print("Running", log, flush=True)
    with log.open("w") as f:
        sp.run(
            cmd, stdin=sp.DEVNULL, stdout=f, stderr=sp.STDOUT, timeout=21600, check=True
        )
    return log.read_text(errors="replace")


def stats(text):
    row = {}
    for key, pattern in [
        ("ppl", r"Mean PPL\(Q\)"),
        ("base", r"Mean PPL\(base\)"),
        ("ratio", r"Mean PPL\(Q\)/PPL\(base\)"),
        ("mean", r"Mean\s+KLD"),
        ("p99", r"99\.0%\s+KLD"),
        ("max", "Maximum KLD"),
        ("rms", "RMS Δp"),
        ("top", "Same top p"),
    ]:
        m = re.search(pattern + r"\s*:\s*([-\d.]+)(?:\s*±\s*([\d.]+))?", text)
        if not m:
            raise ValueError("missing " + key)
        row[key] = float(m[1])
        if m[2]:
            row[key + "_unc"] = float(m[2])
    return row


def report(rows):
    save(out / "summary.json", rows)
    lines = [
        "# Quantization quality against BF16",
        "",
        f"{chunks} chunks × 255 scored tokens per corpus. The code sample uses llama.cpp Python files. Prose uses WikiText-2 test. Lower mean KL and a perplexity ratio near one indicate closer predictions.",
        "",
        "| Model | Corpus | PPL ratio | Mean KL | 99th percentile | Maximum | Same top token | RMS Δp |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            "| {model} | {corpus} | {ratio:.5f} | {mean:.5f} | {p99:.5f} | {max:.4f} | {top:.2f}% | {rms:.2f}% |".format(
                **r
            )
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def saved_references(folder, meta, texts):
    """Never regenerate a missing or mismatched external reference."""
    if folder.resolve() == out.resolve():
        raise ValueError("External references must be separate from the output")
    stamps = json.loads((folder / "base-complete.json").read_text())
    for name, path in texts.items():
        base = folder / f"base-{name}.kld"
        stamp = json.loads((folder / f"base-{name}.json").read_text())
        if (stamps.get(name) != stamp
                or stamp["meta"] != dict(meta, corpus_sha=sha(path))
                or not valid(base) or sha(base) != stamp["sha256"]):
            raise ValueError(f"Incompatible external {name} reference")
    return stamps


def main():
    out.mkdir(parents=True, exist_ok=True)
    lock = open("results/inference.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if chunks <= 0 or batch < 512 or batch % 512:
        raise ValueError("invalid chunk or batch size")
    if (
        sp.run(
            ["pgrep", "-x", "llama-server|llama-perplexity|llama-bench"],
            stdout=sp.DEVNULL,
        ).returncode
        == 0
    ):
        raise SystemExit("another inference process is active")
    ref = Path(os.getenv("REF", "models/speed-bf16.gguf"))
    external = os.getenv("KLD_READ_ONLY_BASE")
    bases = Path(external) if external else out
    if external and (bases.resolve() == out.resolve() or not ref.is_file()):
        raise ValueError("Use a separate reference directory and provide BF16")
    marker = out / "base-complete.json"
    old = json.loads(marker.read_text()) if marker.exists() else {}
    if not external:
        marker.unlink(missing_ok=True)
    texts = corpora()
    digest = sha(ref) if ref.exists() else old["code"]["meta"]["ref_sha"]
    meta = dict(
        ref_sha=digest,
        ctx=512,
        chunks=chunks,
        batch=batch,
        binary=sha(exe),
        threads=os.getenv("THREADS", "12"),
    )
    if external:
        stamps = saved_references(bases, meta, texts)
    else:
        stamps = {}
        for name, path in texts.items():
            base = out / f"base-{name}.kld"
            stamp = out / f"base-{name}.json"
            m = dict(meta, corpus_sha=sha(path))
            stored = json.loads(stamp.read_text()) if stamp.exists() else {}
            if (
                stored.get("meta") != m
                or not valid(base)
                or sha(base) != stored.get("sha256")
            ):
                if not ref.is_file():
                    raise ValueError(f"Cannot restore {name} without reference")
                if shutil.disk_usage(out).free < chunks * 67000000 + 5 * 2**30:
                    raise OSError("Low disk space")
                tmp = base.with_suffix(".partial")
                tmp.unlink(missing_ok=True)
                res = run(
                    ref, out / f"base-{name}.log", "-f", path, "--kl-divergence-base", tmp
                )
                if "Final estimate: PPL" not in res or not valid(tmp):
                    raise ValueError("Incomplete reference " + name)
                tmp.replace(base)
                stored = dict(meta=m, sha256=sha(base))
                save(stamp, stored)
            stamps[name] = stored
        save(marker, stamps)
    print("Both reference files verified", flush=True)
    models = [Path(m) for m in sys.argv[1:]] or [
        Path("models/" + s + ".gguf")
        for s in ("cascade-3-Q4_K_M", "speed-q40", "speed-mixed")
    ]
    prior = out / "summary.json"
    rows = (
        [
            r
            for r in json.loads(prior.read_text())
            if r["reference"] == stamps and r["model"] not in {p.stem for p in models}
        ]
        if prior.exists()
        else []
    )
    report(rows)
    errors = []
    for model in models:
        model_sha = sha(model)
        for name in texts:
            try:
                s = run(
                    model,
                    out / f"{model.stem}-{name}.log",
                    "--kl-divergence-base",
                    bases / f"base-{name}.kld",
                    "--kl-divergence",
                )
                rows.append(
                    dict(
                        model=model.stem,
                        sha256=model_sha,
                        corpus=name,
                        reference=stamps,
                        **stats(s),
                    )
                )
                report(rows)
            except (sp.SubprocessError, ValueError) as error:
                errors.append((model.name, name, str(error)))
    if errors:
        raise SystemExit(str(errors))


if __name__ == "__main__":
    main()
