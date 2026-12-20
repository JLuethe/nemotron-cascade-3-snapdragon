"""Cascade V2 experiments. The default action only prints a plan."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
PIN = "59b716523f1ba73be12a9f0f51eb4c072b7fa523"
V1_SHA = "7c339b1f80e0087f77f35e75eaf4479d0970d4ee775e9390a2b93e7483548b48"
BF = Path("models/v2-bf16.gguf")
OUT = Path("results/v2")
GIB = 2**30
# Dino Vitale's labels are retained for direct comparison with his December 19 report.
RECIPES = {
    "v2b": ("IQ4_NL", "IQ4_NL", False, 18),
    "v2a": ("IQ4_NL", "IQ4_NL", True, 18),
    "v2c": ("IQ4_NL", "Q5_0", False, 20),
    "v2d": ("Q5_0", "Q5_0", False, 22),
}


def require(ok, why):
    if not ok:
        raise SystemExit(why)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def space(gib):
    require(shutil.disk_usage("models").free >= (gib + 20) * GIB,
            f"Need {gib + 20} GiB free for this stage including reserve")


def quant_command(name, target, matrix=None, threads=12):
    require(1 <= threads <= 18, "Set between 1 and 18 quantization threads")
    up, down, calibrated, _ = RECIPES[name]
    require(calibrated == bool(matrix), "Only v2a requires and accepts --imatrix")
    cmd = ["build/bin/llama-quantize"]
    if matrix:
        cmd += ["--imatrix", str(matrix)]
    for pattern, dtype in [
        ("ffn_up_exps", up), ("ffn_down_exps", down),
        ("ssm_(in|out)", "Q8_0"), ("attn_(q|k|v|output)", "Q8_0"),
        ("ffn_(up|down)_shexp", "Q8_0"),
    ]:
        cmd += ["--tensor-type", pattern + "=" + dtype.lower()]
    return cmd + ["--output-tensor-type", "q8_0", "--token-embedding-type", "q8_0",
                  str(BF), str(target), up, str(threads)]


def check_map(tensors, name):
    up, down = RECIPES[name][:2]
    expected = Counter({"F32": 237, "Q8_0": 118})
    expected.update([up] * 23 + [down] * 23)
    require(Counter(tensors.values()) == expected, "Unexpected tensor types")
    for direction, dtype in [("up", up), ("down", down)]:
        group = [v for k, v in tensors.items() if k.endswith(f".ffn_{direction}_exps.weight")]
        require(group == [dtype] * 23, f"Unexpected {direction} expert mapping")


def validate(path, name):
    sys.path[:0] = ["llama.cpp/gguf-py", "benchmarks"]
    from gguf import GGUFReader
    from validate import signature
    require(signature(BF) == signature(path), "BF16 structure mismatch")
    types = {t.name: t.tensor_type.name for t in GGUFReader(str(path)).tensors}
    check_map(types, name)
    return types


def prepare():
    require(not BF.exists(), "Reference already exists")
    existing = sum(min(f.stat().st_size, 59 * GIB)
                   for f in Path("models/source").glob("model-*.safetensors*") if f.is_file())
    space(120 - min(58, existing // GIB))
    subprocess.run([sys.executable, "scripts/download.py"], check=True)
    space(60)
    tmp = BF.with_suffix(".partial.gguf")
    subprocess.run([sys.executable, "llama.cpp/convert_hf_to_gguf.py", "models/source",
                    "--outtype", "bf16", "--outfile", str(tmp)], check=True)
    subprocess.run([sys.executable, "scripts/check.py", str(tmp)], check=True,
                   env=dict(os.environ, PYTHONPATH="llama.cpp/gguf-py"))
    save(OUT / "reference.json", {"sha256": sha(tmp), "pin": PIN})
    tmp.replace(BF)


def build(name, matrix, threads=12):
    dest = Path(f"models/{name}.gguf")
    require(not dest.exists(), f"Refusing to replace {dest}")
    tmp = dest.with_suffix(".partial.gguf")
    require(not tmp.exists(), "Inspect the incomplete candidate before another conversion")
    cmd = quant_command(name, tmp, matrix, threads)
    space(RECIPES[name][3])
    digest = sha(BF)
    require(digest == json.loads((OUT / "reference.json").read_text())["sha256"],
            "BF16 checksum mismatch")
    record = dict(pin=PIN, command=cmd, reference=digest, matrix=sha(matrix) if matrix else None)
    subprocess.run(cmd, check=True)
    record["types"] = validate(tmp, name)
    record["sha256"] = sha(tmp)
    save(OUT / f"{name}.json", record)
    tmp.replace(dest)


def configs(v1, candidate):
    return [{"name": "v1", "model": str(v1)},
            {"name": candidate.stem, "model": str(candidate), "control": "v1"}]


def compare(args):
    name = args.candidate
    model = Path(f"models/{name}.gguf")
    receipt = json.loads((OUT / f"{name}.json").read_text())
    require(sha(model) == receipt["sha256"], "Candidate checksum mismatch")
    require(sha(args.v1) == V1_SHA, "Use the published mixed Q4_0 file")
    if args.action == "cpu":
        config = OUT / f"{name}-cpu.json"
        save(config, configs(args.v1.resolve(), model))
        cmd = [sys.executable, "benchmarks/repeat.py", "--configs", str(config),
               "--rounds", "7", "--seed", "19", "--require-idle"]
        subprocess.run(cmd, check=True)
        return
    require(sha(BF) == receipt["reference"], "Reference checksum mismatch")
    env = dict(os.environ, REF=str(BF), THREADS="12", CHUNKS="40", BATCH="2048",
               CPUS="6-17", PERPLEXITY="build/bin/llama-perplexity")
    require(not Path("results/kld").is_symlink(), "Use a private results directory")
    if args.saved:
        env["KLD_READ_ONLY_BASE"] = str(args.saved.resolve())
    else:
        env.pop("KLD_READ_ONLY_BASE", None)
        space(6)
    subprocess.run([sys.executable, "benchmarks/kld.py", str(args.v1), str(model)],
                   env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="plan",
                        choices=["plan", "prepare", "build", "quality", "cpu"])
    parser.add_argument("--quant-threads", type=int, default=12)
    parser.add_argument("--candidate", choices=RECIPES, default="v2b")
    parser.add_argument("--imatrix", type=Path)
    parser.add_argument("--v1", type=Path, default=Path("models/speed-mixed.gguf"))
    parser.add_argument("--saved", type=Path, help="Read-only V1 results/kld directory")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    require(Path.cwd() == ROOT, "Run from the isolated checkout root")
    if args.action == "plan":
        for name, (up, down, calibrated, _) in RECIPES.items():
            print(f"{name}: up={up} down={down} imatrix={calibrated}")
        print(f"Free disk: {shutil.disk_usage('.').free / GIB:.1f} GiB. No jobs started.")
        return
    require(args.execute, "Preview only. Use --execute after competing work finishes.")
    require(not args.saved or args.action == "quality", "--saved is for quality only")
    require(not args.imatrix or args.action == "build", "--imatrix is for build only")
    require(not any(Path(p).is_symlink() for p in ("models", "results", "build", "llama.cpp")),
            "Use an isolated checkout")
    require(Path("llama.cpp/.git").exists() and subprocess.check_output(
        ["git", "-C", "llama.cpp", "rev-parse", "HEAD"], text=True).strip() == PIN,
        "Run scripts/setup.sh in this checkout first")
    require(sys.prefix != sys.base_prefix, "Use .venv/bin/python from scripts/setup.sh")
    require(sys.flags.optimize == 0, "Checks require normal Python assertions")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "lab.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action in ("quality", "cpu"):
            compare(args)
        else:
            with Path("results/inference.lock").open("a") as inference:
                fcntl.flock(inference, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if args.action == "prepare":
                    prepare()
                else:
                    build(args.candidate, args.imatrix, args.quant_threads)


if __name__ == "__main__":
    main()
