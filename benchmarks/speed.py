"""Run serial tests from the repository root. Keep raw responses local."""

import hashlib
import json
import os
import socket
import subprocess as sp
import sys
import time
import traceback
import urllib.request
from pathlib import Path
from statistics import median
from extended import post, cascade

out = Path("results/speed")
out.mkdir(exist_ok=True, parents=True)
models = {
    "base": cascade,
    "q40": Path("models/speed-q40.gguf"),
    "mixed": Path("models/speed-mixed.gguf"),
}
prompts = [
    "def add(a, b):\n    return a + b\n" * 42,
    '"""Implement a Python LRU cache with a capacity limit, get and put operations, and tests."""\nfrom collections import OrderedDict\n',
]
tasks = [
    '"""Merge overlapping integer intervals and test boundary cases."""\ndef merge(intervals):\n',
    '"""Return shortest path in a grid with obstacles using BFS."""\nfrom collections import deque\n',
    '"""Write a context manager for atomic file replacement."""\nimport tempfile\n',
    '"""Parse CSV text into dataclasses, reporting invalid rows."""\nimport csv\n',
    '"""Write a decorator implementing retries with exponential backoff."""\nimport time\n',
    '"""Find strongly connected components of a directed graph."""\ndef components(graph):\n',
]


def run(
    label,
    model="base",
    extra="",
    threads=12,
    binary="build/bin/llama-server",
    distinct=False,
    server_env=None,
):
    print(time.ctime(), label, flush=True)
    if not models[model].is_file():
        raise FileNotFoundError(model)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [
        "taskset",
        "-c",
        "6-17",
        binary,
        "-m",
        str(models[model]),
        "-t",
        str(threads),
        "-tb",
        "12",
        "-ngl",
        "0",
        "-c",
        "8192",
        "-np",
        "1",
        "-ub",
        "512",
        "--port",
        str(port),
        "--host",
        "127.0.0.1",
        "--jinja",
        "-lv",
        "4",
    ] + extra.split()
    with (out / f"{label}.log").open("w") as log:
        p = sp.Popen(cmd, stdout=log, stderr=log, env=server_env)
    try:
        for _ in range(120):
            if p.poll() is not None:
                raise RuntimeError("server exited")
            try:
                with urllib.request.urlopen(url + "/health", timeout=2):
                    break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError()
        with (out / f"{label}.chat").open("w") as f:
            test = sp.run(
                [sys.executable, "benchmarks/test.py"],
                env=dict(os.environ, PORT=str(port)),
                stdout=f,
                stderr=f,
                timeout=120,
            )
        data = dict(
            label=label,
            model=model,
            extra=extra,
            threads=threads,
            binary=binary,
            passed=test.returncode == 0,
        )
        for key, prompt in (
            [("unique", None)] if distinct else zip(("repeat", "fresh"), prompts)
        ):
            samples = []
            for i in range(len(tasks) if distinct else 3):
                if distinct:
                    prompt = tasks[i]
                with post(
                    url,
                    "/completion",
                    dict(
                        prompt=prompt,
                        temperature=0,
                        seed=42,
                        n_predict=128,
                        ignore_eos=True,
                        return_tokens=True,
                        cache_prompt=False,
                    ),
                ) as r:
                    obj = json.load(r)
                t = obj["timings"]
                assert t["predicted_n"] == 128
                samples.append(
                    dict(
                        tokens=obj["tokens"],
                        pp=t["prompt_per_second"],
                        tg=t["predicted_per_second"],
                        draft=t.get("draft_n", 0),
                        accepted=t.get("draft_n_accepted", 0),
                        digest=hashlib.sha256(obj["content"].encode()).hexdigest(),
                    )
                )
            data[key] = samples
        (out / f"{label}.json").write_text(json.dumps(data, indent=2))
        print(
            label,
            data["passed"],
            *[
                round(median(s["tg"] for s in data[k]), 2)
                for k in (("unique",) if distinct else ("repeat", "fresh"))
            ],
            flush=True,
        )
        return data
    finally:
        p.terminate()
        try:
            p.wait(timeout=15)
        except sp.TimeoutExpired:
            p.kill()
            p.wait()


def trial(*args, **kw):
    try:
        return run(*args, **kw)
    except Exception:
        traceback.print_exc()


strict = "--cpu-range 6-17 --cpu-strict 1 --cpu-range-batch 6-17 --cpu-strict-batch 1"
if __name__ == "__main__":
    if "initial" in sys.argv:
        trial("baseline")
        for n in (4, 8, 16):
            trial(
                f"ngram{n}", extra=f"--spec-type ngram-mod --spec-ngram-mod-n-max {n}"
            )
        for n in (12, 11, 10):
            trial(f"strict{n}", extra=strict, threads=n)
        for n in (0, 100):
            trial(f"poll{n}", extra=strict + f" --poll {n}")
        trial("control")
    if "compare" in sys.argv:
        for m in models:
            trial(m + "-native", m)
            trial(m + "-arm", m, binary="results/speed/arm/bin/llama-server")

    if "unique" in sys.argv:
        for n in (0, 4, 8, 16):
            trial(
                f"coding{n}",
                extra=f"--spec-type ngram-mod --spec-ngram-mod-n-max {n}" if n else "",
                distinct=True,
            )
        from itertools import zip_longest

        def sequences(cap):
            return [
                item["tokens"]
                for item in json.loads((out / f"coding{cap}.json").read_text())[
                    "unique"
                ]
            ]

        reference = sequences(0)
        for cap in (4, 8, 16):
            pairs = list(zip(reference, sequences(cap)))
            assert len(pairs) == len(tasks) and all(a and b for a, b in pairs)
            print(
                "First differing output token (1-based, None means identical)",
                cap,
                [
                    next(
                        (i for i, (x, y) in enumerate(zip_longest(a, b), 1) if x != y),
                        None,
                    )
                    for a, b in pairs
                ],
            )
