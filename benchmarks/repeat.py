"""Randomized paired rounds. The primary outcome is estimated seconds per 512+128 tokens."""

import argparse
import fcntl
import json
import math
import os
import random
import statistics as st
import threading
import time
from pathlib import Path
import extended as e
from paired import sensor
import subprocess as sp


def configs(args):
    os.environ.setdefault("ACCEL_ROOT", str(e.accel))
    raw = (
        json.loads(Path(args.configs).read_text())
        if args.configs
        else [
            dict(name="baseline"),
            dict(name="ub256", ub=256),
            dict(name="no-repack", repack=False),
        ]
    )
    rows = []
    seen = set()
    for item in raw:
        cfg = dict(
            binary="build/bin/llama-server",
            model=str(e.cascade),
            threads=12,
            ub=512,
            repack=True,
            ngl=0,
            device="none",
            args=[],
            env={},
        )
        cfg.update({k: v for k, v in item.items() if not k.startswith("_")})
        cfg = json.loads(os.path.expandvars(json.dumps(cfg)))
        if isinstance(cfg["binary"], list):
            cfg["binary"] = next(
                (b for b in cfg["binary"] if Path(b).is_file()), cfg["binary"][0]
            )
        cfg["cpus"] = args.cpus or cfg.get("cpus") or f"{18 - cfg['threads']}-17"
        sig = json.dumps(
            {k: v for k, v in cfg.items() if k not in ("name", "control")},
            sort_keys=True,
        )
        if sig in seen or any(c["name"] == cfg["name"] for c in rows):
            raise SystemExit("duplicate configuration or name")
        seen.add(sig)
        rows.append(cfg)
    return rows


def fmt(v):
    return f"{st.median(v):.2f} [{min(v):.2f}, {max(v):.2f}]"


def analyze(out, meta, records, margin):
    lines = [
        "# Shuffled server trials",
        "",
        f"Seed {meta['seed']}. Median [min, max] across fresh server starts. {meta['warmup']} warm-up and {meta['requests']} timed requests per start. Score is 512 / prompt rate + 128 / decode rate in seconds. Lower is better.",
        "",
        "|Setting|n|Prompt tok/s|Decode tok/s|First token ms|Score s|Peak RSS GiB|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    good = {}
    for cfg in meta["configs"]:
        name = cfg["name"]
        runs = {
            r["round"]: r["row"] for r in records if r["name"] == name and "row" in r
        }
        good[name] = runs
        if not runs:
            lines.append(f"|{name}|0|—|—|—|—|—|")
            continue
        values = [fmt([r[i] for r in runs.values()]) for i in (4, 5, 6)]
        values.extend(
            [
                fmt([e.score(r) for r in runs.values()]),
                fmt([r[7] for r in runs.values()]),
            ]
        )
        lines.append(f"|{name}|{len(runs)}|" + "|".join(values) + "|")
    lines += [
        "",
        "## Paired score ratios",
        "",
        f"Geometric mean of same-round ratios with percentile 95% intervals from 10,000 paired bootstrap samples. A ratio below one favors the setting. Require at least five pairs and a full interval outside ±{margin:.0%}. Small samples are exploratory.",
        "",
        "|Setting|Control|Pairs|Ratio [95% interval]|Result|",
        "|---|---|---:|---:|---|",
    ]
    for cfg in meta["configs"][1:]:
        name = cfg["name"]
        ctrl = cfg.get("control", meta["configs"][0]["name"])
        pairs = sorted(good[name].keys() & good[ctrl].keys())
        if not pairs:
            continue
        x = [math.log(e.score(good[name][i]) / e.score(good[ctrl][i])) for i in pairs]
        rng = random.Random(meta["seed"])
        dist = sorted(
            math.exp(sum(rng.choices(x, k=len(x))) / len(x)) for _ in range(10000)
        )
        lo, hi = dist[250], dist[9749]
        verdict = (
            "incomplete"
            if len(x) < 5
            else "faster"
            if hi < 1 - margin
            else "slower"
            if lo > 1 + margin
            else "inconclusive"
        )
        lines.append(
            f"|{name}|{ctrl}|{len(x)}|{math.exp(st.mean(x)):.3f} [{lo:.3f}, {hi:.3f}]|{verdict}|"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def sample(stop, trace):
    while not stop.is_set():
        s = sensor()
        trace.append(s)
        stop.wait(0.5)


def mains():
    return {
        p.parent.name: p.read_text().strip()
        for p in Path("/sys/class/power_supply").glob("*/online")
    }


def main():
    parser = argparse.ArgumentParser()
    for name, default in [
        ("rounds", 5),
        ("requests", 3),
        ("warmup", 1),
        ("seed", 1),
        ("margin", 0.03),
        ("cooldown", 15.0),
    ]:
        parser.add_argument("--" + name, type=type(default), default=default)
    for name in ("configs", "cpus", "analyze"):
        parser.add_argument("--" + name)
    parser.add_argument("--require-idle", action="store_true")
    args = parser.parse_args()
    if args.analyze:
        path = Path(args.analyze)
        analyze(
            path.parent,
            json.loads((path.parent / "meta.json").read_text()),
            [json.loads(line) for line in path.read_text().splitlines()],
            args.margin,
        )
        return
    cfgs = configs(args)
    lock = open("results/inference.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    e.out = Path("results/repeat") / time.strftime("%Y%m%d-%H%M%S")
    e.out.mkdir(parents=True)
    meta = dict(
        vars(args), configs=[{k: v for k, v in c.items() if k != "env"} for c in cfgs]
    )
    (e.out / "meta.json").write_text(json.dumps(meta, indent=2))
    records = []
    for rnd in range(1, args.rounds + 1):
        order = cfgs.copy()
        random.Random(args.seed * 1000 + rnd).shuffle(order)
        for pos, c in enumerate(order):
            if records:
                time.sleep(args.cooldown)
            others = sp.run(
                ["pgrep", "-x", "llama-server|llama-bench|llama-perplexity"],
                capture_output=True,
                text=True,
            ).stdout.split()
            if others and args.require_idle:
                raise SystemExit("another inference process active")
            r = dict(
                name=c["name"], round=rnd, position=pos, others=others, power=mains()
            )
            stop = threading.Event()
            trace = []
            sampler = threading.Thread(target=sample, args=(stop, trace), daemon=True)
            sampler.start()
            try:
                r["row"] = e.run(
                    c["name"],
                    n=c["threads"],
                    ub=c["ub"],
                    pack=c["repack"],
                    model=c["model"],
                    layers=c["ngl"],
                    flags=c["args"],
                    cfg=c,
                    repeats=args.requests,
                    warmup=args.warmup,
                )
            except Exception as exc:
                r["error"] = str(exc)
            finally:
                stop.set()
                sampler.join()
            (e.out / f"telemetry-{rnd}-{pos}.json").write_text(json.dumps(trace))
            records.append(r)
            with (e.out / "runs.jsonl").open("a") as f:
                print(json.dumps(r), file=f)
            analyze(e.out, meta, records, args.margin)


if __name__ == "__main__":
    main()
