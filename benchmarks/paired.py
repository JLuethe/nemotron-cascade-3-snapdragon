"""Interleave configurations with a new process for each observation."""

import extended as e
from pathlib import Path
from statistics import median
import json
import subprocess
import sys
import time
import traceback


def sensor():
    def value(path):
        try:
            return int(path.read_text())
        except (OSError, ValueError):
            return None

    return dict(
        time=time.time(),
        khz={
            p.parent.parent.name: value(p)
            for p in Path("/sys/devices/system/cpu").glob(
                "cpu*/cpufreq/scaling_cur_freq"
            )
        },
        millidegrees={
            p.parent.name + ":" + p.read_text().strip(): value(p.parent / "temp")
            for p in Path("/sys/class/thermal").glob("thermal_zone*/type")
        },
    )


def report(records):
    lines = [
        "# Interleaved trials",
        "",
        "Median [minimum, maximum] across independent server starts. One 128-token continuation per start after an arithmetic warm-up. Five passes per configuration, in rotation. Incomplete rows are exploratory.",
        "",
        "| Configuration | n | Prompt tok/s | Decode tok/s | First token ms |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in dict.fromkeys(r["name"] for r in records):
        rows = [r["row"] for r in records if r["name"] == name and "row" in r]

        def stat(i):
            v = [row[i] for row in rows]
            return f"{median(v):.2f} [{min(v):.2f}, {max(v):.2f}]" if v else "failed"

        lines.append(f"| {name} | {len(rows)} | {stat(4)} | {stat(5)} | {stat(6)} |")
    (e.out / "paired.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    configs = {}
    for backend in sys.argv[1:] or ["cpu", "vulkan", "htp", "pinned"]:
        if backend == "cpu":
            configs.update(
                {
                    "native 512": {},
                    "native 256": dict(ub=256),
                    "native no repack": dict(pack=False),
                }
            )
        else:
            for suffix, layers, flags in [
                ("CPU", 0, []),
                ("1 layer", 1, []),
                ("1 layer no-op-offload", 1, ["--no-op-offload"]),
                ("CPU experts", 99, ["--cpu-moe"]),
            ]:
                configs[backend + " " + suffix] = dict(
                    backend=backend, layers=layers, flags=flags
                )
    e.out = Path("results") / time.strftime("paired-%Y%m%d-%H%M%S")
    e.out.mkdir()
    records = []
    for cycle in range(5):
        for name, kw in configs.items():
            if (
                subprocess.run(
                    ["systemctl", "is-active", "--quiet", "qwen4-cpu"]
                ).returncode
                == 0
                or subprocess.run(
                    ["pgrep", "-x", "llama-server"], stdout=subprocess.DEVNULL
                ).returncode
                == 0
            ):
                raise SystemExit("Another server is active")
            record = dict(name=name, cycle=cycle, before=sensor())
            try:
                record["row"] = e.run(name, repeats=1, **kw)
            except Exception as err:
                record["error"] = str(err)
                traceback.print_exc()
            record["after"] = sensor()
            records.append(record)
            with (e.out / "records.jsonl").open("a") as f:
                print(json.dumps(record), file=f)
            report(records)
