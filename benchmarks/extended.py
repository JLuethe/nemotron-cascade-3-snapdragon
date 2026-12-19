"""Measure one local server at a time. Only numeric summaries leave results/."""

from pathlib import Path
from statistics import median
import json
import os
import re
import socket
import subprocess as sp
import time
import traceback
import urllib.request

out = Path("results")
out.mkdir(exist_ok=True)
cascade = Path("models/cascade-3-Q4_K_M.gguf")
qwen = Path(
    os.getenv(
        "QWEN_MODEL",
        "../qwen4-cpu/models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    )
)
accel = Path(os.getenv("ACCEL_ROOT", "../qwen4-cpu/accel-research")).resolve()
rows = []
notes = []
trial = 0


def report():
    lines = [
        "# Snapdragon X2 Elite measurements",
        "",
        "8K context, one slot. Median of five timed requests after warm-up. "
        "Identical input text, 128 output tokens. First token includes localhost HTTP latency. "
        "Peak RSS includes file-backed pages. Accelerator trials use separate backend builds.",
        "",
        "| Run | Threads | Microbatch | Repack | Prompt tok/s | Decode tok/s | First token ms | Peak GiB |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for name, n, ub, pack, pp, tg, ttft, mem in rows:
        lines.append(
            f"| {name} | {n} | {ub} | {pack} | {pp:.2f} | {tg:.2f} | {ttft:.0f} | {mem:.2f} |"
        )
    lines += ["", *["- " + s for s in notes], ""]
    (out / "summary.md").write_text("\n".join(lines))
    print(lines[-2], len(rows), "successful measurements", flush=True)


def post(url, path, body):
    req = urllib.request.Request(
        url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(req, timeout=150)


def measure(url):
    body = dict(
        prompt="def add(a, b):\n    return a + b\n" * 42,
        stream=True,
        n_predict=128,
        temperature=0,
        ignore_eos=True,
        cache_prompt=False,
    )
    start = time.monotonic()
    first = stats = None
    with post(url, "/completion", body) as stream:
        for line in stream:
            if not line.startswith(b"data: ") or b"[DONE]" in line:
                continue
            event = json.loads(line[6:])
            if first is None and event.get("content"):
                first = (time.monotonic() - start) * 1000
            if event.get("timings"):
                stats = event["timings"]
    if (
        first is None
        or not stats
        or stats["predicted_n"] != 128
        or stats["prompt_n"] < 200
    ):
        raise ValueError(stats)
    return stats["prompt_per_second"], stats["predicted_per_second"], first


def run(
    name,
    n=12,
    ub=512,
    pack=True,
    model=cascade,
    backend="cpu",
    layers=0,
    flags=(),
    repeats=5,
    warmup=0,
    cfg=None,
):
    global trial
    trial += 1
    print("Starting", name, n, ub, pack, flush=True)
    log = out / f"extended-{trial}.log"
    exe = Path("build/bin/llama-server")
    env = os.environ.copy()
    device = "none"
    if backend == "pinned":
        exe = Path("build/vulkan/bin/llama-server")
        device = "Vulkan0"
    elif backend != "cpu":
        htp = backend == "htp"
        base = (
            accel
            / ("linux-arm64-snapdragon" if htp else "ubuntu-vulkan-arm64")
            / "llama-b12973"
        )
        lib = base / "lib" if htp else base
        exe = base / ("bin/llama-server" if htp else "llama-server")
        if not htp and (base / "llama-server.release").is_file():
            exe = base / "llama-server.release"
        env["LD_LIBRARY_PATH"] = str(lib) + ":" + str(accel / "fastrpc-src/src/.libs")
        if htp:
            env["ADSP_LIBRARY_PATH"] = (
                str(lib)
                + ";"
                + str(accel / "asus-firmware/QualcommBSP/NPU/qcnspmcdm8480/CDSP")
            )
        device = "HTP0" if htp else "Vulkan0"
        probe = sp.run(
            [exe, "--list-devices"],
            env=env,
            stdout=sp.PIPE,
            stderr=sp.STDOUT,
            text=True,
            timeout=45,
        )
        (out / f"{backend}-devices.log").write_text(probe.stdout)
        if (
            probe.returncode
            or device not in probe.stdout
            or ("Adreno" not in probe.stdout and not htp)
        ):
            raise RuntimeError("Device unavailable")
    if cfg:
        exe = Path(cfg["binary"])
        env.update(cfg.get("env", {}))
        device = cfg.get("device", "none")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [
        "taskset",
        "-c",
        cfg["cpus"] if cfg else f"{18 - n}-17",
        exe,
        "-m",
        model,
        "-t",
        str(n),
        "-tb",
        str(n),
        "-ub",
        str(ub),
        "-c",
        "8192",
        "-np",
        "1",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--device",
        device,
        "-ngl",
        str(layers),
        "--fit",
        "off",
        "--jinja",
        "-lv",
        "4",
    ]
    if not pack:
        cmd.append("--no-repack")
    if not layers and not cfg:
        cmd[cmd.index("--device") + 1] = "none"
    cmd.extend(flags)
    with log.open("w") as f:
        proc = sp.Popen(cmd, env=env, stdout=f, stderr=sp.STDOUT)
    try:
        for _ in range(420):
            if proc.poll() is not None:
                raise RuntimeError("Server exited")
            try:
                with urllib.request.urlopen(url + "/health", timeout=1) as reply:
                    if reply.status == 200:
                        break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError("Load timeout")
        if layers:
            text = log.read_text(errors="replace")
            if device not in text or not re.search(r"offloaded [1-9]\d*/", text):
                raise RuntimeError("Unverified offload")
        body = dict(
            messages=[
                dict(
                    role="user",
                    content="What is 13 plus 29? Answer with the number only.",
                )
            ],
            temperature=0,
            max_tokens=256,
            chat_template_kwargs={"enable_thinking": False},
        )
        with post(url, "/v1/chat/completions", body) as reply:
            answer = json.load(reply)["choices"][0]["message"]["content"]
        if not re.fullmatch(r"\s*42\.?\s*", answer or ""):
            raise ValueError("Arithmetic mismatch")
        for _ in range(warmup):
            measure(url)
        samples = [measure(url) for _ in range(repeats)]
        (out / f"samples-{trial}.json").write_text(json.dumps(samples))
        rss = int(
            re.search(r"VmHWM:\s+(\d+)", Path(f"/proc/{proc.pid}/status").read_text())[
                1
            ]
        )
        row = (name, n, ub, pack, *map(median, zip(*samples)), rss / 1048576)
        rows.append(row)
        return row
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except sp.TimeoutExpired:
            proc.kill()
            proc.wait()


def attempt(name, *args, **kwargs):
    try:
        return run(name, *args, **kwargs)
    except Exception as exc:
        traceback.print_exc()
        notes.append(f"{name} did not pass ({type(exc).__name__}).")
    finally:
        report()


def score(row):
    return 512 / row[4] + 128 / row[5]


def main():
    if not cascade.is_file():
        raise FileNotFoundError(cascade)
    base = attempt("Cascade Q4_K_M")
    if qwen.is_file():
        attempt("Qwen4 UD-Q4_K_XL", model=qwen)
    else:
        notes.append("Qwen4 file unavailable.")
    if not base:
        notes.append("CPU baseline unavailable. Dependent trials skipped.")
        report()
        return
    for n in (6, 8, 10, 18):
        attempt(f"CPU {n}", n)
    best = min((r for r in rows if not r[0].startswith("Qwen")), key=score)
    for ub, pack in [(128, True), (256, True), (512, False)]:
        attempt(f"CPU batch {ub}", best[1], ub, pack)
    best = min((r for r in rows if not r[0].startswith("Qwen")), key=score)
    if best[1:4] == base[1:4]:
        notes.append(
            "Baseline won the screening sweep. No distinct candidate to compare."
        )
    else:
        notes.append(
            "Use paired.py to confirm the screening result. No automatic settings change."
        )
    for i in range(5):
        attempt(f"Baseline repeat {i + 1}", repeats=1)
        if best[1:4] != base[1:4]:
            attempt(f"Candidate repeat {i + 1}", *best[1:4], repeats=1)
    report()
    (out / "cpu-complete.md").write_text((out / "summary.md").read_text())
    for backend, levels in [("vulkan", (1, 4, 8, 16, 24)), ("htp", (1, 2, 4))]:
        if backend == "htp" and not os.access("/dev/fastrpc-cdsp", os.R_OK | os.W_OK):
            notes.append("Hexagon blocked by FastRPC device access. No NPU result.")
            report()
            continue
        attempt(f"{backend} CPU control", backend=backend)
        attempt(
            f"{backend} no op offload",
            backend=backend,
            layers=1,
            flags=["--no-op-offload"],
        )
        attempt(
            f"{backend} CPU experts", backend=backend, layers=99, flags=["--cpu-moe"]
        )
        for layers in levels:
            if not attempt(
                f"{backend} {layers} layers", backend=backend, layers=layers
            ):
                break


if __name__ == "__main__":
    main()
