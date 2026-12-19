"""Compare paired Python requests with an identical prefix and a changed suffix."""

from speed import post, out
import json
import os
import subprocess as sp
import time
import urllib.request

import socket

with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
url = f"http://127.0.0.1:{port}"
with (out / "prefix.log").open("w") as log:
    p = sp.Popen(
        ["scripts/serve.sh"],
        env=dict(os.environ, PORT=str(port)),
        stdout=log,
        stderr=log,
    )
try:
    for _ in range(360):
        if p.poll() is not None:
            raise RuntimeError("load failed")
        try:
            with urllib.request.urlopen(url + "/health", timeout=2):
                break
        except OSError:
            time.sleep(1)
    else:
        raise TimeoutError("Server not ready")
    rows = []
    for cache in (False, True):
        for i in range(3):
            prefix = f"# Cache trial {cache} {i}\n" + "".join(
                f"def op{j}(x): return x + {j}\n" for j in range(90)
            )
            for suffix in ("# Explain op20", "# Explain op21"):
                with post(
                    url,
                    "/completion",
                    dict(
                        prompt=prefix + suffix,
                        cache_prompt=cache,
                        n_predict=8,
                        temperature=0,
                    ),
                ) as r:
                    data = json.load(r)
                t = data["timings"]
                rows.append(
                    dict(
                        cache=cache,
                        i=i,
                        suffix=suffix,
                        prompt_n=t["prompt_n"],
                        ms=t["prompt_ms"],
                        answer=data["content"],
                    )
                )
    (out / "prefix.json").write_text(json.dumps(rows, indent=2))
finally:
    p.terminate()
    try:
        p.wait(timeout=30)
    except sp.TimeoutExpired:
        p.kill()
        p.wait()
