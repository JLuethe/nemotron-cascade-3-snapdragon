"""Short deterministic code reading checks. Never run model-generated code."""

import json
import socket
import subprocess as sp
import sys
import time
import urllib.request
from speed import models, out, post

cases = [
    ("print(sum(range(1,8,2)))", "16"),
    ('print("snapdragon"[2:7:2])', "ada"),
    ("print(17//3 + 17%3)", "7"),
    ("a=[2,3]; b=a; b+=a[:1]; print(len(a))", "3"),
    ("print(sorted([10, 2, 3],key=str)[1])", "2"),
    ("print(len({x%3 for x in range(11)}))", "3"),
    ("print(sum(i*i for i in range(5) if i%2))", "10"),
    ('print("ababa".count("aba"))', "1"),
    ("a=[1,2,3,4]; print(a.pop(-2)+a[-1])", "7"),
    ("print(2**3**2)", "512"),
]


def quality(label, thinking=False, binary="build/bin/llama-server"):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with (out / f"{label}-quality.log").open("w") as f:
        p = sp.Popen(
            [
                "taskset",
                "-c",
                "6-17",
                binary,
                "-m",
                models[label],
                "-ngl",
                "0",
                "-t",
                "12",
                "-tb",
                "12",
                "-c",
                "8192",
                "-np",
                "1",
                "--jinja",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            stdout=f,
            stderr=f,
        )
    try:
        for _ in range(120):
            if p.poll() is not None:
                raise RuntimeError("load failed")
            try:
                with urllib.request.urlopen(url + "/health", timeout=2):
                    break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError("Server never became ready")
        answers = []
        for code, expected in cases:
            prompt = (
                "What does this Python 3 program print? Reply with just its output, without formatting.\n"
                + code
            )
            with post(
                url,
                "/v1/chat/completions",
                dict(
                    messages=[dict(role="user", content=prompt)],
                    temperature=0,
                    max_tokens=1024 if thinking else 32,
                    chat_template_kwargs=dict(enable_thinking=thinking),
                ),
            ) as r:
                choice = json.load(r)["choices"][0]
            msg = choice["message"]
            ans = (msg.get("content") or "").strip()
            split = (
                bool(msg.get("reasoning_content"))
                and "<think>" not in ans
                and "</think>" not in ans
            )
            reason = choice["finish_reason"]
            status = (
                "truncated"
                if reason == "length"
                else "unsplit"
                if thinking and not split
                else "pass"
                if ans == expected
                else "wrong"
            )
            answers.append(
                dict(
                    answer=ans,
                    expected=expected,
                    status=status,
                    finish_reason=reason,
                    reasoning_split=split,
                )
            )
        if thinking:
            label += "-thinking"
        (out / f"{label}-answers.json").write_text(json.dumps(answers))
        print(label, [x["status"] for x in answers], len(cases), flush=True)
    finally:
        p.terminate()
        try:
            p.wait(timeout=30)
        except sp.TimeoutExpired:
            p.kill()
            p.wait()


if __name__ == "__main__":
    for code, expected in cases:
        assert (
            sp.check_output([sys.executable, "-I", "-c", code], text=True).strip()
            == expected
        )
    for label in sys.argv[1:]:
        quality(label)
        quality(label, True)
