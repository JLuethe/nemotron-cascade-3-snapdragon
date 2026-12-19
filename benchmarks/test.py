"""Exercise chat, code generation and mock tool calls. Never run generated code."""

import ast
import sys
import json
import os
import urllib.request

url = "http://127.0.0.1:" + os.getenv("PORT", "8093") + "/v1/chat/completions"


def chat(prompt, *, thinking=False, **kwargs):
    payload = dict(
        model="cascade-3",
        messages=[dict(role="user", content=prompt)],
        max_tokens=256,
        temperature=0,
        chat_template_kwargs={"enable_thinking": thinking},
        **kwargs,
    )
    req = urllib.request.Request(
        url, json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as response:
        data = json.load(response)
    print(json.dumps(data), flush=True)
    return data["choices"][0]["message"]


if chat("Reply with only the number 42.")["content"].strip() != "42":
    raise ValueError("Unexpected chat reply")
code = chat(
    "Write just one line of Python assigning a lambda to double that returns x * 2. Use x as the parameter. No markdown."
)["content"]
if ast.dump(ast.parse(code.strip())) != ast.dump(ast.parse("double = lambda x: x * 2")):
    raise ValueError("Review generated code")
tool = dict(
    type="function",
    function=dict(
        name="lookup",
        description="Look up a city",
        parameters=dict(
            type="object", properties={"city": {"type": "string"}}, required=["city"]
        ),
    ),
)
matrix = {}
for thinking in (False, True):
    for choice in ("auto", "required"):
        reply = chat(
            "Call lookup for Seattle.",
            tools=[tool],
            thinking=thinking,
            tool_choice=choice,
        )
        calls = reply.get("tool_calls") or []
        call = calls[0]["function"] if calls else {}
        try:
            ok = (
                len(calls) == 1
                and call.get("name") == "lookup"
                and json.loads(call["arguments"]) == {"city": "Seattle"}
            )
        except (KeyError, TypeError, ValueError):
            ok = False
        matrix[thinking, choice] = ok
        print(f"thinking={thinking} choice={choice} pass={ok}", file=sys.stderr)
if not matrix[True, "auto"] or not all(matrix[t, "required"] for t in (True, False)):
    raise ValueError("Structured tool checks failed")
