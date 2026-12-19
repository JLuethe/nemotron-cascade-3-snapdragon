"""Exercise chat, code generation and mock tool calls. Never run generated code."""
import ast
import json
import os
import urllib.request

url = "http://127.0.0.1:" + os.getenv("PORT", "8093") + "/v1/chat/completions"

def chat(prompt, *, thinking=False, **kwargs):
    payload = dict(model="cascade-3", messages=[dict(role="user", content=prompt)],
                   max_tokens=256, temperature=0, chat_template_kwargs={"enable_thinking": thinking}, **kwargs)
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as response:
        data = json.load(response)
    print(json.dumps(data), flush=True)
    return data["choices"][0]["message"]

if chat("Reply with only the number 42.")["content"].strip() != "42":
    raise ValueError("Unexpected chat reply")
code = chat("Write just one line of Python assigning a lambda to double that returns x * 2. Use x as the parameter. No markdown.")["content"]
if ast.dump(ast.parse(code.strip())) != ast.dump(ast.parse("double = lambda x: x * 2")):
    raise ValueError("Review generated code")
tool = dict(type="function", function=dict(name="lookup", description="Look up a city",
            parameters=dict(type="object", properties={"city": {"type": "string"}}, required=["city"])))
reply = chat("Call lookup for Seattle.", tools=[tool], thinking=True, tool_choice="auto")
if not reply.get("tool_calls"):
    raise ValueError("Expected a structured lookup call")
call = reply["tool_calls"][0]["function"]
if call["name"] != "lookup" or json.loads(call["arguments"]) != {"city": "Seattle"}:
    raise ValueError("Unexpected tool call")
