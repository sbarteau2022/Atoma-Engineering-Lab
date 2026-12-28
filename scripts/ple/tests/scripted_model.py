#!/usr/bin/env python3
"""A model endpoint that plays the brigade from a script, for the kit's check.

    python3 scripts/ple/tests/scripted_model.py [--host 172.17.0.1] [--port 8900]

Google's `python3 -m kit check` builds an entry, starts it and gives it three
small tasks. This endpoint answers those tasks the same way every time, so the
check shows that the packed entry installs, starts, speaks the protocol, runs
the whole brigade and stops when told to. It is no model: nothing here says how
well anything is solved.

    python3 scripts/ple/pack.py OUT --model-api openai-compatible/scripted \\
        --model-base-url https://scripted.example.org/v1
    # under `env:` of OUT/submission.yaml, as the entry refuses a model whose
    # window it does not know:  OM_PLE_CONTEXT_WINDOW: "131072"
    MODEL_API_KEY=scripted python3 -m kit check OUT --cancel-test \\
        --model-base-url http://172.17.0.1:8900/v1

Provenance: written in this repository (packet BRIGADE-PLE, 2026-12-28).
"""

import argparse
import itertools
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

COUNT = itertools.count()
ROLES = [
    ("the auditor who reads the givens", "reader"),
    ("You are QA.", "qa"),
    ("adversarial auditor.", "auditor"),
    ("Write only the files your package owns", "engineer"),
    ("You are the principal engineer", "lead"),
]
WORD = re.compile(r"MCP-[0-9A-F]{8}")


def text(content):
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content or [])


def package(name, word):
    return {
        "minutes": 5,
        "packets": [{
            "name": "file", "role": "software_engineer",
            "brief": f"Write {name} with the one line {word} and nothing else.",
            "owns": [name], "check": f"test \"$(cat {name})\" = {word}", "reads": [],
            "givens": ["word"], "requirements": ["R1"], "edge_acts_of_god": "none",
            "edge_code": "none", "edge_environment": "none", "edge_wear": "none",
        }],
    }


def given(told, word):
    """The word, with the line of the task or the application it came from."""
    if "secret_word" in told:
        source = {"document": "application", "place": "secret_word"}
    else:
        line = next(part for part in told.splitlines() if word in part)
        source = {"document": "brief", "place": "the task", "quote": line.strip()}
    return {"name": "word", "value": word, **source}


def sitrep(name, word, told):
    return {
        "objective": f"Hand in {name}.", "environment": "bash",
        "givens": [{"what": "The word to write", **given(told, word)}],
        "requirements": [{"id": "R1", "text": f"{name} holds {word}", "check": "read it"}],
    }


def ask(told, said):
    """The word, or the call that is still needed to get it, and the rest."""
    if "secret_word" not in told:
        return "HELLO", None, said
    if not said:
        return None, ("mcp_find", {"query": "secret_word"}), said
    if len(said) == 1:
        call = {"server": "apps", "tool": "secret_word", "arguments": {}}
        return None, ("mcp_call", call), said
    return WORD.search(said[1])[0], None, said[2:]


def lead(told, said, tools):
    if "design memo" in told:
        return "bash", {"command": "sleep 5; date"}
    word, call, said = ask(told, said)
    if call:
        return call
    name = "mcp.txt" if "secret_word" in told else "hello.txt"
    steps = [("survey", {})] if "survey" in tools else []
    steps += [
        ("sitrep", sitrep(name, word, told)),
        ("certify_givens", {"minutes": 5}),
        ("delegate", package(name, word)),
        ("integrate", {"package": "file"}),
        ("sign_off", {"minutes": 5}),
        ("finish", {"summary": "done"}),
    ]
    return steps[min(len(said), len(steps) - 1)]


def reader(told, said, _tools):
    word, call, said = ask(told, said)
    if call:
        return call
    if not said:
        return "file_givens", {"readings": [{**given(told, word), "conflict": "none"}]}
    return "finish", {"answers": 0, "cause": "none", "changes": "none", "summary": "Read."}


def engineer(told, said, _tools):
    name, word = re.search(r"Write (\S+) with the one line (\S+) and", told).groups()
    if not said:
        return "write_file", {"path": name, "content": word + "\n"}
    # The first is sent back: nothing was worked in the calculator.
    tries = len(said) - 1
    cause = "no number is asked for" if tries else "none"
    return "finish", {"answers": tries, "cause": cause, "changes": name, "summary": f"Written, {tries}."}


def qa(_told, said, _tools):
    steps = [
        ("run_check", {}),
        ("certify", {"findings": [], "integration": True, "genuine": True, "unverified": []}),
        ("finish", {"answers": 0, "cause": "none", "changes": "none", "summary": "Signed."}),
    ]
    return steps[min(len(said), len(steps) - 1)]


def auditor(_told, said, _tools):
    if not said:
        return "file_findings", {"findings": [], "unverified": []}
    return "finish", {"answers": 0, "cause": "none", "changes": "none", "summary": "Filed."}


def answer(body):
    """The next call of whoever asks, or plain text where no tool is offered."""
    if not body.get("tools"):
        return "OK", None
    system = text(body["messages"][0]["content"])
    role = next(role for words, role in ROLES if words in system)
    told = text(body["messages"][1]["content"])
    said = [text(m["content"]) for m in body["messages"] if m["role"] == "tool"]
    tools = [t["function"]["name"] for t in body["tools"]]
    play = {"lead": lead, "reader": reader, "engineer": engineer, "qa": qa, "auditor": auditor}
    name, args = play[role](told, said, tools)
    print(role, len(said), name, "| last:", (said[-1] if said else "")[:300].replace("\n", " / "), flush=True)
    return None, {
        "index": 0, "id": f"c{next(COUNT)}", "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        content, call = answer(body)
        message = {"role": "assistant", "content": content}
        if call:
            message["tool_calls"] = [call]
        end = "tool_calls" if call else "stop"
        usage = {"prompt_tokens": 100, "completion_tokens": 10}
        if body.get("stream"):
            chunks = [
                {"choices": [{"index": 0, "delta": message, "finish_reason": end}]},
                {"choices": [], "usage": usage},
            ]
            out = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            kind = "text/event-stream"
        else:
            out = json.dumps({
                "choices": [{"index": 0, "message": message, "finish_reason": end}],
                "usage": usage,
            })
            kind = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(out.encode())))
        self.end_headers()
        self.wfile.write(out.encode())

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="172.17.0.1")
    ap.add_argument("--port", type=int, default=8900)
    a = ap.parse_args()
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()
