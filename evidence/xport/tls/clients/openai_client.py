"""Recorded replies of API models read by OpenAI's own Python client, streamed
and whole, over HTTP/2 and HTTP/1.1 inside TLS (packet XPORT-3, called by
../interop.sh). The server is crates/om-server/examples/stream_clock.rs with
--records: what a model said then, sent token by token through this server's
edge. Provenance: written in this repository (2026-12-25)."""
import json
import pathlib
import ssl
import sys
from collections import Counter

import httpx
import openai

root, base, model, records = sys.argv[1:]


def calls_of(calls):
    return [(name, json.loads(args)) for name, args in calls]


# What was answered to each request then: two sessions may have asked the same.
then = {}
for asked in sorted(pathlib.Path(records).glob("*/record/exchanges/*.request.json")):
    ask = json.loads(asked.read_bytes())
    answers = then.setdefault(json.dumps([ask["messages"], ask.get("tools")]), (ask, []))[1]
    body = asked.with_name(asked.name.replace("request.json", "response.body"))
    if body.exists() and "choices" in (reply := json.loads(body.read_bytes())):
        m = reply["choices"][0]["message"]
        calls = [(c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls") or []]
        answers.append(((m.get("content") or "").strip(), calls_of(calls)))
tally = Counter()
for http2 in (True, False):
    seen = set()
    wire = httpx.Client(http2=http2, trust_env=False, verify=ssl.create_default_context(cafile=root),
                        event_hooks={"response": [lambda r: seen.add(r.http_version)]})
    client = openai.OpenAI(base_url=base, api_key="none", http_client=wire, max_retries=0)
    tally.clear()
    for ask, answers in then.values():
        if not answers:
            tally["requests with no reply in the record"] += 1
            continue
        ask = ask | {"model": model}
        whole = client.chat.completions.create(**ask).choices[0]
        text, calls, ends, usage = "", {}, [], None
        ask |= {"stream": True, "stream_options": {"include_usage": True}}
        for part in client.chat.completions.create(**ask):
            tally["chunks"] += 1
            usage = part.usage or usage
            for choice in part.choices:
                text += choice.delta.content or ""
                ends += [choice.finish_reason] if choice.finish_reason else []
                for call in choice.delta.tool_calls or []:
                    kept = calls.setdefault(call.index, ["", ""])
                    kept[0] += call.function.name or ""
                    kept[1] += call.function.arguments or ""
        calls = calls_of(calls.values())
        assert text == (whole.message.content or ""), (text, whole)
        assert calls == calls_of((c.function.name, c.function.arguments) for c in whole.message.tool_calls or []), whole
        assert (text.strip(), calls) in answers, (text, calls, answers)
        assert ends == [whole.finish_reason] == ["tool_calls" if calls else "stop"], (ends, whole)
        assert usage and usage.completion_tokens > 0, (ask, usage)
        tally["replies"] += 1
        tally["tool calls"] += len(calls)
        tally["tokens"] += usage.completion_tokens
    assert seen == {"HTTP/2" if http2 else "HTTP/1.1"} and tally["replies"] > 0, (seen, tally)
    print(*seen, "streamed = whole = recorded:", ", ".join(f"{v} {k}" for k, v in tally.items()))
print("openai", openai.__version__, "httpx", httpx.__version__)
