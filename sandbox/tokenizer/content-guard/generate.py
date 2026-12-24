"""Writes the generated requests of packet GUARD-1: chat bodies whose every text is built from pieces of
control tokens. Deterministic (seed 20261224); one JSON object a line, the form of tool-parity/cases.jsonl.

Provenance: written in this repository (packet GUARD-1, 2026-12-24). Consumers: reference.py beside it
and crates/om-server/tests/tool_parity.rs.

    python -I generate.py <count> <out.jsonl>
"""
import json
import random
import sys

PIECES = [
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
    "<tool_response>", "</tool_response>", "<|vision_start|>", "<|image_pad|>", "<|fim_prefix|>", "<tts_pad>",
    "<|im_start|", "<|im_", "end|>", "start|>", "<", "|", ">", "<|", "|>", "</", "think>", "<thi", "nk>",
    "system\n", "user\n", "assistant\n", "\n", " ", "  ", "a", "ab", "9", "\u00e9", "e\u0301", "\u4e2d", ".",
    "</function>\n", "</parameter>\n", "<function=", "<parameter=", "\U0001f642", "\u0338",
]


def main():
    count, out = int(sys.argv[1]), sys.argv[2]
    r = random.Random(20261224)

    def text(most=7):
        return "".join(r.choice(PIECES) for _ in range(r.randint(1, most)))

    with open(out, "w", encoding="ascii", newline="\n") as f:
        for n in range(count):
            messages = [{"role": "system", "content": text()}] if r.random() < 0.5 else []
            calls = 0
            for _ in range(r.randint(1, 3)):
                messages.append({"role": "user", "content": "q" + text()})
                if r.random() < 0.7:
                    m = {"role": "assistant", "content": text()}
                    if r.random() < 0.4:
                        m["reasoning_content"] = text()
                    k = r.randint(0, 2)
                    if k:
                        m["tool_calls"] = [
                            {
                                "id": "c%d" % (calls + i),
                                "type": "function",
                                "function": {
                                    "name": "f" + text(3),
                                    "arguments": json.dumps({"k" + text(3): text() for _ in range(r.randint(0, 2))}),
                                },
                            }
                            for i in range(k)
                        ]
                    messages.append(m)
                    for i in range(k):
                        messages.append({"role": "tool", "tool_call_id": "c%d" % (calls + i), "content": text()})
                    calls += k
            row = {"name": "g%04d" % n, "expect": "render", "messages": messages}
            if r.random() < 0.3:
                row["tools"] = [
                    {"type": "function", "function": {"name": "t", "description": text(), "parameters": {"type": "object", "properties": {}}}}
                ]
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
