"""Reference side of the chat-template parity (evidence/intake/tokenizer/template-parity/CRITERION.txt).

Reads the fixed conversation set, renders every conversation with transformers'
apply_chat_template on the checkpoint's own tokenizer folder (the tokenizer only; no model is
loaded), and writes the text and the ids. Python is the reference here and is outside the model
boundary: nothing of this goes into crates/.

    python -I reference.py <tokenizer dir> <conversations.txt> <reference.txt>

Exit status is non-zero when a case does not behave as its `expect` line says (a case the
criterion lists as rendering must render, one it lists as an error must raise) or when the two
reference calls disagree (the ids of tokenize=True must equal encode(text)). Nothing is dropped
from the output in that case.
"""
import re
import sys

from transformers import AutoTokenizer

TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
TOOL_CALL = {
    "type": "function",
    "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
}

TOKEN = re.compile(r'"((?:[^"\\]|\\.)*)"|(\S+)')
ESCAPE = re.compile(r"\\(?:u\{([0-9a-fA-F]{1,6})\}|(.))", re.S)
ROLES = {"system", "user", "assistant", "tool", "developer"}


def unescape(s):
    def one(m):
        if m.group(1) is not None:
            return chr(int(m.group(1), 16))
        c = m.group(2)
        table = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", '"': '"'}
        if c not in table:
            raise ValueError("unknown escape \\" + c)
        return table[c]

    return ESCAPE.sub(one, s)


def escape(s):
    out = []
    for ch in s:
        o = ord(ch)
        if ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif 0x20 <= o < 0x7F:
            out.append(ch)
        else:
            out.append("\\u{%x}" % o)
    return "".join(out)


def tokens_of(line):
    toks = []
    for m in TOKEN.finditer(line):
        if m.group(1) is not None:
            toks.append(("str", unescape(m.group(1))))
        else:
            toks.append(("word", m.group(2)))
    return toks


def parse(path):
    cases = []
    cur = None
    with open(path, encoding="ascii") as f:
        for n, raw in enumerate(f, 1):
            line = raw.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            t = tokens_of(line)
            head = t[0][1]
            if head == "case":
                cur = {"name": t[1][1], "expect": None, "gen": False, "tools": 0,
                       "thinking": None, "messages": []}
            elif head == "expect":
                cur["expect"] = t[1][1]
            elif head == "gen":
                cur["gen"] = t[1][1] == "1"
            elif head == "tools":
                cur["tools"] = int(t[1][1])
            elif head == "thinking":
                cur["thinking"] = t[1][1] == "true"
            elif head == "end":
                assert cur["expect"] is not None, cur["name"]
                cases.append(cur)
                cur = None
            elif head in ROLES:
                msg = {"role": head}
                rest = t[1:]
                if rest[0] == ("word", "none"):
                    msg["content"] = None
                    rest = rest[1:]
                elif rest[0][0] == "str":
                    msg["content"] = rest[0][1]
                    rest = rest[1:]
                elif rest[0] == ("word", "parts"):
                    rest = rest[1:]
                    parts = []
                    while rest and (rest[0][0] == "str" or rest[0][1] in ("@image", "@video")):
                        k, v = rest[0]
                        if k == "str":
                            parts.append({"type": "text", "text": v})
                        else:
                            parts.append({"type": v[1:]})
                        rest = rest[1:]
                    msg["content"] = parts
                else:
                    raise ValueError("line %d: bad content" % n)
                while rest:
                    key = rest[0][1]
                    if key == "reasoning":
                        msg["reasoning_content"] = rest[1][1]
                    elif key == "tool_calls":
                        msg["tool_calls"] = [TOOL_CALL] * int(rest[1][1])
                    else:
                        raise ValueError("line %d: unknown field %s" % (n, key))
                    rest = rest[2:]
                cur["messages"].append(msg)
            else:
                raise ValueError("line %d: unknown item %s" % (n, head))
    assert cur is None, "a case has no end"
    return cases


def main():
    tok_dir, conv_path, out_path = sys.argv[1:4]
    tok = AutoTokenizer.from_pretrained(tok_dir)
    assert tok.sanitize_control_tokens is False, "the tokenizer turns on control-token sanitising"
    cases = parse(conv_path)
    names = [c["name"] for c in cases]
    assert len(set(names)) == len(names), "duplicate case names"
    out = []
    problems = []
    for c in cases:
        kwargs = {"add_generation_prompt": c["gen"]}
        if c["tools"]:
            kwargs["tools"] = [TOOL] * c["tools"]
        if c["thinking"] is not None:
            kwargs["enable_thinking"] = c["thinking"]
        out.append("case " + c["name"])
        try:
            text = tok.apply_chat_template(c["messages"], tokenize=False, **kwargs)
            ids = tok.apply_chat_template(
                c["messages"], tokenize=True, return_dict=False, **kwargs
            )
            ids = [int(i) for i in ids]
            again = tok.encode(text, add_special_tokens=False)
            if again != ids:
                problems.append(c["name"] + ": tokenize=True and encode(text) differ")
            out.append("status ok")
            out.append('text "%s"' % escape(text))
            out.append("ids %d %s" % (len(ids), " ".join(str(i) for i in ids)))
            if c["expect"] == "error":
                problems.append(c["name"] + ": expected an error, the reference rendered")
        except Exception as e:  # the reference's own failure is the datum
            out.append("status error")
            out.append("error_type %s" % type(e).__name__)
            out.append('message "%s"' % escape(str(e)))
            if c["expect"] != "error":
                problems.append(c["name"] + ": expected a render, the reference raised")
        out.append("end")
    with open(out_path, "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    print("cases=%d problems=%d" % (len(cases), len(problems)))
    for p in problems:
        print("PROBLEM " + p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
