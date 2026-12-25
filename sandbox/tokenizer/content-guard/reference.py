"""Reference side of packet GUARD-1 (evidence/intake/tokenizer/content-guard/CRITERION.txt).

Provenance: written in this repository (packet GUARD-1, 2026-12-24). Consumers:
crates/om-transduce/tests/template_parity.rs and crates/om-server/tests/tool_parity.rs.

Computes, with transformers and tokenizers and no call into crates/, the ids a request must get when
no text of the request may become an added token:

1. every added token of this vocabulary starts with `<`. Each `<` the REQUEST wrote is replaced by one
   private-use character before rendering, so every added token found in the rendering was written by
   the template (a token that starts in a literal cannot reach into content either: no literal of the
   template ends in the beginning of one, which is checked below);
2. the template's five comparisons with `<think>`, `</think>`, `<tool_response>` and `</tool_response>`
   compare with the replaced form, so it takes the same branches. Checked on every case: the rendering
   with the characters put back equals the reference's own rendering of the untouched request;
3. the rendering is cut at its added tokens; the text between them gets its `<` back and is encoded by
   the same tokenizer.json with an empty `added_tokens` list, which cannot give an added token.

    python -I reference.py <tokenizer dir> <conversations.txt> <tool cases.jsonl> <generated.jsonl> <out.txt>

Writes one line for each case that renders: its set, its name, and `same` when the ids are the
reference's own, or `held` and the ids where they are not. The generated set has its ids in both cases,
because no other file holds them. Exit status is non-zero on any problem.
"""
import importlib.util
import json
import os
import re
import sys
import unicodedata

import tokenizers
from transformers import AutoTokenizer

HELD = "\ue000"
HERE = os.path.dirname(os.path.abspath(__file__))


def nfc(s):
    return unicodedata.normalize("NFC", s)


def load_parse():
    spec = importlib.util.spec_from_file_location("tp", os.path.join(HERE, "../template-parity/reference.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def hold(x):
    """The value with every `<` of every string the template copies replaced."""
    if isinstance(x, str):
        return x.replace("<", HELD)
    if isinstance(x, list):
        return [hold(v) for v in x]
    if isinstance(x, dict):
        return {hold(k): hold(v) for k, v in x.items()}
    return x


def held_message(m):
    # The role and the part types are words of the format, not text.
    return {k: (v if k == "role" else hold(v)) for k, v in m.items()}


def main():
    tok_dir, conv, tools, generated, out_path = sys.argv[1:6]
    tok = AutoTokenizer.from_pretrained(tok_dir)
    template = open(os.path.join(tok_dir, "chat_template.jinja"), encoding="utf-8").read()
    marked = template
    for old, n in [
        ("'</think>' in content", 1),
        ("content.split('</think>')", 2),
        (".split('<think>')", 1),
        ("content.startswith('<tool_response>')", 1),
        ("content.endswith('</tool_response>')", 1),
    ]:
        assert marked.count(old) == n, old
        marked = marked.replace(old, old.replace("<", HELD))
    spec = json.load(open(os.path.join(tok_dir, "tokenizer.json"), encoding="utf-8"))
    added = {a["content"]: a["id"] for a in spec["added_tokens"]}
    # Tokens the class adds beside tokenizer.json count too.
    for i, a in tok.added_tokens_decoder.items():
        added.setdefault(a.content, i)
    assert all(a.startswith("<") for a in added)
    # No literal of the template ends in the beginning of an added token.
    literals = re.findall(r"'((?:[^'\\\\]|\\\\.)*)'", template) + re.split(r"\{[{%#].*?[}%#]\}", template, flags=re.S)
    assert len(literals) > 50, len(literals)
    for s in literals:
        assert not any(s.endswith(a[:k]) for a in added for k in range(1, len(a))), s
    spec["added_tokens"] = []
    plain = tokenizers.Tokenizer.from_str(json.dumps(spec))
    by_length = sorted(added, key=len, reverse=True)

    def encode(text):
        ids, start, at = [], 0, 0
        while at < len(text):
            hit = next((a for a in by_length if text.startswith(a, at)), None) if text[at] == "<" else None
            if hit is None:
                at += 1
                continue
            ids += plain.encode(text[start:at].replace(HELD, "<"), add_special_tokens=False).ids
            ids.append(added[hit])
            at += len(hit)
            start = at
        return ids + plain.encode(text[start:].replace(HELD, "<"), add_special_tokens=False).ids

    rows, problems, counts = [], [], {}

    def one(which, name, messages, kw, want_render):
        try:
            text = tok.apply_chat_template(messages, tokenize=False, **kw)
        except Exception as e:
            if want_render:
                problems.append("%s: expected a render, the reference raised %s" % (name, e))
            return
        if not want_render:
            return
        assert HELD not in text, name
        ref = tok.encode(text, add_special_tokens=False)
        held_kw = dict(kw)
        if kw.get("tools"):
            held_kw["tools"] = hold(kw["tools"])
        held = tok.apply_chat_template(
            [held_message(m) for m in messages], tokenize=False, chat_template=marked, **held_kw
        )
        if held.replace(HELD, "<") != text:
            problems.append(name + ": the held rendering is not the reference's text")
        ids = encode(held)
        # In normal form: a combining mark after a marker now joins its `>` (U+0338 gives U+226F), as it
        # does after any other text, where the reference leaves it alone behind the added token.
        if nfc(tok.decode(ids)) != nfc(tok.decode(ref)):
            problems.append(name + ": the guarded ids decode to another text")
        same = ids == ref
        rows.append("%s %s %s" % (which, name, ("same" if same else "held") + ("" if same and which != "generated" else " " + " ".join(map(str, ids)))))
        c = counts.setdefault(which, [0, 0])
        c[0 if same else 1] += 1

    tp = load_parse()
    for c in tp.parse(conv):
        kw = {"add_generation_prompt": c["gen"]}
        if c["tools"]:
            kw["tools"] = [tp.TOOL] * c["tools"]
        if c["thinking"] is not None:
            kw["enable_thinking"] = c["thinking"]
        one("template", c["name"], c["messages"], kw, c["expect"] == "render")
    for which, path in [("tool", tools), ("generated", generated)]:
        for line in open(path, encoding="ascii"):
            c = json.loads(line)
            if c["expect"] == "render":
                for m in c["messages"]:
                    for call in m.get("tool_calls") or []:
                        call["function"]["arguments"] = json.loads(call["function"]["arguments"])
            kw = {"tools": c.get("tools"), "add_generation_prompt": True}
            one(which, c["name"], c["messages"], kw, c["expect"] == "render")
    with open(out_path, "w", encoding="ascii", newline="\n") as f:
        f.writelines(r + "\n" for r in rows)
    for k, (s, d) in counts.items():
        print("%s: ids as the reference's %d, held apart %d" % (k, s, d))
    print("problems=%d" % len(problems))
    for p in problems:
        print("PROBLEM " + p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
