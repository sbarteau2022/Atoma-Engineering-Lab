"""Reference side of the tool parity (evidence/intake/tokenizer/tool-parity/CRITERION.txt).

Provenance: written in this repository (packet A-1, 2026-12-17). Consumer: crates/om-server/tests/tool_parity.rs.
Renders every case with transformers' apply_chat_template on the checkpoint's own tokenizer folder (no model is loaded) and
writes text and ids, one JSON object a line. Python is the reference here and is outside the model boundary.

    python -I reference.py <tokenizer dir> <cases.jsonl> <reference.jsonl>

Exit status is non-zero when a case expected to render raises, or when the ids of tokenize=True and
encode(text) disagree.
"""
import json
import sys

from transformers import AutoTokenizer


def main():
    tok_dir, cases, out_path = sys.argv[1:4]
    tok = AutoTokenizer.from_pretrained(tok_dir)
    problems, out = [], []
    for line in open(cases, encoding="ascii"):
        c = json.loads(line)
        row = {"name": c["name"]}
        try:
            for m in c["messages"]:
                for call in m.get("tool_calls", []):
                    call["function"]["arguments"] = json.loads(call["function"]["arguments"])
            kw = {"tools": c.get("tools"), "add_generation_prompt": True}
            text = tok.apply_chat_template(c["messages"], tokenize=False, **kw)
            ids = [int(i) for i in tok.apply_chat_template(c["messages"], tokenize=True, return_dict=False, **kw)]
            if ids != tok.encode(text, add_special_tokens=False):
                problems.append(c["name"] + ": tokenize=True and encode(text) differ")
            row.update(text=text, ids=ids)
        except Exception as e:  # the reference's own failure is the datum
            row["error"] = "%s: %s" % (type(e).__name__, e)
            if c["expect"] == "render":
                problems.append(c["name"] + ": expected a render, the reference raised " + row["error"])
        out.append(json.dumps(row, ensure_ascii=True))
    with open(out_path, "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    print("cases=%d problems=%d" % (len(out), len(problems)))
    for p in problems:
        print("PROBLEM " + p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
