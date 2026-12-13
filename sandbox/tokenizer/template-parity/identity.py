"""Independent computation of span identities (gate G-TX-5), with hashlib, from the layout of
Rust-TS-Tokio-Inference-Engine src/rt/ctx_trie.rs lines 95 to 106 (node_hash) and 276 to 308
(the chain). Nothing here reads or calls the Rust code.

    python -I identity.py <tokenizer dir> <reference.txt> <out file>

Two things are written.

  fixed  the identities of fixed small inputs (kinds, ids and salts written below), which the Rust
         tests contain as constants.
  cases  for the conversations named in CASES, the spans cut from the REFERENCE's ids (a span
         starts at each <|im_start|> id; its kind is given by the role word after it) and the
         identity chain over them. The Rust renderer's spans and identities must equal these.
         The conversations chosen hold no <|im_start|> inside their text, so cutting at every
         <|im_start|> id is the same as cutting at the turns.
"""
import hashlib
import re
import struct
import sys

from transformers import AutoTokenizer

KINDS = [
    "system", "tool_schema", "document", "user_turn", "assistant_turn",
    "tool_call", "tool_result", "code", "media_ref", "span",
]
CASES = [
    "b06-multi-turn-with-system-generation-prompt",
    "b08-multi-turn-no-system-generation-prompt",
    "b17-six-turns-with-system",
    "t19-two-assistants-one-each-side-of-the-last-query",
    "r05-two-wrapped-users-after-the-query",
    "c06-user-mixed-scripts-and-code",
    "n01-user-e-plus-combining-acute",
]
SALTS = [b"", b"om-test-salt"]
IM_START = 248045


def node(parent, kind, salt, ids):
    h = hashlib.sha256()
    h.update(parent if parent is not None else bytes(32))
    h.update(b"rt-node-v1")
    h.update(struct.pack("<I", KINDS.index(kind)))
    h.update(struct.pack("<Q", len(salt)))
    h.update(salt)
    for t in ids:
        h.update(struct.pack("<I", t))
    return h.digest()


def read_reference(path):
    cases = {}
    name = None
    with open(path, encoding="ascii") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("case "):
                name = line[5:]
            elif line.startswith("ids "):
                parts = line.split()
                n = int(parts[1])
                ids = [int(x) for x in parts[2:]]
                assert len(ids) == n
                cases[name] = ids
    return cases


def main():
    tok_dir, ref_path, out_path = sys.argv[1:4]
    tok = AutoTokenizer.from_pretrained(tok_dir)
    out = []
    # fixed inputs
    a = node(None, "system", b"", [1, 2, 3])
    b = node(a, "user_turn", b"", [4])
    c = node(b, "assistant_turn", b"", [5, 6])
    out.append("fixed chain-system-user-assistant salt= ids=1,2,3|4|5,6 " + " ".join(x.hex() for x in (a, b, c)))
    s = b"om-test-salt"
    a2 = node(None, "system", s, [1, 2, 3])
    out.append("fixed first-system salt=om-test-salt ids=1,2,3 " + a2.hex())
    k = node(None, "span", b"", [1, 2, 3])
    out.append("fixed first-span salt= ids=1,2,3 " + k.hex())
    p = node(a, "user_turn", b"", [1, 2, 3])
    out.append("fixed second-user-after-system salt= ids=1,2,3 " + p.hex())
    q = node(None, "user_turn", b"", [1, 2, 3])
    out.append("fixed first-user salt= ids=1,2,3 " + q.hex())
    e = node(None, "span", b"", [])
    out.append("fixed first-span-empty salt= ids= " + e.hex())
    # conversations
    ref = read_reference(ref_path)
    for name in CASES:
        ids = ref[name]
        starts = [i for i, t in enumerate(ids) if t == IM_START]
        assert starts and starts[0] == 0, name
        ends = starts[1:] + [len(ids)]
        for salt in SALTS:
            parent = None
            parts = []
            for st, en in zip(starts, ends):
                role = tok.decode([ids[st + 1]])
                kind = {"system": "system", "user": "user_turn", "assistant": "assistant_turn"}[role]
                parent = node(parent, kind, salt, ids[st:en])
                parts.append("%s:%d:%d:%s" % (kind, st, en, parent.hex()))
            out.append("case %s salt=%s %s" % (name, salt.decode("ascii"), " ".join(parts)))
    with open(out_path, "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    print("lines=%d" % len(out))


if __name__ == "__main__":
    main()
