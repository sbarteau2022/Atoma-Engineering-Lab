# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Mine masked predicates without reading prior patches or executing source."""

import hashlib
import itertools
import json
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path

from chamber import ROOT, run
from refactor import PARSER

PIN = "5f6918864cd1c166da4b31a5ee1542cc541a6f7af8b680b087dcc93cbbbf2cdb"
OPS = ("==", "!=", "<", ">", "<=", ">=")
SKIP = {"om-seal", "om-private", "om-jail", "om-reuse"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def packed(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def tree(node):
    """Return a binary Boolean tree with ordered comparison-token leaves."""
    if node.type == "parenthesized_expression":
        return tree(node.named_children[0])
    if node.type != "binary_expression":
        return None
    token = node.child_by_field_name("operator")
    op = token.text.decode()
    if op in OPS:
        return "?", [token]
    if op in ("&&", "||"):
        left = tree(node.child_by_field_name("left"))
        right = tree(node.child_by_field_name("right"))
        if left and right:
            return "(" + left[0] + op + right[0] + ")", left[1] + right[1]
    return None


def predicates(node):
    parsed = tree(node)
    if parsed and 2 <= len(parsed[1]) <= 4:
        yield node, *parsed
        return
    for child in node.named_children:
        yield from predicates(child)


@dataclass(frozen=True)
class Task:
    path: str
    line: int
    pattern: str
    masked: tuple
    answer: tuple
    original: bytes
    spans: tuple

    @property
    def crate(self):
        return self.path.split("/")[1]

    def restore(self, plan):
        data = self.original
        if len(plan) != len(self.spans) or any(op not in OPS for op in plan):
            raise ValueError("invalid edit sequence")
        for (start, end), op in reversed(list(zip(self.spans, plan, strict=True))):
            data = data[:start] + op.encode() + data[end:]
        return data

    def manifest(self):
        return {
            "path": self.path,
            "line": self.line,
            "sha256": digest(self.original),
            "masked": digest(packed(self.masked)),
            "pattern": self.pattern,
            "spans": self.spans,
        }


def mine():
    by_crate = {}
    seen = set()
    with subprocess.Popen(
        ["git", "archive", PIN, "crates"], cwd=ROOT, stdout=subprocess.PIPE
    ) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as stream:
            for item in stream:
                parts = Path(item.name).parts
                if (
                    not item.isfile()
                    or len(parts) < 4
                    or parts[2] != "src"
                    or parts[1] in SKIP
                    or not item.name.endswith(".rs")
                ):
                    continue
                raw = stream.extractfile(item).read()
                parsed = PARSER.parse(raw)
                if parsed.root_node.has_error:
                    continue
                options = []
                for node, pattern, tokens in predicates(parsed.root_node):
                    spans = tuple((t.start_byte, t.end_byte) for t in tokens)
                    # Strip spacing, retaining operand text and connective order.
                    chunks = tuple(
                        b"".join(raw[i:j].split()).decode()
                        for i, j in zip(
                            [node.start_byte] + [b for a, b in spans],
                            [a for a, b in spans] + [node.end_byte],
                            strict=True,
                        )
                    )
                    if chunks in seen:
                        continue
                    options.append(
                        Task(
                            item.name,
                            node.start_point.row + 1,
                            pattern,
                            chunks,
                            tuple(t.text.decode() for t in tokens),
                            raw,
                            spans,
                        )
                    )
                if options:
                    t = min(
                        options, key=lambda t: (-len(t.spans), digest(packed(t.masked)))
                    )
                    seen.add(t.masked)
                    by_crate.setdefault(t.crate, []).append(t)
        if proc.wait():
            raise RuntimeError("git archive failed")
    # Greedy crate balancing depends only on group sizes and names.
    halves = [[], []]
    for crate, items in sorted(by_crate.items(), key=lambda e: (-len(e[1]), e[0])):
        min(halves, key=len).extend(items)

    def sample(group):
        if len(group) < 100:
            raise ValueError("insufficient distinct files")
        return sorted(group, key=lambda t: digest(t.path.encode()))[:100]

    return tuple(map(sample, halves))


def probes(n):
    return [(-1,) * n, (0,) * n, (1,) * n]


def evaluate(pattern, ops, values):
    # No source evaluation. Reduce a fully parenthesized Boolean expression.
    out = []
    j = 0
    for c in pattern:
        if c == "?":
            x = values[j]
            out.append(
                (x == 0, x != 0, x < 0, x > 0, x <= 0, x >= 0)[OPS.index(ops[j])]
            )
            j += 1
        elif c in "&|":
            if out[-1] != c:
                out.append(c)
        elif c == ")":
            b, op, a = out.pop(), out.pop(), out.pop()
            out.append((a and b) if op == "&" else (a or b))
    if len(out) != 1 or j != len(ops):
        raise ValueError("malformed tree")
    return out[0]


def signature(pattern, plan):
    return tuple(evaluate(pattern, plan, row) for row in probes(len(plan)))


def expression(pattern, ops):
    terms = iter(f"(x[{i}] {op} 0)" for i, op in enumerate(ops))
    return "".join(next(terms) if c == "?" else c for c in pattern)


def verify_rust(cases, work):
    """Compile generated predicates over independent signed trichotomy inputs."""
    src = work / "crate"
    target = work / "build"
    (src / "src").mkdir(parents=True)
    target.mkdir()
    (src / "Cargo.toml").write_text(
        '[package]\nname="predicate-audit"\nversion="0.0.0"\nedition="2021"\n'
    )
    (src / "Cargo.lock").write_text(
        'version = 4\n\n[[package]]\nname = "predicate-audit"\nversion = "0.0.0"\n'
    )
    # No project or recorded code is executed. The expressions are built
    # exclusively from parser-selected punctuation and whitelisted operators.
    functions = []
    for pattern, plan in cases:
        if any(c not in "()&|?" for c in pattern) or any(op not in OPS for op in plan):
            raise ValueError("unsafe token")
        functions.append(f"(|x| {expression(pattern, plan)}, {len(plan)})")
    (src / "src/main.rs").write_text(
        """
#![allow(unused_parens)]
fn main(){
    let predicates:&[(fn([i32;4])->bool,u32)]=&[
"""
        + ",\n".join(functions)
        + """
    ];
    for (f,n) in predicates {
        let mut bits=0u128;
        for mut j in 0..3u32.pow(*n) {
            let mut row=[0;4];
            for i in (0..*n as usize).rev(){ row[i]=(j%3) as i32-1; j/=3; }
            bits=2*bits+f(row) as u128;
        }
        println!("{}",bits);
    }
}"""
    )
    ok, log = run(src, target, ["run", "--locked", "--quiet", "--offline"])
    if not ok:
        raise RuntimeError(log[-1500:])
    answers = list(map(int, log.splitlines()))
    result = {}
    for (pattern, plan), actual in zip(cases, answers, strict=True):
        expected = 0
        for row in itertools.product((-1, 0, 1), repeat=len(plan)):
            expected = expected * 2 + evaluate(pattern, plan, row)
        if actual != expected:
            raise ValueError("Rust and Python disagree")
        result[pattern, plan] = actual
    return result
