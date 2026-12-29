# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Instrument pinned Rust functions and check complete library test transcripts."""

import json
import re
import subprocess
import time

from chamber import command, run
from refactor import PARSER
from repair_tasks import OPS, digest, mine

SPLITS = {
    "learn": ["regulator", "engine-ir", "task", "fixed"],
    "gate": ["coord", "calc", "ple", "drive"],
    "test": ["sched", "torus", "intel", "harness-model", "gate"],
}
CRATES = ["om-" + c for v in SPLITS.values() for c in v]
INVERT = dict(zip(OPS, ("!=", "==", ">=", "<=", ">", "<"), strict=True))


def build(root, crate):
    ok, log = run(
        root / "repo",
        root / "build",
        [
            "test",
            "--locked",
            "--offline",
            "--no-run",
            "--lib",
            "-p",
            crate,
            "--message-format=json",
        ],
    )
    bins = []
    for line in log.splitlines():
        if line.startswith("{"):
            e = json.loads(line)
            if (
                e.get("executable")
                and "lib" in e["target"]["kind"]
                and e["profile"]["test"]
            ):
                bins.append(e["executable"])
            if (
                e.get("reason") == "compiler-message"
                and e["message"]["level"] == "error"
            ):
                print(e["message"]["rendered"][:600], flush=True)
    if not ok or len(bins) != 1:
        raise RuntimeError(log[-500:])
    return bins[0]


def transcript(log, code):
    entries = re.findall(
        r"^test (.+?) \.\.\. (ok|FAILED|ignored.*)$", log, re.MULTILINE
    )
    totals = re.findall(
        r"^test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored;",
        log,
        re.MULTILINE,
    )
    names = sorted(n for n, _ in entries)
    passed = sum(s == "ok" for _, s in entries)
    failed = sum(s == "FAILED" for _, s in entries)
    if (
        len(totals) != 1
        or not names
        or len(set(names)) != len(names)
        or list(map(int, totals[0][1:]))
        != [passed, failed, len(names) - passed - failed]
        or code != (101 if failed else 0)
        or totals[0][0] != ("FAILED" if failed else "ok")
    ):
        return "invalid", []
    return ("failed" if failed else "passed"), sorted(
        (n, s.startswith("ignored")) for n, s in entries
    )


def sites(log):
    coverage = {}
    for section in re.finditer(
        r"^---- (.+?) stdout ----\n(.*?)(?=^---- .+? stdout ----|\Z)",
        log,
        re.MULTILINE | re.DOTALL,
    ):
        name, body = section.groups()
        for index in re.findall(r"^SHADOW-HIT-(\d+)$", body, re.MULTILINE):
            coverage.setdefault(int(index), set()).add(name)
    return coverage


def execute(root, binary, switch="", subset=None, trace=None):
    args = command(root / "repo", root / "build", [])
    args = args[: args.index("--")] + [
        "--setenv",
        "SHADOW_PLAN",
        switch,
        "--",
        binary,
        "--test-threads=8",
    ]
    if trace is not None:
        args.append("--show-output")
    if subset is not None:
        if not subset:
            raise ValueError("empty filter")
        args.extend(["--exact", *subset])
    start = time.monotonic()
    try:
        p = subprocess.run(
            args,
            check=False,
            cwd=root / "repo",
            env={"PATH": "/usr/bin:/bin"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return "timeout", [], 60
    status, names = transcript(p.stdout, p.returncode)
    if trace is not None:
        trace.update(sites(p.stdout))
    if status == "failed" and not switch:
        print(
            [x for x in p.stdout.splitlines() if x.endswith("... FAILED")][:5],
            flush=True,
        )
    if status == "invalid":
        print(p.stdout[-450:], flush=True)
    return status, names, round(time.monotonic() - start, 4)


def baseline(root):
    data = {}
    for c in CRATES:
        binary = build(root, c)
        status, names, secs = execute(root, binary)
        print(c, status, len(names), secs, flush=True)
        if status != "passed" or not any(not ignored for _, ignored in names):
            names = None
        data[c] = names
        (root / "baseline.json").write_text(json.dumps(data))


def functions(node):
    if node.type == "function_item":
        yield node
    elif (
        node.type != "mod_item"
        or "test" not in node.child_by_field_name("name").text.decode()
    ):
        for child in node.named_children:
            yield from functions(child)


def comparisons(node):
    if node.type == "binary_expression":
        token = node.child_by_field_name("operator")
        if (
            token.text.decode() in OPS
            and node.child_by_field_name("right").type == "integer_literal"
        ):
            yield token
            return
    for child in node.named_children:
        yield from comparisons(child)


def switch_expr(token, index, slot):
    left = token.parent.child_by_field_name("left").text.decode()
    right = token.parent.child_by_field_name("right").text.decode()
    arms = []
    for k, op in enumerate(OPS):
        patterns = " | ".join(
            f'Ok("{index}:{a}{b}")'
            for a in range(6)
            for b in range(6)
            if (a, b)[slot] == k
        )
        arms.append(f"{patterns} => ({left}) {op} {right},")
    return (
        "({ ::std::thread_local! { static HIT: ::std::cell::Cell<bool> = const { ::std::cell::Cell::new(false) }; } "
        + 'HIT.with(|h| if !h.replace(true) { ::std::eprintln!("SHADOW-HIT-'
        + str(index)
        + '"); }); '
        + '(match ::std::env::var("SHADOW_PLAN").as_deref() {'
        + "".join(arms)
        + "_ => "
        + token.parent.text.decode()
        + "})})"
    ).encode()


def instrument(root):
    old = {(t.path, a) for split in mine() for t in split for a, _ in t.spans}
    seen = set()
    tasks = []
    for c in CRATES:
        count = 0
        for path in sorted((root / "repo" / "crates" / c / "src").rglob("*.rs")):
            rel = str(path.relative_to(root / "repo"))
            if "test" in rel or count >= 12:
                continue
            raw = path.read_bytes()
            edits = []
            for f in functions(PARSER.parse(raw).root_node):
                if count >= 12:
                    break
                if re.search(rb"\b(while|loop|for|unsafe|const)\b", f.text):
                    continue
                prev = f.prev_named_sibling
                if prev and prev.type == "attribute_item" and b"test" in prev.text:
                    continue
                tokens = list(comparisons(f))[:2]
                if len(tokens) != 2 or any((rel, t.start_byte) in old for t in tokens):
                    continue
                body = f.child_by_field_name("body")
                masked = body.text
                for t in reversed(tokens):
                    masked = (
                        masked[: t.start_byte - body.start_byte]
                        + b"?"
                        + masked[t.end_byte - body.start_byte :]
                    )
                key = digest(b"".join(masked.split()))
                if key in seen:
                    continue
                seen.add(key)
                index = len(tasks)
                xs = [t.parent.child_by_field_name("left").text for t in tokens]
                ys = [t.parent.child_by_field_name("right").text for t in tokens]
                point = [
                    sum(y == b"0" for y in ys),
                    sum(b"." in x for x in xs),
                    1 if xs[0] == xs[1] else 2,
                ]
                tasks.append(
                    {
                        "id": index,
                        "crate": c,
                        "path": rel,
                        "line": f.start_point.row + 1,
                        "name": f.child_by_field_name("name").text.decode(),
                        "masked": key,
                        "point": point,
                        "answer": [t.text.decode() for t in tokens],
                    }
                )
                count += 1
                for j, t in enumerate(tokens):
                    edits.append(
                        (
                            t.parent.start_byte,
                            t.parent.end_byte,
                            switch_expr(t, index, j),
                        )
                    )
            if edits:
                for a, b, repl in reversed(edits):
                    raw = raw[:a] + repl + raw[b:]
                path.write_bytes(raw)
    (root / "tasks.json").write_text(json.dumps(tasks, indent=2))
    return tasks
