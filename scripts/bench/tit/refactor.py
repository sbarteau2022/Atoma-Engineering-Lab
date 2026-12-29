# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Synthesize shared Rust integration-test helpers from historical task headers."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import tree_sitter_rust
from tree_sitter import Language, Parser

from chamber import ROOT, snapshot, tests

PARSER = Parser(Language(tree_sitter_rust.language()))


@dataclass(frozen=True)
class Task:
    sid: str
    crate: str
    name: str
    files: tuple[Path, ...]

    def targets(self):
        return {
            "suite" if p.parts[3] == "suite" else p.stem
            for p in self.files
            if p.name != "mod.rs"
        }


def tasks():
    for line in (ROOT / "evidence/mem/corpus-c3/sessions.txt").read_text().splitlines():
        if not re.match(r"^## s\d{3} dedupe ", line):
            continue
        _, sid, _, crate, name, *paths = line.split()
        files = tuple(map(Path, paths))
        if not all("tests" in p.parts for p in files):
            continue
        if not re.fullmatch("om-[a-z-]+", crate) or not re.fullmatch(
            "[a-z0-9_]+", name
        ):
            raise ValueError("unsafe task name")
        if len(set(files)) != len(files) or not all(
            re.fullmatch(
                rf"crates/{crate}/tests/(?:suite/|common/)?[a-z0-9_]+\.rs", str(p)
            )
            for p in files
        ):
            raise ValueError("unexpected paths")
        yield Task(sid, crate, name, files)


def inventory():
    crates = defaultdict(set)
    for t in tasks():
        if t.sid != "s076":  # These two targets require MLX.
            crates[t.crate].update(t.targets())
    return crates


def functions(src, name):
    root = PARSER.parse(src).root_node
    if root.has_error:
        raise ValueError("Rust parse error")
    return [
        n
        for n in root.named_children
        if n.type == "function_item"
        and n.child_by_field_name("name").text == name.encode()
    ]


def plan(root, task, arm):
    # Only factor byte-identical functions, modulo an explicit public re-export.
    if arm not in ("include", "module"):
        raise ValueError("unknown plan")
    groups = defaultdict(list)
    for p in task.files:
        source = (root / p).read_bytes()
        nodes = functions(source, task.name)
        if len(nodes) != 1:
            raise ValueError("expected unique top-level helper")
        node = nodes[0]
        if node.prev_named_sibling and node.prev_named_sibling.type == "attribute_item":
            return {}
        original = node.text
        body = original.removeprefix(b"pub ") if arm == "module" else original
        groups[body].append((p, original))
    changes = {}
    for i, (body, items) in enumerate(groups.items()):
        if len(items) < 2:
            continue
        label = f"shared_{task.name}_{i}"
        shared = Path("crates") / task.crate / "tests" / "recalled" / f"{label}.rs"
        if (root / shared).exists():
            raise ValueError("file collision")
        if arm == "include":
            changes[shared] = body + b"\n"
        else:
            changes[shared] = b"use super::*;\n\npub " + body + b"\n"
        for p, old in items:
            rel = ("../" if p.parent.name != "tests" else "") + f"recalled/{label}.rs"
            if arm == "include":
                replacement = f'include!("{rel}");'
            else:
                vis = "pub " if old.startswith(b"pub ") else ""
                replacement = (
                    f'#[path = "{rel}"]\nmod {label};\n{vis}use {label}::{task.name};'
                )
            src = (root / p).read_bytes()
            (node,) = functions(src, task.name)
            changes[p] = (
                src[: node.start_byte] + replacement.encode() + src[node.end_byte :]
            )
    return changes


def verify(before, after, task, arm):
    # Reverse the permitted edit grammar. Reject changes to any other bytes,
    # lost visibility, single-use extractions and references outside this task.
    added = {p for p in after if p not in task.files}
    if not added or not set(after) & set(task.files):
        return False
    if len({after[p] for p in added}) != len(added):
        return False
    uses = defaultdict(int)
    directory = Path("crates") / task.crate / "tests" / "recalled"
    for p in added:
        if p.parent != directory or not re.fullmatch(
            r"shared_" + task.name + r"_\d+\.rs", p.name
        ):
            return False
    originals = {}
    for path in task.files:
        nodes = functions(before[path], task.name)
        if len(nodes) != 1:
            return False
        originals[path] = nodes[0]
    for path, n in originals.items():
        if path not in after:
            # A singleton may stay local, a duplicate may not.
            def canonical(text):
                return text.removeprefix(b"pub ") if arm == "module" else text

            if any(
                p != path and canonical(node.text) == canonical(n.text)
                for p, node in originals.items()
            ):
                return False
            continue
        old = before[path]
        prefix, suffix = old[: n.start_byte], old[n.end_byte :]
        candidate = after[path]
        if not candidate.startswith(prefix) or not candidate.endswith(suffix):
            return False
        middle = candidate[len(prefix) : len(candidate) - len(suffix)]
        for shared in added:
            link = (
                ("../" if path.parent.name != "tests" else "")
                + "recalled/"
                + shared.name
            )
            if arm == "include":
                if middle != f'include!("{link}");'.encode():
                    continue
                expected = n.text + b"\n"
            elif arm == "module":
                vis = "pub " if n.text.startswith(b"pub ") else ""
                if (
                    middle
                    != f'#[path = "{link}"]\nmod {shared.stem};\n{vis}use {shared.stem}::{task.name};'.encode()
                ):
                    continue
                expected = (
                    b"use super::*;\n\npub " + n.text.removeprefix(b"pub ") + b"\n"
                )
            else:
                return False
            if after[shared] != expected:
                return False
            uses[shared] += 1
            break
        else:
            return False
    return all(uses[p] >= 2 for p in added)


def apply_group(src, crate, arm):
    changes = {}
    for task in tasks():
        if task.crate != crate or task.sid == "s076":
            continue
        before = {p: (src / p).read_bytes() for p in task.files}
        delta = plan(src, task, arm)
        if not delta:
            continue
        if not verify(before, delta, task, arm):
            raise ValueError("edit verification failed")
        for p, raw in delta.items():
            (src / p).parent.mkdir(exist_ok=True)
            (src / p).write_bytes(raw)
        changes[task.sid] = sorted(str(p) for p in delta if p not in before)
    return changes


def repair(root, changes, diagnostics):
    # Diagnostics are hints only. The allowlist is generated independently
    # and the only permitted change is dropping our own unused glob import.
    hints = set(
        re.findall(
            r"warning: unused import: `super(?:::\*)?`\s+--> [^\n]+/recalled/(\w+\.rs):1:",
            diagnostics,
        )
    )
    dropped = []
    for paths in changes.values():
        for path in paths:
            if Path(path).name in hints:
                helper = root / path
                source = helper.read_bytes()
                if not source.startswith(b"use super::*;\n\npub "):
                    raise ValueError("unexpected helper preamble")
                helper.write_bytes(source.removeprefix(b"use super::*;\n\n"))
                dropped.append(path)
    return dropped


def trial(src, target, out, crate, arm, expected):
    from difflib import unified_diff
    from shutil import copytree
    from tempfile import TemporaryDirectory

    from chamber import caught, run

    label = f"{crate}-{arm}"
    bins = inventory()[crate]
    with TemporaryDirectory(dir=out) as tmp:
        root = Path(tmp) / "pin"
        copytree(src, root)
        changes = apply_group(root, crate, "module" if arm == "repair" else arm)
        if arm == "repair":
            removed = repair(root, changes, (out / f"{crate}-module.log").read_text())
            if not removed:
                raise ValueError("no repair opportunity")
        # Reset any targets also present in a preceding arm's build cache.
        files = {p for t in tasks() if t.crate == crate for p in t.files}
        patch = []
        for p in sorted(files | {Path(p) for group in changes.values() for p in group}):
            old = (src / p).read_text().splitlines(True) if (src / p).exists() else []
            new = (root / p).read_text().splitlines(True)
            (root / p).touch()
            patch.extend(
                unified_diff(
                    old,
                    new,
                    fromfile="a/" + str(p) if old else "/dev/null",
                    tofile="b/" + str(p),
                )
            )
        (out / f"{label}.patch").write_text("".join(patch))
        ok, names, log = tests(root, target, crate, bins)
        (out / f"{label}.log").write_text(log)
        matched = ok and names == expected
        result = {
            "crate": crate,
            "arm": arm,
            "groups": changes,
            "baseline": len(expected),
            "passed": len(names),
            "matched": matched,
            "warnings": len(re.findall(r"^warning:", log, re.MULTILINE)),
            "patch_digest": hashlib.sha256("".join(patch).encode()).hexdigest(),
        }
        if arm == "repair":
            result["removed_imports"] = removed
        if matched:
            # Simultaneously sabotage each extracted helper. Keep individual
            # panic markers so one failing test cannot certify another helper.
            markers = {}
            for sid, paths in changes.items():
                for i, path in enumerate(paths):
                    marker = f"TIT_MUTANT_{sid}_{i}_END"
                    markers[marker] = path
                    source = (root / path).read_bytes()
                    parsed = PARSER.parse(source)
                    (fn,) = [
                        n
                        for n in parsed.root_node.named_children
                        if n.type == "function_item"
                    ]
                    start = fn.child_by_field_name("body").start_byte + 1
                    (root / path).write_bytes(
                        source[:start]
                        + f'panic!("{marker}");'.encode()
                        + source[start:]
                    )
            args = ["test", "--offline", "--locked", "--no-fail-fast", "-p", crate]
            for name in sorted(bins):
                args += ["--test", name]
            success, mutant = run(root, target, args)
            (out / f"{label}.mutations").write_text(mutant)
            # Compiler diagnostics quote the injected source too. Require an
            # exact standalone panic payload from a failed runtime test.
            result["detected"] = [
                p
                for marker, p in markers.items()
                if not success and caught(mutant, marker, p)
            ]
        print(label, matched, len(names), len(result.get("detected", [])), flush=True)
        (out / f"{label}.json").write_text(json.dumps(result, indent=2) + "\n")
        return result


def experiment(src, target, out, crates):
    for crate in crates:
        ok, names, log = tests(src, target, crate, inventory()[crate])
        (out / f"{crate}.log").write_text(log)
        print("baseline", crate, ok, len(names), flush=True)
        if not ok:
            continue
        for arm in ("module", "include"):
            trial(src, target, out, crate, arm, names)
        if (
            crate == "om-harness-model"
            and "unused import: `super" in (out / f"{crate}-module.log").read_text()
        ):
            trial(src, target, out, crate, "repair", names)


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--crates", nargs="+", choices=sorted(inventory()), default=sorted(inventory())
    )
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as work:
        src = Path(work) / "pin"
        target = Path(work) / "target"
        snapshot(src)
        target.mkdir()
        experiment(src, target, out, args.crates)
