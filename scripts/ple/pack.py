#!/usr/bin/env python3
"""Writes om-ple as a folder Google's PLE kit accepts as an entry (PLE-1).

    python3 scripts/ple/pack.py OUT [--model-api ID] [--model-base-url URL]

The kit takes a git repository whose root holds submission.yaml, serve.py,
harness.py and a LICENSE. This lab is not laid out that way, so an entry is a
packed copy: the files of crates/om-ple/entry at the root, and under them the
crates om-ple is built from, without their tests and examples: the test modules
inside their sources go too, for the kit takes the made-up keys that a test of
a secret filter holds for real ones. The lab's
Cargo.lock goes along, cut down to those crates; no version in it moves.

OUT must not exist or must hold only a .git (and artifacts/, which are kept).
--model-api and --model-base-url rewrite submission.yaml for a local run on an
openai-compatible endpoint. No key is read or written here.

Provenance: written in this repository (packet PLE-1, 2026-12-22).
"""

import argparse
import json
import runpy
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tomllib

LAB = pathlib.Path(__file__).resolve().parents[2]
ENTRY = LAB / "crates" / "om-ple" / "entry"
KEPT = {".git", "artifacts"}
INCLUDE = re.compile(r'\binclude(?:_str|_bytes)?!\(\s*"([^"]+)"\s*,?\s*\)')
# Tables of a crate manifest that name things a packed copy does not hold.
DEV_TABLE = re.compile(
    r"\[dev-dependencies(\..*)?\]|\[target\..*\.dev-dependencies(\..*)?\]"
    r"|\[\[(example|test|bench)\]\]"
)
# A test module as rustfmt leaves it: from its attribute to a brace at the margin.
TESTS = re.compile(r"^#\[cfg\(test\)\]\nmod \w+ \{\n.*?^\}\n", re.M | re.S)


def without_dev_tables(manifest):
    kept, dropping = [], False
    for line in manifest.splitlines(keepends=True):
        if line.startswith("["):
            dropping = DEV_TABLE.fullmatch(line.split("#")[0].strip()) is not None
        if not dropping:
            kept.append(line)
    return "".join(kept)


def path_crates(manifest):
    """The sibling crates a manifest names, optional ones included: cargo
    reads every manifest that is named, whether or not a feature needs it."""
    doc = tomllib.loads(manifest)
    tables = [doc.get("dependencies", {}), doc.get("build-dependencies", {})]
    for target in doc.get("target", {}).values():
        tables += [target.get("dependencies", {}), target.get("build-dependencies", {})]
    for table in tables:
        for dep in table.values():
            if isinstance(dep, dict) and "path" in dep:
                yield pathlib.PurePath(dep["path"]).name


def closure(root):
    manifests, todo = {}, [root]
    while todo:
        name = todo.pop()
        if name in manifests:
            continue
        text = (LAB / "crates" / name / "Cargo.toml").read_text(encoding="utf-8")
        manifests[name] = without_dev_tables(text)
        todo += path_crates(manifests[name])
    return dict(sorted(manifests.items()))


def compiled_in(crates):
    """The lab's files outside crates/ that a packed crate's source compiles in."""
    for name in crates:
        for source in sorted((LAB / "crates" / name / "src").rglob("*.rs")):
            for path in INCLUDE.findall(source.read_text(encoding="utf-8")):
                file = (source.parent / path).resolve()
                if file.is_relative_to(LAB) and not file.is_relative_to(LAB / "crates"):
                    yield file.relative_to(LAB)


def workspace_manifest(crates):
    text = (LAB / "Cargo.toml").read_text(encoding="utf-8")
    members = "members = [\n" + "".join(f'    "crates/{c}",\n' for c in crates) + "]"
    text, n = re.subn(r"members = \[.*?\n\]", members, text, count=1, flags=re.S)
    if n != 1:
        sys.exit("pack: the workspace Cargo.toml has no members list to rewrite")
    return text


def set_model(text, model_api, base_url):
    if model_api:
        text, n = re.subn(r"(?m)^model_api: .*$", lambda _: f"model_api: {model_api}", text)
        if n != 1:
            sys.exit("pack: submission.yaml has no single model_api line")
    if base_url:
        text = re.sub(
            r"(?m)^(model_api: .*)$", lambda m: f"{m[1]}\nmodel_base_url: {base_url}", text
        )
    return text


def versions(lock):
    return {
        (p["name"], p["version"], p.get("checksum"))
        for p in tomllib.loads(lock)["package"]
        if "source" in p
    }


def pack_scenarios(out):
    """Ship the solvers and synthetic input examples, excluding the test oracle."""
    source = LAB / "scripts" / "ple" / "scenarios"
    dest = out / "scripts" / "ple" / "scenarios"
    dest.mkdir(parents=True, exist_ok=True)
    for module in ("run", "bench", "quantity", "frame", "ground", "heat", "lateral",
                   "power", "tank", "vessel", "water"):
        shutil.copy2(source / f"{module}.py", dest)
    examples = runpy.run_path(str(source / "cases.py"))["templates"]()
    (dest / "examples.json").write_text(json.dumps(examples, sort_keys=True), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--model-api")
    ap.add_argument("--model-base-url")
    a = ap.parse_args()
    out = a.out.resolve()
    if out.is_relative_to(LAB):
        sys.exit("pack: OUT must be outside the lab; the entry is a repository of its own")
    if out.exists() and (extra := {p.name for p in out.iterdir()} - KEPT):
        sys.exit(f"pack: {out} already holds {', '.join(sorted(extra))}; empty it first")
    out.mkdir(parents=True, exist_ok=True)

    for f in ENTRY.iterdir():
        shutil.copy2(f, out / f.name)
    sub = out / "submission.yaml"
    sub.write_text(
        set_model(sub.read_text(encoding="utf-8"), a.model_api, a.model_base_url),
        encoding="utf-8",
    )
    shutil.copy2(LAB / "LICENSE", out / "LICENSE")

    pack_scenarios(out)
    crates = closure("om-ple")
    for name, manifest in crates.items():
        crate = LAB / "crates" / name
        ignore = shutil.ignore_patterns("target", "tests", "examples", "benches", "entry", "__pycache__")
        shutil.copytree(crate, out / "crates" / name, ignore=ignore)
        (out / "crates" / name / "Cargo.toml").write_text(manifest, encoding="utf-8")
        for source in (out / "crates" / name / "src").rglob("*.rs"):
            text = source.read_text(encoding="utf-8")
            source.write_text(TESTS.sub("", text), encoding="utf-8")
    shutil.copytree(LAB / "third_party", out / "third_party")
    for file in set(compiled_in(crates)):
        (out / file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(LAB / file, out / file)
    (out / "Cargo.toml").write_text(workspace_manifest(crates), encoding="utf-8")

    # Cargo itself cuts the lockfile down; what it leaves must be the lab's.
    lab_lock = (LAB / "Cargo.lock").read_text(encoding="utf-8")
    (out / "Cargo.lock").write_text(lab_lock, encoding="utf-8")
    subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--no-default-features"],
        cwd=out,
        stdout=subprocess.DEVNULL,
        check=True,
        env={**os.environ, "CARGO_NET_RETRY": "8", "CARGO_HTTP_MULTIPLEXING": "false"},
    )
    if moved := versions((out / "Cargo.lock").read_text(encoding="utf-8")) - versions(lab_lock):
        sys.exit(f"pack: cargo moved these packages off the lab's versions: {sorted(moved)}")
    (out / ".gitignore").write_text("target/\n__pycache__/\n", encoding="utf-8")
    print(f"packed {len(crates)} crates into {out}")


if __name__ == "__main__":
    main()
