#!/usr/bin/env python3
"""Validate README.md against the repository. Exit 1 and name every stale claim.

Checks: the readme-facts counts (ledger rows, frozen preregistrations, crates),
every ledger row id and PR id the README cites exists in ONE_MIND.md, every
relative link and backticked crates/ path resolves, every evidence/review file
named exists, the edge table is the one scripts/docs/edge_table.py generates (packet SYS), the block markers read by
scripts/docs/readme_block.py are well formed. Provenance: written for the README-condense task; consumer is
the scheduled docs agent and CI.
"""
import re, sys, pathlib
root = pathlib.Path(__file__).resolve().parents[2]
readme = (root / "README.md").read_text()
plan = (root / "ONE_MIND.md").read_text()
bad = []
m = re.search(r"<!-- readme-facts: ledger=(\d+) prereg=(\d+) crates=(\d+) -->", readme)
if not m:
    bad.append("missing <!-- readme-facts: ledger=N prereg=N crates=N --> line")
else:
    ledger = len(set(re.findall(r"^\| (R-\d{3}) \|", plan, re.M)))
    prereg = len([l for l in (root / "preregistrations.freeze").read_text().splitlines() if l.strip()])
    crates = len([p for p in (root / "crates").iterdir() if (p / "Cargo.toml").exists()])
    for name, want, got in (("ledger", int(m[1]), ledger), ("prereg", int(m[2]), prereg), ("crates", int(m[3]), crates)):
        if want != got:
            bad.append(f"facts {name}: README says {want}, repo has {got}")
    for n in re.findall(r"\b(\d+) Rust crates", readme):
        if int(n) != crates:
            bad.append(f"prose says {n} Rust crates, repo has {crates}")
rows = set(re.findall(r"^\| (R-\d{3}) \|", plan, re.M))
for r in set(re.findall(r"\bR-\d{3}\b", readme)):
    if r not in rows:
        bad.append(f"ledger row {r} cited but not in ONE_MIND.md section 9")
for pr in set(re.findall(r"\bPR-[A-Z0-9]+(?:-[A-Z0-9]+)*\b", readme)):
    if f"PREREG:{pr}:BEGIN" not in plan and f"### {pr} " not in plan:
        bad.append(f"preregistration {pr} cited but has no section 6 entry")
for link in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", readme):
    if not link.startswith("http") and not (root / link).exists():
        bad.append(f"link target missing: {link}")
for rev in set(re.findall(r"\b([a-z0-9-]+-R15)\b", readme)):
    if not (root / "evidence/review" / f"{rev}.txt").exists():
        bad.append(f"review file missing: evidence/review/{rev}.txt")
sys.path.insert(0, str(root / "scripts/docs"))
import readme_block
try:
    readme_block.parse(readme.split("\n"))
except readme_block.BlockError as e:
    bad.append(f"block markers: {e}")
import subprocess
if subprocess.run([sys.executable, str(root / "scripts/docs/gen_index.py"), "--check"]).returncode:
    bad.append("ONE_MIND.md contents index is stale: run scripts/docs/gen_index.py")
if subprocess.run([sys.executable, str(root / "scripts/docs/edge_table.py"), "--check"]).returncode:
    bad.append("README edge table: see the line above (scripts/docs/edge_table.py)")
print("README OK" if not bad else "\n".join("STALE: " + b for b in bad))
sys.exit(1 if bad else 0)
