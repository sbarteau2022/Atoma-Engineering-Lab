"""Adversarial controls on copies of a trusted CAD rehearsal record.
Provenance: written here for om-ple, 2026-12-30.
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

observe = Path(__file__).resolve().parents[1] / "observe.py"
record, binaries = map(Path, sys.argv[1:])
results = {}
for name in ("handed/design.zip","0/times.log","receipts/receipt.json","receipts/SITREP.md"):
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "copy"
        shutil.copytree(record,copy)
        target = copy / name
        if name == "0/times.log":
            target.unlink()
        else:
            target.write_bytes(target.read_bytes()+b" ")
        p = subprocess.run([sys.executable, "-I", "-B", observe, copy, copy/"handed",
                            "--bin", binaries], capture_output=True, text=True)
        result = json.loads(p.stdout)
        if p.returncode != 1 or result["status"] == "pass":
            raise SystemExit(f"Observation accepted a damaged record: {name}")
        results[name] = result["status"]
print(json.dumps(results,indent=2))
