"""Trusted scenario solver for engineering_verify. No task modules are imported.
Provenance: written here for the PLE entry.
"""
import json
from pathlib import Path
import sys


def check(path: Path) -> str:
    root = Path(__file__).resolve()
    solvers = root.parents[1] / "scenarios"
    if not solvers.is_dir():
        solvers = root.parents[4] / "scripts" / "ple" / "scenarios"
    if not (solvers / "run.py").is_file():
        raise ValueError("scenario solver not installed")
    sys.path.insert(0, str(solvers))
    from run import assess

    data = path.read_bytes()
    if len(data) > 2 << 20:
        raise ValueError("case over 2 MiB")
    obj = json.loads(data)
    if isinstance(obj, dict) and set(obj) == {"example"}:
        packed = solvers / "examples.json"
        if packed.is_file():
            examples = json.loads(packed.read_text())
        else:
            from cases import templates
            examples = templates()
        case = examples.get(obj["example"])
        if not case:
            raise ValueError(f"choose a scenario from {sorted(examples)}")
        return ("Synthetic format example only. Some examples deliberately fail. Replace all "
                "values, sources, assumptions, limits and independent estimates before use.\n"
                + json.dumps(case, allow_nan=False))
    report = assess(data, seconds=35)
    report.pop("seconds")
    checks = report["checks"]
    # Preserve overall status and all failure codes even if details are clipped.
    checks.sort(key=lambda row: row["status"] == "pass")
    report["omitted_checks"] = max(0, len(checks) - 48)
    report["checks"] = checks[:48]
    return json.dumps(report, allow_nan=False)
