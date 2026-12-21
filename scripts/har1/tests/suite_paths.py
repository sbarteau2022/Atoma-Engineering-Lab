"""Where the suite-dependent tests find the pinned suite (outside the
repository). Each is an environment variable; a missing one is an error that
names it, never a skip.

Provenance: written in this repository (2026-12-20) for the shared PR-HAR-1
adapter. No source is carried.

HAR1_SUITE           the unpacked bfcl-eval 2026.3.23 wheel (holds bfcl_eval/)
HAR1_SUITE_PYTHON    the set M interpreter (a venv made with --copies)
HAR1_SUITE_PYTHON_S  the set S checker's interpreter (default HAR1_SUITE_PYTHON)
"""
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


def get():
    missing = [k for k in ("HAR1_SUITE", "HAR1_SUITE_PYTHON") if not os.environ.get(k)]
    if missing:
        raise SystemExit(f"set {', '.join(missing)} (see scripts/har1/README.md); this test needs the pinned suite")
    import adapter

    return adapter.Suite(os.environ["HAR1_SUITE"], os.environ["HAR1_SUITE_PYTHON"],
                         os.environ.get("HAR1_SUITE_PYTHON_S"))
