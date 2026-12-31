"""om_read: document readers for the PLE harness. Every reader returns the same
shape: facts (value, unit, document, revision, place, exact source text),
every line of prose with its place, and an explicit list of what could not
be read. See facts.py.

Provenance: written in this repository (PLE readers, 2026-12-25).
"""

from __future__ import annotations

from pathlib import Path

from .facts import Malformed, Reading, Unread, sha256_of

FORMATS = {
    ".pdf": "pdf", ".xlsx": "xlsx", ".xlsm": "xlsx", ".docx": "docx", ".dxf": "dxf",
    ".csv": "csv", ".eml": "eml", ".ifc": "ifc", ".md": "md", ".markdown": "md", ".txt": "md",
    ".zip": "zip", ".pptx": "pptx", ".fcstd": "fcstd",
}


def read(path: str | Path, render_dir: str | Path | None = None) -> Reading:
    """Reads one file. An unsupported or unreadable file is never returned as
    empty: the reason is in `unread`, and in `broken` when its reader could not
    open it. A reader whose library is not installed raises: that says nothing
    of the file."""
    path = Path(path)
    fmt = FORMATS.get(path.suffix.lower())
    reading = Reading(document=str(path), format=fmt or path.suffix.lower().lstrip("."), sha256=sha256_of(path))
    if fmt is None:
        reading.unread.append(Unread({"document": True}, f"no reader for {path.suffix or 'files without an extension'}"))
        return reading
    module = __import__(f"{__name__}.{ {'csv': 'csvr'}.get(fmt, fmt) }", fromlist=["read"])
    rd = Path(render_dir) if render_dir is not None else None
    try:
        module.read(path, reading, rd)
    except ImportError:
        raise
    except Malformed as exc:
        reading.fail(f"malformed: {exc}")
    except Exception as exc:  # fail loud, but inside the reading: the caller sees why
        reading.fail(f"reader failed: {type(exc).__name__}: {exc}")
    return reading
