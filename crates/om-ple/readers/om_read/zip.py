"""ZIP reader: every file an archive holds, by name and size, and whether each
can be taken out and opened by the reader of its own format.

An archive is handed in whole, and what scores is what is in it. So the
reading is broken when the archive cannot be opened, when a member's bytes do
not match its checksum, when a `.json` member is not JSON, and when the
reader of a member's format cannot open it. A member whose reader's library is not installed, one with no reader, and
one too large to take out are listed as not read: that says nothing of them.

Provenance: written in this repository (PLE finish gate, 2026-12-30). No
source file is carried.
"""

from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from .facts import Malformed, Reading, Unread

# The most that is taken out of one archive, and how many members are opened.
MOST_BYTES = 512 << 20
MOST_OPENED = 200
# The formats whose reader is run on a member: those the finish gate opens.
OPENED = {".csv", ".docx", ".dxf", ".fcstd", ".ifc", ".pdf", ".pptx", ".xlsm", ".xlsx"}


def read(path: Path, reading: Reading, render_dir: Path | None) -> None:
    from . import read as read_one

    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise Malformed(f"not a ZIP archive: {exc}") from exc
    with archive:
        members = [m for m in archive.infolist() if not m.is_dir()]
        if not members:
            raise Malformed("the archive holds no file")
        for m in members:
            reading.lines.append({"place": {"member": m.filename}, "text": f"{m.file_size} bytes"})
        faults: list[str] = []
        taken = opened = 0
        with tempfile.TemporaryDirectory() as tmp:
            for n, m in enumerate(members):
                where = {"member": m.filename}
                suffix = PurePosixPath(m.filename).suffix.lower()
                if m.flag_bits & 0x1:
                    faults.append(f"{m.filename}: it is encrypted")
                    continue
                taken += m.file_size
                if taken > MOST_BYTES:
                    reading.unread.append(Unread(where, "not taken out: the archive holds more than 512 MiB"))
                    continue
                try:
                    data = archive.read(m)
                except (zipfile.BadZipFile, OSError, EOFError, RuntimeError, NotImplementedError, ValueError) as exc:
                    faults.append(f"{m.filename}: it cannot be taken out ({exc})")
                    continue
                if suffix == ".json":
                    try:
                        json.loads(data.decode("utf-8-sig"))
                    except ValueError as exc:
                        faults.append(f"{m.filename}: it is not JSON ({exc})")
                    continue
                # An empty member goes to its reader too, as an empty file handed in
                # alone would: an empty .csv stands, an empty .xlsx or .ifc is broken.
                if suffix not in OPENED:
                    continue
                if opened >= MOST_OPENED:
                    reading.unread.append(Unread(where, "not opened: more than 200 files"))
                    continue
                opened += 1
                # Under a name of this reader's own: a member's name is the archive's.
                out = Path(tmp) / f"{n}{suffix}"
                out.write_bytes(data)
                try:
                    inner = read_one(out)
                except ImportError as exc:
                    reading.unread.append(Unread(where, f"not opened: {exc}"))
                    continue
                finally:
                    out.unlink(missing_ok=True)
                if inner.broken:
                    faults.append(f"{m.filename}: {inner.broken}")
        if faults:
            more = f" (and {len(faults) - 5} more)" if len(faults) > 5 else ""
            raise Malformed(f"{len(faults)} of its {len(members)} files cannot be used: " + "; ".join(faults[:5]) + more)
