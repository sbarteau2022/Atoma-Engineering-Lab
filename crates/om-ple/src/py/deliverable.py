"""Bounded, read-only delivery inspection in the task container.

Provenance: written in this repository for om-ple, 2026-12-30.
"""
import hashlib
import io
import json
import math
import struct
import os
from pathlib import Path
import stat
import sys
import xml.etree.ElementTree as ET
import zipfile
import zlib


class Limit(Exception):
    pass


def invalid(s):
    raise ValueError(s)


def distinct(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        invalid("duplicate JSON key")
    return d


def cad(ext, data):
    if ext in (".step", ".stp"):
        # Part 21 transport only. Topology needs a kernel in the task world.
        text = data.strip().upper()
        if not (text.startswith(b"ISO-10303-21;") and text.endswith(b"END-ISO-10303-21;")
                and b"HEADER;" in text and b"DATA" in text and text.count(b"ENDSEC;") >= 2):
            raise ValueError("incomplete STEP exchange file")
    elif ext == ".stl":
        count = int.from_bytes(data[80:84], "little")
        if len(data) == 84 + count * 50 and count:
            for facet in struct.iter_unpack("<12fH", memoryview(data)[84:]):
                if not all(map(math.isfinite, facet[:12])):
                    invalid("nonfinite STL coordinates")
        elif data.lstrip().lower().startswith(b"solid") and b"endsolid" in data[-1024:].lower():
            if b"endfacet" not in data.lower():
                invalid("empty ASCII STL")
        else:
            invalid("invalid STL facet count or truncated file")


class Check:
    def __init__(self):
        self.entries = 4096
        self.digest = "-"
        self.results = {}
        self.remaining = 128 << 20

    def reserve(self, size):
        self.entries -= 1
        self.remaining -= size
        if self.entries < 0 or self.remaining < 0 or size > 48 << 20:
            raise Limit("inspection budget reached")

    def verify(self, name, data, depth):
        ext = Path(name).suffix.lower()
        cad(ext, data)
        office = {".docx": "word/document.xml", ".xlsx": "xl/workbook.xml",
                  ".xlsm": "xl/workbook.xml", ".pptx": "ppt/presentation.xml"}
        if ext == ".zip" or ext in office:
            if depth > 3:
                raise Limit("archive nesting exceeds inspection budget")
            return self.archive(data, office.get(ext), depth)
        if ext in (".json", ".jsonl", ".py"):
            if len(data) > 8 << 20:
                raise Limit("text too large for syntax check")
            if ext == ".py":
                compile(data, name, "exec")
            else:
                for line in ([data] if ext == ".json" else data.splitlines()):
                    if line.strip() or ext == ".json":
                        json.loads(line, parse_constant=invalid, object_pairs_hook=distinct)
        if ext == ".pdf" and (not data.startswith(b"%PDF-") or b"%%EOF" not in data[-1024:]):
            invalid("incomplete PDF")
        return set()

    def archive(self, data, main, depth):
        names, useful = set(), set()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for member in z.infolist():
                self.reserve(member.file_size)
                name = member.filename
                if (name in names or member.orig_filename != name or "\\" in name
                        or any(x in ("", ".", "..") for x in name.rstrip("/").split("/"))
                        or stat.S_ISLNK(member.external_attr >> 16)):
                    invalid("ambiguous archive member " + name)
                names.add(name)
                if member.is_dir():
                    continue
                if member.flag_bits & 1:
                    invalid("encrypted member " + name)
                # Read to EOF so zipfile checks each member's CRC. Never extract.
                raw = z.read(member)
                if len(raw) != member.file_size:
                    invalid("short member " + name)
                if depth == 0 and name.lower().endswith(".json"):
                    self.results[name] = raw
                if raw:
                    useful.add(name)
                if main and name in ("[Content_Types].xml", main):
                    ET.fromstring(raw)
                try:
                    self.verify(name, raw, depth + 1)
                except ValueError as exc:
                    invalid(f"{name}: {exc}")
        if not useful:
            invalid("no nonempty files")
        if main and not {main, "[Content_Types].xml"} <= useful:
            invalid("missing Office document parts")
        return useful

    def inspect(self, path):
        if path.is_symlink():
            invalid("linked output")
        if not path.exists():
            raise FileNotFoundError(path)
        if path.is_dir():
            names = set()
            def stop(e):
                raise e
            for root, dirs, files in os.walk(path, onerror=stop):
                for name in dirs + files:
                    file = Path(root) / name
                    info = file.lstat()
                    self.reserve(0 if stat.S_ISDIR(info.st_mode) else info.st_size)
                    if stat.S_ISDIR(info.st_mode):
                        continue
                    if not stat.S_ISREG(info.st_mode):
                        invalid("nonregular output " + name)
                    if info.st_size:
                        self.verify(name, file.read_bytes(), 0)
                        names.add(file.relative_to(path).as_posix())
            if not names:
                invalid("no nonempty files")
            return "directory", names
        if not path.is_file():
            raise Limit("not a regular file")
        self.reserve(path.stat().st_size)
        data = path.read_bytes()
        self.digest = hashlib.sha256(data).hexdigest()
        if not data:
            invalid("empty file")
        return self.digest, self.verify(path.name, data, 0)


def main():
    mode, path = sys.argv[1], Path(sys.argv[2])
    check = Check()
    try:
        digest, names = check.inspect(path)
        for need in sys.argv[3:]:
            if need not in names and not (need.endswith("/") and any(n.startswith(need) for n in names)):
                invalid("missing or empty required member " + need)
        if mode == "results":
            # Preserve the original decimal literals for the rational comparator.
            print("{" + ",".join(json.dumps(k) + ":" + check.results[k].decode("utf-8-sig")
                                  for k in sys.argv[3:]) + "}")
        else:
            print("ok", digest)
    except FileNotFoundError:
        print("unknown file changed during inspection" if path.exists() else "missing")
    except (ValueError, SyntaxError, zipfile.BadZipFile, ET.ParseError, EOFError, zlib.error) as exc:
        print("broken", check.digest, str(exc)[:300])
    except Exception as exc:
        print("unknown", type(exc).__name__, str(exc)[:200])


if __name__ == "__main__":
    main()
