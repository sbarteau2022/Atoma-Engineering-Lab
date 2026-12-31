"""The code graph of a few files: what each defines, calls, imports, reads and
writes, and where literal paths occur.

Provenance: written in this repository (packet BRIGADE-PLE, 2026-12-28); standard library
only. Called by crate::code with the workspace root, known revisions and paths.
The Rust side owns cross-file resolution, reverse edges and presentation.
Read Python as data only. A digest covers exactly the bytes passed to ast.parse.
"""

import base64
import hashlib
import json
import stat
import zlib
import ast
import os
import sys

MOST_FILES = 200
MOST_BYTES = 1_000_000
OPENERS = {"open", "read_csv", "read_excel", "load_workbook", "loadtxt", "genfromtxt", "Path"}
WRITERS = {"savefig", "to_csv", "to_excel", "save", "savetxt"}


def files(folder, paths):
    """The code files at or under `paths`, sorted, and what was left out."""
    seen, out = [], []
    for path in paths:
        at = folder + path
        if os.path.isdir(at):
            for base, dirs, names in os.walk(at):
                dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in ("node_modules", "__pycache__", "venv"))
                seen += [os.path.join(base, n) for n in sorted(names)]
        elif os.path.isfile(at):
            seen.append(at)
    seen = sorted(set(seen))
    if len(seen) > MOST_FILES:
        out.append(f"{len(seen) - MOST_FILES} files past the first {MOST_FILES} are not graphed")
    return seen[:MOST_FILES], out


def dotted(node):
    """`a.b.c` as written, or None for anything else."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return ".".join([node.id] + parts[::-1])
    return None


class File:
    def __init__(self, path, tree):
        self.path = path
        self.defs = {}  # qualified name -> (kind, node)
        self.imports = {}  # local name -> (module, name or None, lexical owner)
        self.bound = {}  # conservative binding counts across all scopes
        self.calls = []  # (caller, name as written, line)
        self.touches = []  # (caller, "reads"/"writes", literal path, line)
        for node in tree.body:
            self.visit(node, "")
        for node in ast.walk(tree):
            names = []
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names = [node.name]
            elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                names = [node.id]
            elif isinstance(node, ast.arg):
                names = [node.arg]
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [(a.asname or a.name.split(".")[0]) for a in node.names]
            for name in names:
                self.bound[name] = self.bound.get(name, 0) + 1

    def visit(self, node, within):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = f"{within}.{node.name}" if within else node.name
            kind = "class" if isinstance(node, ast.ClassDef) else "def"
            self.defs[name] = (kind, node)
            for inner in node.decorator_list:
                self.visit(inner, within)
            for inner in node.body:
                self.visit(inner, name)
            return
        if isinstance(node, ast.Import):
            for a in node.names:
                self.imports[a.asname or a.name.split(".")[0]] = (a.name if a.asname else a.name.split(".")[0], None, within, node.lineno)
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                self.imports[a.asname or a.name] = ("." * node.level + (node.module or ""), a.name, within, node.lineno)
        elif isinstance(node, ast.Call):
            name = dotted(node.func)
            if name is None and isinstance(node.func, ast.Attribute):
                name = "?." + node.func.attr
            if name:
                self.calls.append((within, name, node.lineno))
                self.touch(node, name.split(".")[-1], within)
        for inner in ast.iter_child_nodes(node):
            self.visit(inner, within)

    def touch(self, node, last, within):
        if last in ("read_text", "read_bytes", "write_text", "write_bytes"):
            obj = node.func.value if isinstance(node.func, ast.Attribute) else None
            if isinstance(obj, ast.Call) and dotted(obj.func) in ("Path", "pathlib.Path") and len(obj.args) == 1:
                path = obj.args[0]
                if isinstance(path, ast.Constant) and isinstance(path.value, str):
                    self.touches.append((within, "reads" if last.startswith("read") else "writes", path.value, node.lineno))
        elif last in WRITERS:
            path = node.args[0] if node.args else next((k.value for k in node.keywords
                    if k.arg in ("path_or_buf", "excel_writer", "fname", "fp")), None)
            if isinstance(path, ast.Constant) and isinstance(path.value, str):
                self.touches.append((within, "writes", path.value, node.lineno))
        elif last in OPENERS:
            if last == "open" and isinstance(node.func, ast.Attribute) and dotted(node.func) not in ("io.open", "builtins.open"):
                # A bound Path.open takes a mode, not a filename.
                return
            first = node.args[0] if node.args else None
            if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
                return
            mode_arg = node.args[1] if len(node.args) > 1 else next((k.value for k in node.keywords if k.arg == "mode"), None)
            mode = mode_arg.value if last == "open" and isinstance(mode_arg, ast.Constant) and isinstance(mode_arg.value, str) else "r"
            if "+" in mode:
                self.touches.append((within, "reads", first.value, node.lineno))
            how = "writes" if set(mode) & set("wax+") else "reads"
            self.touches.append((within, "names" if last == "Path" else how, first.value, node.lineno))


def signature(node):
    if isinstance(node, ast.ClassDef):
        return "(" + ", ".join(filter(None, map(dotted, node.bases))) + ")"
    a = node.args
    names = [p.arg for p in a.posonlyargs + a.args]
    names += ["*" + a.vararg.arg] if a.vararg else (["*"] if a.kwonlyargs else [])
    names += [p.arg for p in a.kwonlyargs] + (["**" + a.kwarg.arg] if a.kwarg else [])
    return "(" + ", ".join(names) + ")"


def lower(path, data):
    file = File(path, ast.parse(data))
    return dict(defs={name: [kind, signature(node), node.lineno, node.end_lineno]
                      for name, (kind, node) in file.defs.items()},
                imports=file.imports, calls=file.calls, touches=file.touches,
                ambiguous=sorted(name for name, count in file.bound.items() if count > 1))


def snapshot(path, known):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as source:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("not a regular file")
        data = source.read(MOST_BYTES + 1)
    if len(data) > MOST_BYTES:
        raise ValueError(f"over {MOST_BYTES} bytes")
    revision = hashlib.sha256(os.fsencode(path) + b"\0" + data).hexdigest()
    if revision in known:
        return revision, None, known[revision]
    facts = json.dumps(lower(path, data), separators=(",", ":"))
    return revision, facts, len(facts)


def main():
    folder, known, paths = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3:]
    budget = int(paths.pop(0)) - 1  # final newline
    found, notes = files(folder, paths)
    other, rows = {}, []
    remaining = 4 * 1024 * 1024
    for path in found:
        shown = path[len(folder):]
        if not path.endswith(".py"):
            kind = os.path.splitext(path)[1] or "no ending"
            if kind in (".c", ".h", ".cpp", ".f90", ".f", ".m", ".js", ".ts", ".rs", ".go", ".java", ".jl", ".r", ".R", ".sh", ".ipynb", ".lsp"):
                other.setdefault(kind, []).append(shown)
            continue
        try:
            revision, facts, size = snapshot(path, known)
            if size > remaining:
                raise ValueError("code graph exceeds 4 MiB")
            remaining -= size
            header = json.dumps([shown, revision, size])[:-1]
            rows.append(header + "," + (facts or "null") + "]")
        except (SyntaxError, ValueError, OSError, RecursionError, OverflowError) as e:
            notes.append(f"{shown} was not read: {e}")
    notices = [f"not graphed, no reader for {kind}: {', '.join(names)}" for kind, names in sorted(other.items())]
    notices.extend(f"note: {note}" for note in notes)

    def encode(count):
        warnings = notices
        if count < len(rows):
            warnings = [f"note: partial code graph, {len(rows) - count} files omitted by response limit"] + notices
        payload = "[" + json.dumps(warnings) + ",[" + ",".join(rows[:count]) + "]]"
        return base64.b64encode(zlib.compress(payload.encode("ascii"), 1))

    # Send complete rows only. On refresh, known rows shrink to revision
    # references so more files can fit without caching a partial source.
    wire = encode(len(rows))
    if len(wire) > budget:
        # Keep cached rows and small files ahead of a single huge module.
        rows.sort(key=len)
        low, high = 0, len(rows)
        wire = encode(0)
        while low + 1 < high:
            mid = (low + high) // 2
            candidate = encode(mid)
            if len(candidate) <= budget:
                low, wire = mid, candidate
            else:
                high = mid
    print(wire.decode("ascii"))


main()
