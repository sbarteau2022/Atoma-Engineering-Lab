"""The code graph of a few files: what each defines, calls, imports, reads and
writes, and which of those links are proven.

Provenance: written in this repository (packet BRIGADE-PLE, 2026-12-28); standard library
only. Run by `crate::code` in the task container as
    python3 -I -c THIS FOLDER ASKED PATH...
FOLDER stands before every path and is left out of what is shown. ASKED is
empty for the whole graph, or a word: then only what has it in its name, with
what calls it and what it calls. Nothing it reads is run.

A call is `proven` when the name it uses is bound, in that file, to one
definition that was read (its own, or one it imports from a file that was
read), and nothing in the file binds the name again; `self.name` is taken to
be the class's own method. Every other call is shown by the name that is
written, as `by name`.
"""

import ast
import os
import sys

MOST_FILES = 200
MOST_BYTES = 1_000_000
OPENERS = {"open", "read_csv", "read_excel", "load_workbook", "loadtxt", "genfromtxt", "Path"}
WRITERS = {"savefig", "to_csv", "to_excel", "save", "savetxt", "write_text", "write_bytes"}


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
        self.bound = {}  # top-level name -> how often it is bound
        self.calls = []  # (caller, name as written, line)
        self.touches = []  # (caller, "reads"/"writes", literal path, line)
        self.walk(tree.body, "", True)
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

    def walk(self, body, within, top):
        for node in body:
            self.visit(node, within)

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
                self.imports[a.asname or a.name.split(".")[0]] = (a.name if a.asname else a.name.split(".")[0], None, within)
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                self.imports[a.asname or a.name] = ("." * node.level + (node.module or ""), a.name, within)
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
        words = [a for a in list(node.args) + [k.value for k in node.keywords]]
        texts = [a.value for a in words if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        if not texts:
            return
        if last in WRITERS:
            self.touches.append((within, "writes", texts[0], node.lineno))
        elif last in OPENERS:
            first = node.args[0] if node.args else None
            if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
                return
            mode = next((t for t in texts[1:] if set(t) <= set("rwaxbt+")), "r")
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


def module_file(read, here, module):
    """The read file that `module` names when imported from `here`."""
    level = len(module) - len(module.lstrip("."))
    parts = [p for p in module.lstrip(".").split(".") if p]
    folder = os.path.dirname(here)
    for _ in range(level - 1):
        folder = os.path.dirname(folder)
    base = os.path.join(folder, *parts)
    for at in (base + ".py", os.path.join(base, "__init__.py")):
        if at in read:
            return at
    return None


def resolve(read, file, within, name):
    """The definition a call reaches, as (path, qualified name), if proven."""
    head, _, rest = name.partition(".")
    if head == "self" and rest and "." not in rest and "." in within:
        target = within.rsplit(".", 1)[0] + "." + rest
        return (file.path, target) if target in file.defs else None
    if file.bound.get(head, 0) != 1:
        return None
    if head in file.defs:
        target = name if name in file.defs else (head if not rest else None)
        return (file.path, target) if target else None
    if head in file.imports:
        module, what, owner = file.imports[head]
        # A function-local import is not a module binding. Keep possible
        # closure and class lookups by name until scope resolution proves them.
        if owner and owner != within:
            return None
        if what is None:
            at, target = module_file(read, file.path, module), rest
        else:
            at, target = module_file(read, file.path, module), ".".join(filter(None, [what, rest]))
            inner = module_file(read, file.path, module + ("" if module.endswith(".") else ".") + what)
            if inner and rest:
                at, target = inner, rest
        if at and target in read[at].defs and read[at].bound.get(target.split(".")[0], 0) == 1:
            return at, target
    return None


def main():
    folder, asked, paths = sys.argv[1], sys.argv[2], sys.argv[3:]
    found, notes = files(folder, paths)
    read, other = {}, {}
    for path in found:
        shown = path[len(folder):]
        if not path.endswith(".py"):
            kind = os.path.splitext(path)[1] or "no ending"
            if kind in (".c", ".h", ".cpp", ".f90", ".f", ".m", ".js", ".ts", ".rs", ".go", ".java", ".jl", ".r", ".R", ".sh", ".ipynb", ".lsp"):
                other[kind] = other.get(kind, []) + [shown]
            continue
        try:
            if os.path.getsize(path) > MOST_BYTES:
                raise ValueError(f"over {MOST_BYTES} bytes")
            with open(path, "rb") as f:
                read[path] = File(path, ast.parse(f.read()))
        except (SyntaxError, ValueError, OSError, RecursionError) as e:
            notes.append(f"{shown} was not read: {e}")
    reached = {}
    links = {}
    for path, file in read.items():
        for within, name, line in file.calls:
            to = resolve(read, file, within, name)
            links.setdefault((path, within), []).append((name, line, to))
            if to:
                reached.setdefault(to, set()).add((path, within, line))

    def place(path, name, line=None):
        return f"{path[len(folder):]}{':' + name if name else ''}{'@' + str(line) if line else ''}"

    for path, file in sorted(read.items()):
        lines = []
        for name, (kind, node) in sorted(file.defs.items(), key=lambda d: d[1][1].lineno):
            if asked and asked not in name:
                continue
            lines.append(f"  {kind} {name}{signature(node)} lines {node.lineno}-{node.end_lineno}")
            calls = links.get((path, name), [])
            proven = sorted({place(*to) for _, _, to in calls if to})
            guessed = sorted({n for n, _, to in calls if not to})
            if proven:
                lines.append(f"    calls, proven: {', '.join(proven)}")
            if guessed:
                lines.append(f"    calls, by name: {', '.join(guessed)}")
            by = sorted(place(p, w, n) for p, w, n in reached.get((path, name), ()))
            if by:
                lines.append(f"    called, proven: {', '.join(by)}")
        touches = [t for t in file.touches if not asked or asked in t[0] or asked in t[2]]
        for within, how, what, line in touches:
            lines.append(f"  {how} {what!r} at line {line}{' in ' + within if within else ''}")
        if not asked:
            top = links.get((path, ""), [])
            called = sorted({place(*to) if to else n for n, _, to in top})
            if called:
                lines.append(f"  when run, calls: {', '.join(called)}")
            local = {m for m, _, _ in file.imports.values()}
            if local:
                named = [f"{m} (={module_file(read, path, m)[len(folder):]})" if module_file(read, path, m) else m for m in sorted(local)]
                lines.append(f"  imports: {', '.join(named)}")
        if lines or not asked:
            print("\n".join([f"file {path[len(folder):]}"] + lines))
    if not asked:
        for kind, names in sorted(other.items()):
            print(f"not graphed, no reader for {kind}: {', '.join(names)}")
        for note in notes:
            print(f"note: {note}")


main()
