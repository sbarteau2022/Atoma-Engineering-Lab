# Provenance: written in this repository for packet U-1 (PR-VERIFY-M-1), 2026-12-16.
# Consumers: scripts/bench/verify_m_sitting.sh, scripts/bench/tests/test_verify_m_read.sh.
"""The reader of PR-VERIFY-M-1 (ONE_MIND.md §6). Every property is derived here, from the ids, digests and logits
the runner wrote; the runner prints no verdict.

    python3 -I scripts/bench/verify_m_read.py gate <records> <logits> <PR-MLX-3 case file> <R-034 logits> <its SHA256SUMS>
    python3 -I scripts/bench/verify_m_read.py dev  <records> <logits> <development file>

<records> holds 8bit-A.txt, 8bit-B.txt, 4bit-A.txt and 4bit-B.txt (the form is at the head of
sandbox/mlx-executor/parity/src/verify_m.rs), <logits> the files they name under <label>/<run>/. `gate` needs all
four; `dev` reads those there are, has no property 0, and registers nothing.

Exit 0 when some width passes, 1 when none does or property 0 fails, 2 when the files are not a whole run: a missing,
repeated or unexpected line or file, or a file that is not the one recorded.
"""
import array
import hashlib
import os
import sys

DIGESTS = {"8bit": "7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93",
           "4bit": "b4e3f20b0fa40db5736291506428343ad0c1ea2fb9a376472a8c6ef4d547e469"}
CASES_SHA = "ca8c13dfc811e56450ef5043e36aaaf6daceb88e76204c7a62a786d7b9ceb864"
WIDTHS, STEPS, VOCAB, PAGE = (2, 4, 8, 16), 32, 248320, 64
ROW = 4 * VOCAB
HEAD = ("checkpoint_label run weights_digest commit cases_sha256 vocab arch attn_read ignored_prefixes page_tokens "
        "first_step_tokens").split()


def refuse(why):
    print("refused: " + why)
    raise SystemExit(2)


def blob(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError as e:
        refuse(str(e))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def argmax(row):
    v = array.array("f")
    v.frombytes(row)
    if sys.byteorder != "little":
        v.byteswap()
    m = max(v)
    if any(x != x for x in v):
        refuse("a logit is not a number")
    return v.index(m)


def read_cases(path, mode):
    data = blob(path)
    if mode == "gate" and sha(data) != CASES_SHA:
        refuse("%s is not the case file PR-VERIFY-M-1 names" % path)
    lines = data.decode().splitlines()
    if mode == "dev" and lines[0] != "PR-VERIFY-M-1 development cases":
        refuse("%s is not a development file" % path)
    lengths, name = {}, None
    for line in lines[1:]:
        w = line.split()
        if w[:1] == ["case"]:
            name = w[1]
        elif w[:1] == ["ids"]:
            if name in lengths or int(w[1]) != len(w) - 2:
                refuse("%s: case %s" % (path, name))
            lengths[name] = int(w[1])
    return sha(data), lengths


def cells(lengths, mode):
    """(case, s, M) of every cell, as the block lists them."""
    late = "held-a" if mode == "gate" else "dev-late"
    if lengths.get(late) != 34:
        refuse("no text %s of 34 ids" % late)
    return [(c, 0, m) for c in lengths for m in WIDTHS] + [(late, 31 - m, m) for m in WIDTHS]


def arms(m):
    return ["full"] + [str(k) for k in range(m - 1)]


def fields(words, names, where):
    """`key value key value ...` after a line's own words."""
    if words[::2] != names.split() or len(words) != 2 * len(names.split()):
        refuse("%s: a line has another form" % where)
    return dict(zip(words[::2], words[1::2]))


def ids_of(text):
    return [] if text == "-" else [int(x) for x in text.split(",")]


class Run:
    """One record, checked for being whole, and the logits it names."""

    def __init__(self, path, logits, mode, label, run, cases_sha, lengths):
        self.name, self.dir = "%s-%s" % (label, run), logits
        lines = blob(path).decode().splitlines()
        self.lines = lines
        if lines[0] != "PR-VERIFY-M-1 " + ("run" if mode == "gate" else "development"):
            refuse("%s is not a record of this mode" % path)
        self.head = {}
        for key, line in zip(HEAD, lines[1:]):
            if line.split(" ")[0] != key:
                refuse("%s: no %s line where it belongs" % (path, key))
            self.head[key] = line[len(key) + 1:]
        h = self.head
        want = {"checkpoint_label": label, "run": run, "weights_digest": DIGESTS[label], "cases_sha256": cases_sha,
                "vocab": str(VOCAB), "attn_read": "paged-decode", "page_tokens": str(PAGE),
                "first_step_tokens": str(min(PAGE, next(iter(lengths.values()))))}
        for key, value in want.items():
            if h[key] != value:
                refuse("%s: %s is %s, not %s" % (path, key, h[key], value))
        self.texts, self.answer, self.pre, self.solo, self.verify, self.files = {}, {}, {}, {}, {}, {}
        self.overlap = None

        def put(table, key, value):
            if key in table:
                refuse("%s: %s is there twice" % (path, key))
            table[key] = value

        for line in lines[1 + len(HEAD):-1]:
            w = line.split(" ")
            if w[0] == "text" and len(w) == 3:
                put(self.texts, w[1], int(w[2]))
            elif w[0] == "kernel_answer" and len(w) == 3:
                put(self.answer, w[1], w[2])
            elif w[0] == "prefill":
                put(self.pre, (w[1], w[2]), fields(w[3:], "pieces id K R", path))
            elif w[0] == "solo":
                put(self.solo, (w[1], w[2], int(w[3])), fields(w[4:], "id K R", path))
            elif w[0] == "verify":
                put(self.verify, (w[1], w[2], int(w[3]), int(w[4]), w[5]),
                    fields(w[6:], "accepted ids K R tail then", path))
            elif w[0] == "logits" and len(w) == 4:
                put(self.files, w[1], (int(w[2]), w[3]))
            elif w[0] == "overlap" and self.overlap is None:
                self.overlap = line
            else:
                refuse("%s: a line it should not hold (%s)" % (path, line[:80]))
        self.whole(path, lengths, mode)

    def whole(self, path, lengths, mode):
        modes = ("logits", "served")
        grid = [(c, s, m, k) for c, s, m in cells(lengths, mode) for k in arms(m)]
        files = {"%s.solo.f32" % c: STEPS + 1 for c in lengths}
        for c, s, m, k in grid:
            files[self.file(c, s, m, k)] = m + 1 if k == "full" else m - int(k) - 1
        same = [("texts", list(self.texts.items()), list(lengths.items())), ("kernel answers", set(self.answer), set(modes)),
                ("prefills", set(self.pre), {(a, c) for a in modes for c in lengths}),
                ("single steps", set(self.solo), {(a, c, i) for a in modes for c in lengths for i in range(STEPS)}),
                ("verify passes", set(self.verify), {(a,) + g for a in modes for g in grid}),
                ("logits files", {f: n for f, (n, _) in self.files.items()}, files),
                ("files on disk", {f for f in os.listdir(self.dir) if f.endswith(".f32")}, set(files))]
        for what, got, want in same:
            if got != want:
                odd = sorted(map(str, set(got) ^ set(want)))[:3]
                refuse("%s: the %s are not the gate's (%s)" % (path, what, ", ".join(odd) or "order or row count"))
        if self.lines[-1] != "end %d" % len(self.verify) or self.overlap is None:
            refuse("%s has no end line for its %d passes, or no overlap line" % (path, len(self.verify)))
        for (_, c), p in self.pre.items():
            n = lengths[c]
            if ids_of(p["pieces"]) != [PAGE] * ((n - 1) // PAGE) + [(n - 1) % PAGE + 1]:
                refuse("%s: %s was not fed as the server feeds it" % (path, c))

    @staticmethod
    def file(c, s, m, k):
        return "%s.s%d.M%d.%s.f32" % (c, s, m, k if k == "full" else "k" + k)

    def rows(self, name):
        n, want = self.files[name]
        data = blob(os.path.join(self.dir, name))
        if len(data) != n * ROW or sha(data) != want:
            refuse("%s/%s is not the file the record names" % (self.dir, name))
        return [data[i * ROW:(i + 1) * ROW] for i in range(n)]


def judge(run, lengths, mode, bad):
    """Properties 1 to 3 of one run. bad(width or None for all, property, what)."""
    for c in lengths:
        rows = run.rows("%s.solo.f32" % c)
        chosen = [int(run.pre["logits", c]["id"])] + [int(run.solo["logits", c, i]["id"]) for i in range(STEPS)]
        for i, row in enumerate(rows):
            if argmax(row) != chosen[i]:
                bad(None, 1, "%s: solo row %d's highest logit is not the id the engine gave" % (c, i))
        for key in ("id", "K", "R"):
            if run.pre["served", c][key] != run.pre["logits", c][key]:
                bad(None, 3, "%s: the prefill's %s differs as served" % (c, key))
            for i in range(STEPS):
                if run.solo["served", c, i][key] != run.solo["logits", c, i][key]:
                    bad(None, 3, "%s: solo step %d's %s differs as served" % (c, i, key))
        ids, L = chosen[1:], rows[1:]  # ids[i] and L[i] belong to solo step i
        for case, s, m in cells(lengths, mode):
            if case != c:
                continue
            for k in arms(m):
                full = k == "full"
                prop, take = (1, m) if full else (2, int(k) + 1)
                v, at = run.verify["logits", c, s, m, k], "%s s=%d M=%d k=%s: " % (c, s, m, k)
                last = run.solo["logits", c, s + take - 1]
                if int(v["accepted"]) != take - 1:
                    bad(m, prop, at + "accepted %s, not %d" % (v["accepted"], take - 1))
                if ids_of(v["ids"]) != ids[s:s + take]:
                    bad(m, prop, at + "the emitted ids are not solo's")
                for key in "KR":
                    if v[key] != last[key]:
                        bad(m, prop, at + "%s' is not solo's after step %d" % (key, s + take - 1))
                after = ids[s + take:s + m + (1 if full else 0)]
                if ids_of(v["then"]) != after:
                    bad(m, prop, at + "the steps that follow give other ids")
                got = run.rows(run.file(c, s, m, k))
                want = L[s:s + m + 1] if full else L[s + take:s + m]
                for i, (a, b) in enumerate(zip(got, want)):
                    if a != b:
                        n = sum(a[j:j + 4] != b[j:j + 4] for j in range(0, ROW, 4))
                        bad(m, prop, at + "logits row %d differs from solo's in %d of %d values" % (i, n, VOCAB))
                served = run.verify["served", c, s, m, k]
                for key in ("accepted", "ids", "K", "R", "then"):
                    if served[key] != v[key]:
                        bad(m, 3, at + "%s differs as served" % key)


def prior(runs, lengths, root, sums):
    """Property 0, and note N1 of the gate's review: what R-034 holds."""
    listed = {}
    for line in blob(sums).decode().splitlines():
        digest, _, name = line.partition("  ")
        listed[name] = digest
    good, files = True, 0
    for label in DIGESTS:
        for c in lengths:
            for ab in "AB":
                name = "paged-decode-served/%s/%s/%s-%s.OURS.f32" % (label, ab, label, c)
                data = blob(os.path.join(root, name))
                if len(data) != (STEPS + 1) * ROW or sha(data) != listed.get(name):
                    refuse("%s is not R-034's file of %d rows" % (name, STEPS + 1))
                files += 1
                for run in runs:
                    if run.head["checkpoint_label"] != label:
                        continue
                    mine = run.rows("%s.solo.f32" % c)
                    off = [i for i in range(STEPS + 1) if mine[i] != data[i * ROW:(i + 1) * ROW]]
                    if off:
                        good = False
                        print("property 0 FAILS: %s %s differs from R-034 run %s at rows %s" % (run.name, c, ab, off))
    print("R-034 holds all %d rows of each of the %d cases at both checkpoints, runs A and B (%d files, as hashed)"
          % (STEPS + 1, len(lengths), files))
    return good


def main(a):
    if len(a) != {"gate": 6, "dev": 4}.get(a[0] if a else "", -1):
        raise SystemExit(__doc__)
    mode = a[0]
    cases_sha, lengths = read_cases(a[3], mode)
    names = [(q, ab) for q in DIGESTS for ab in "AB"]
    if mode == "dev":
        names = [(q, ab) for q, ab in names if os.path.exists(os.path.join(a[1], "%s-%s.txt" % (q, ab)))]
        if not names:
            refuse("no record in %s" % a[1])
    runs = [Run(os.path.join(a[1], "%s-%s.txt" % n), os.path.join(a[2], *n), mode, *n, cases_sha, lengths) for n in names]
    for key in ("commit", "arch", "ignored_prefixes"):
        if len({r.head[key] for r in runs}) != 1:
            refuse("the runs do not have one %s" % key)
    print("%s: commit %s, %d text(s), runs %s" % ("PR-VERIFY-M-1" if mode == "gate" else "development text, no gate",
                                                  runs[0].head["commit"], len(lengths), " ".join(r.name for r in runs)))
    for r in runs:
        print("%s: first step of %s token(s); kernel answer %s, as served %s; %s"
              % (r.name, r.head["first_step_tokens"], r.answer["logits"][:16], r.answer["served"][:16], r.overlap))
    if mode == "gate":
        if not prior(runs, lengths, a[4], a[5]):
            print("nothing else is read and no width is registered")
            return 1
        print("property 0 holds: every solo row is R-034's")
    fails = {m: [] for m in WIDTHS}
    for r in runs:
        def bad(width, prop, what, name=r.name):
            for m in WIDTHS if width is None else (width,):
                fails[m].append((prop, name, what))
        judge(r, lengths, mode, bad)
        tails = sum(v["tail"] != "same" for v in r.verify.values())
        print("%s: %d verify passes; %d left a byte changed past the live positions (no property reads this)"
              % (r.name, len(r.verify), tails))
    for q in DIGESTS:
        pair = [r for r in runs if r.head["checkpoint_label"] == q]
        if len(pair) != 2:
            continue
        x, y = pair
        for one, two in zip(x.lines, y.lines):
            if one != two and not one.startswith("run "):
                w = one.split(" ")
                width = int(w[4]) if w[0] == "verify" else int(w[1].rsplit(".M")[1].split(".")[0]) if ".M" in one else None
                for m in WIDTHS if width is None else (width,):
                    fails[m].append((4, q, "run B differs from run A at `%s`" % " ".join(w[:6])))
        if len(x.lines) != len(y.lines):
            refuse("%s: runs A and B have different numbers of lines" % q)
    pairs = len(runs) - len({r.head["checkpoint_label"] for r in runs})
    passed = []
    for m in WIDTHS:
        f = fails[m]
        each = " ".join("%d:%s" % (p, "not run" if p == 4 and not pairs else sum(x[0] == p for x in f) or "ok") for p in (1, 2, 3, 4))
        print("M=%d %s  %s" % (m, "FAIL" if f else "pass", each))
        for p, name, what in f[:6]:
            print("    property %d, %s: %s" % (p, name, what))
        if len(f) > 6:
            print("    and %d more" % (len(f) - 6))
        if not f:
            passed.append(m)
    if mode == "gate":
        print("registered for draft, length (L = M - 1) and verify band: %s" % (" ".join(map(str, passed)) or "none"))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
