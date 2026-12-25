#!/usr/bin/env python3
"""The workflow of one engineering task, as phases that must be earned (FLOW-1).

    flow.py WORK open INPUTS OUTPUTS BRIEF CATEGORY[,CATEGORY] [--network-open REASON]
                      [--without TOOL=REASON]...
    flow.py WORK next                 where the work stands and what the gate wants
    flow.py WORK close                try to close the phase that is open
    flow.py WORK reopen N REASON      go back; every later phase opens again
    flow.py WORK redesign TEXT        after two strikes: what is done differently

Eight phases (ONE_MIND.md 8.4.59): 0 smoke, 1 audit, 2 givens, 3 plan, 4 work,
5 review, 6 integrate, 7 hand over. A phase closes when its gate finds nothing.
WORK holds what the gates read:

    facts.jsonl        written by facts.py (and any other reader, same form)
    rulings.json       which document governs, what every unread thing means,
                       and for each sentence that binds: who checks it, or why
                       it does not apply (`clauses`)
    edges.json         the edge cases, in the four categories
    book.jsonl         the workbook, written by calc.py
    contract.json      the deliverable's contract, read by contract.py
    findings.json      the attack: what was tried against the work
    open.md            what is not known or not done, said plainly
    flow.jsonl         this program's log, chained; never edited

Hooks run without being asked for. Before every close: the inputs still have
the bytes they had, the log is whole. On a failed close: nothing changed since
the last failure is refused; the same fault twice is two strikes and asks for
a redesign. After phases 3 to 7 close: the deliverable is copied to
checkpoints/. From phase 3 on a complete package always stands in OUTPUTS.
Provenance: written in this repository (packet FLOW-1, 2026-12-25).
"""

import datetime
import hashlib
import importlib.util
import json
import pathlib
import re
import shutil
import socket
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calc  # noqa: E402
import contract  # noqa: E402
import facts  # noqa: E402

PHASES = [
    ("smoke", "Use each tool the task needs once. Read the machine's limits; do not assume them.",
     "every tool of the category answers, and nothing outside the task can be reached"),
    ("audit", "Read the whole brief and every document: facts.py read INPUTS WORK/facts.jsonl. Write rulings.json "
     "and edges.json, and the requirements of contract.json in the brief's own words.",
     "every document has a ruling; everything unread and every disagreement is settled in words; "
     "every requirement is found in the brief or a document; every sentence that binds, in the brief and in each "
     "document in force, is ruled on; the four kinds of edge case are answered"),
    ("givens", "Enter each value a result rests on with calc.py, its source the id of a fact.",
     "every given equals the fact it cites, the limit of every clause that applies is a given, and no fact cited is from a document that does not govern"),
    ("plan", "Finish contract.json: files, programs, plants. Then put a complete first package in OUTPUTS.",
     "the package has the asked form; every requirement has a check that runs or an answered question; "
     "every check has been seen to refuse a planted fault"),
    ("work", "Do the engineering. Improve the package in place; keep it complete at every moment.",
     "the whole contract holds, programs included"),
    ("review", "Recheck each number by a second route. Then attack the work: read it cold as the grader, "
     "try corners, look for the clause nobody applied. Write what was tried in findings.json.",
     "no line of the workbook is without a second route; no number in the prose is from memory; the attack is on record and nothing it found is open"),
    ("integrate", "Put the parts together and run everything again on the whole.",
     "the whole contract holds on the assembled package and every planted fault is still seen"),
    ("hand-over", "Write open.md. Open the package from disk as its reader will.",
     "the contract holds on a fresh copy unpacked from the archive; what is open is said"),
]
STATUS = ("governs", "supports", "not-in-force", "other-scope")
EDGES = ("environmental", "wear", "code", "acts-of-god")
DIGITS = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?!\w)")
MEASURE = re.compile(r"(?:%|°|times|degrees?|percent|inch(?:es)?|feet|foot|yards?|miles?|met(?:er|re)s?|pounds?|plf|"
                     + "|".join(sorted(facts.UNITS, key=len, reverse=True)) + r")\b|%|°", re.I)
WORD_NUMBERS = {w: str(i) for i, w in enumerate(facts.WORDS, 2)}


class Fault(Exception):
    pass


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tree(root):
    root = pathlib.Path(root)
    return {p.relative_to(root).as_posix(): sha(p.read_bytes()) for p in sorted(root.rglob("*")) if p.is_file()}


def digest(value):
    return sha(json.dumps(value, sort_keys=True).encode())


class Flow:
    def __init__(self, work):
        self.work = pathlib.Path(work)
        self.path = self.work / "flow.jsonl"
        self.log, head = [], ""
        if self.path.exists():
            for n, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
                e = json.loads(line)
                said = e.pop("head")
                head = sha((head + json.dumps(e, sort_keys=True)).encode())
                if said != head:
                    raise Fault(f"flow.jsonl line {n} was changed by hand")
                self.log.append(e)
        self.head = head

    def write(self, **e):
        e["n"] = len(self.log)
        e["at"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        self.head = sha((self.head + json.dumps(e, sort_keys=True)).encode())
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({**e, "head": self.head}, sort_keys=True) + "\n")
        self.log.append(e)

    @property
    def task(self):
        if not self.log:
            raise Fault("no task is open here; run flow.py WORK open")
        return self.log[0]

    @property
    def inputs(self):
        return pathlib.Path(self.task["inputs"])

    @property
    def outputs(self):
        return pathlib.Path(self.task["outputs"])

    def phase(self):
        at = 0
        for e in self.log:
            if e["event"] == "closed":
                at = e["phase"] + 1
            elif e["event"] == "reopened":
                at = e["phase"]
        return at

    def json(self, name):
        path = self.work / name
        if not path.is_file():
            raise Fault(f"{name} is not written")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError as e:
            raise Fault(f"{name} is not JSON: {e}") from None


# ---- gates: each returns the faults it finds -------------------------------

def gate_smoke(flow):
    bad = []
    table = json.loads((HERE / "allocations.json").read_text(encoding="utf-8"))
    names = ["every", *flow.task["categories"]]
    waived = {tool for tool, _ in flow.task["without"]}
    for name in names:
        if name not in table:
            raise Fault(f"no category {name}; there are {', '.join(k for k in table if k != 'every')}")
        for need in table[name]["needs"]:
            if need["what"] not in waived and not answers(need):
                bad.append(f"{name}: {need['what']} is missing ({need.get('module') or need.get('command')}): {need['for']}")
    if not flow.task["network_open"]:
        reached = outside()
        if reached:
            bad.append(f"the network is open: {reached} answered. A task is worked without one")
    return bad


def answers(need):
    if "command" in need:
        return shutil.which(need["command"]) is not None
    return importlib.util.find_spec(need["module"]) is not None


def outside():
    """A place outside that can be reached from here, or None."""
    for host, port in (("1.1.1.1", 443), ("8.8.8.8", 53)):
        try:
            with socket.create_connection((host, port), timeout=1.5):
                return f"{host}:{port}"
        except OSError:
            pass
    return None


def the_facts(flow):
    path = flow.work / "facts.jsonl"
    if not path.is_file():
        raise Fault("facts.jsonl is not written: facts.py read INPUTS WORK/facts.jsonl")
    records = facts.load(path)
    bad = facts.faults(records)
    if bad:
        raise Fault(f"facts.jsonl: {bad[0]} ({len(bad)} faults of form)")
    return records


def gate_audit(flow):
    records, rulings, bad = the_facts(flow), flow.json("rulings.json"), []
    now = tree(flow.inputs)
    docs = {r["doc"]: r for r in records if r["kind"] == "doc"}
    bad += [f"{d} is an input and was not read" for d in sorted(set(now) - set(docs))]
    bad += [f"{d} was read from other bytes" for d in sorted(docs) if d in now and docs[d]["sha256"] != now[d]]
    ruled = rulings.get("documents", {})
    for d, about in sorted(docs.items()):
        r = ruled.get(d, {})
        if r.get("status") not in STATUS or not str(r.get("reason", "")).strip():
            bad.append(f"{d} has no ruling (status one of {', '.join(STATUS)}, and a reason)")
        elif about["marks"] and r["status"] in ("governs", "supports") and not r.get("although"):
            bad.append(f"{d} is marked {', '.join(about['marks'])} and is ruled {r['status']}: say `although`")
    settled = rulings.get("unread", {})
    for u in (r for r in records if r["kind"] == "unread"):
        if not str(settled.get(f"{u['doc']} {u['place']}", settled.get(u["doc"], ""))).strip():
            bad.append(f"unread and not settled: {u['doc']} {u['place']}: {u['why']}")
    pairs = {}
    for group in facts.disagreements(records):
        pairs.setdefault(" / ".join(sorted({f["doc"] for f in group})), group)
    for pair, group in sorted(pairs.items()):
        if not str(rulings.get("disagreements", {}).get(pair, "")).strip():
            bad.append(f"no ruling on a disagreement: {pair} (for one, {group[0]['subject']} {group[0]['name']})")
    wanted = flow.json("contract.json").get("requirements", [])
    if not wanted:
        bad.append("contract.json has no requirements")
    texts = [flat(pathlib.Path(flow.task["brief"]).read_text(encoding="utf-8"))]
    for d in docs:
        if docs[d]["type"] in facts.READERS:
            texts.append(flat(facts.decoded((flow.inputs / d).read_bytes())[0]))
    texts += [flat(r["text"]) for r in records if r["kind"] == "fact" and docs[r["doc"]]["type"] not in facts.READERS]
    for r in wanted:
        if not flat(r.get("text", "")) or not any(flat(r["text"]) in t for t in texts):
            bad.append(f"requirement {r.get('id')}: its text is in neither the brief nor a document")
    bad += brief_faults(flow, wanted) + duty_faults(flow)
    edges = flow.json("edges.json")
    for kind in EDGES:
        cases = edges.get(kind)
        if isinstance(cases, list) and cases:
            bad += [f"edge case {kind} {i}: needs `case`, `met_by` and `check`" for i, c in enumerate(cases)
                    if not all(str(c.get(k, "")).strip() for k in ("case", "met_by", "check"))]
        elif not (isinstance(cases, str) and cases.strip()):
            bad.append(f"edges.json: {kind} has no cases and no sentence why there are none")
    return bad


def duty_faults(flow):
    """Each sentence of a document in force that binds is ruled on: it applies
    and something checks it, or it does not and a reason says why. A block of
    them may be set aside in one ruling that quotes the heading it stands under;
    what applies is ruled one at a time."""
    rulings = flow.json("rulings.json")
    ruled, bad, seen = rulings.get("documents", {}), [], set()
    duties = [r for r in the_facts(flow) if r["kind"] == "duty"
              and ruled.get(r["doc"], {}).get("status") in ("governs", "supports")]
    at = {d["id"]: i for i, d in enumerate(duties)}
    c = flow.json("contract.json")
    names = {x["id"] for k in ("requirements", "programs") for x in c.get(k, [])} | set(c.get("files", {}))
    for r in rulings.get("clauses", []):
        first, last = r.get("id", r.get("from")), r.get("id", r.get("to"))
        if first not in at or last not in at or at[first] > at[last] or duties[at[first]]["doc"] != duties[at[last]]["doc"]:
            bad.append(f"clause ruling {first} to {last}: no such run of duties in one document")
            continue
        seen |= {d["id"] for d in duties[at[first] : at[last] + 1]}
        if r.get("status") == "applies":
            if "id" not in r:
                bad.append(f"{first} to {last}: what applies is ruled one at a time")
            elif r.get("by") not in names:
                bad.append(f"{first} applies by {r.get('by')}: nobody named so in contract.json checks it")
        elif r.get("status") != "not-applicable" or not str(r.get("reason", "")).strip():
            bad.append(f"{first}: no reason, or a status other than applies and not-applicable")
        elif "id" not in r:
            head = flat(r.get("heading", ""))
            if not head or head not in flat(f"{duties[at[first]]['above']} {duties[at[first]]['text']}"):
                bad.append(f"{first} to {last}: `heading` does not stand above the first of them")
    return bad + [f"{d['id']} has no ruling: {d['text'][:160]}" for d in duties if d["id"] not in seen]


def unused_limits(flow):
    """A duty that applies and holds a number: the number is a given of the workbook."""
    records = the_facts(flow)
    book = calc.Book(str(flow.work / "book.jsonl"))
    used = {x["source"] for x in book.lines.values() if x["state"] == "given"}
    bad = []
    for r in flow.json("rulings.json").get("clauses", []):
        if r.get("status") != "applies" or r.get("numbers_elsewhere"):
            continue
        duty = next((d for d in records if d.get("id") == r.get("id")), None)
        if duty is None:
            continue
        block = duty["id"].rpartition(".")[0]
        outside = re.sub(r"\([^()]*\)", " ", duty["text"])  # "14 feet (4.3 m)": the bracket says it again
        for f in records:
            if (f["kind"] == "fact" and f["id"].rpartition(".")[0] == block and MEASURE.match(f["unit"]) and f["id"] not in used
                    and re.search(rf"(?<![\w.]){re.escape(f['value'])}(?![\w.])", outside)):
                bad.append(f"{duty['id']} applies and its {f['value']} {f['unit']} is no given of the workbook "
                           f"({f['id']}; use it, or say in `numbers_elsewhere` why it is not needed)")
    return bad


def brief_faults(flow, wanted):
    held = [flat(r.get("text", "")) for r in wanted]
    text = pathlib.Path(flow.task["brief"]).read_text(encoding="utf-8")
    out = []
    facts.read_prose("brief", text, out)
    return [f"the brief binds and no requirement holds it: {d['text'][:200]}" for d in out if d["kind"] == "duty"
            and not any(h and (h in flat(d["text"]) or flat(d["text"]) in h) for h in held)]


def flat(text):
    return " ".join(text.replace("*", "").replace("`", "").replace("|", " ").split()).lower()


def gate_givens(flow):
    records = {r["id"]: r for r in the_facts(flow) if r["kind"] == "fact"}
    ruled, bad = flow.json("rulings.json").get("documents", {}), []
    book = calc.Book(str(flow.work / "book.jsonl"))
    givens = {n: x for n, x in book.lines.items() if x["state"] == "given"}
    readings = flow.json("rulings.json").get("readings", {})
    if not givens:
        return ["the workbook has no givens"]
    for name, x in givens.items():
        if x["source"].startswith("definition:"):
            continue
        fact = records.get(x["source"])
        if fact is None:
            bad.append(f"given {name}: its source {x['source']!r} is not the id of a fact")
            continue
        status = ruled.get(fact["doc"], {}).get("status")
        if status not in ("governs", "supports"):
            bad.append(f"given {name}: {fact['doc']} is ruled {status}")
        says = readings.get(x["source"], fact["value"])
        there = facts.number(WORD_NUMBERS.get(says.lower(), says))
        if there is None or there != facts.number(str(x["value"])):
            bad.append(f"given {name} is {x['value']} and the document says {says}")
    return bad + unused_limits(flow)


def the_contract(flow, programs, out=None):
    return contract.check(flow.json("contract.json"), out or flow.outputs, flow.inputs, programs)


def planted(flow):
    through, tried = contract.plant(flow.json("contract.json"), flow.outputs, flow.inputs)
    return [f"not seen: {t}" for t in through] or ([] if tried else ["no fault was planted"])


def gate_plan(flow):
    return the_contract(flow, programs=False) or planted_forms(flow)


def planted_forms(flow):
    """Only the form's faults: the engineering is not done yet, so its programs may still refuse."""
    c = {**flow.json("contract.json"), "programs": [], "plants": []}
    whole = flow.json("contract.json")
    through, _ = contract.plant(c, flow.outputs, flow.inputs)
    unproven = {p["id"] for p in whole.get("programs", [])} - {p["breaks"] for p in whole.get("plants", [])}
    return [f"not seen: {t}" for t in through] + [f"program {p} has no planted fault" for p in sorted(unproven)]


def gate_work(flow):
    return the_contract(flow, programs=True)


def loose_numbers(flow, book):
    """Numbers in the prose handed in that stand in no governing document, in
    no other deliverable and on no line of the workbook: written from memory."""
    c = flow.json("contract.json")
    ruled = flow.json("rulings.json").get("documents", {})
    known = {facts.number(r["value"]) for r in the_facts(flow) if r["kind"] == "fact"
             and ruled.get(r["doc"], {}).get("status") in ("governs", "supports", "not-in-force")}
    texts = [pathlib.Path(flow.task["brief"]).read_text(encoding="utf-8")]
    texts += [(flow.outputs / n).read_text(encoding="utf-8") for n, w in c["files"].items() if w["type"] in ("csv", "json")]
    known |= {facts.number(m) for t in texts for m in DIGITS.findall(t)}
    lines = [book.value(n) for n in book.lines]
    bad = []
    for name, want in c["files"].items():
        if want["type"] != "text":
            continue
        for i, text in enumerate((flow.outputs / name).read_text(encoding="utf-8").splitlines(), 1):
            for m in DIGITS.findall(text):
                x, places = facts.number(m), len(m.partition(".")[2])
                if x not in known and not any(abs(v - x) * 10**places < 1 for v in lines):
                    bad.append(f"{name} line {i}: {m} stands in no document, no deliverable and no line of the workbook")
    return bad


def gate_review(flow):
    book = calc.Book(str(flow.work / "book.jsonl"))
    bad = [f"workbook {n}: {why}" for n, why in book.open().items()] + loose_numbers(flow, book)
    found = flow.json("findings.json")
    if not isinstance(found, list) or not found:
        return bad + ["findings.json holds no attack; an attack that found nothing is written down too"]
    ids = [f.get("id") for f in found]
    bad += [f"finding {i} is there twice" for i in sorted({str(i) for i in ids if ids.count(i) > 1})]
    for f in found:
        lacks = [k for k in ("id", "by", "tried", "case", "state", "evidence") if not str(f.get(k, "")).strip()]
        if lacks:
            bad.append(f"finding {f.get('id')}: no {', '.join(lacks)}")
        elif f["state"] not in ("fixed", "refuted", "holds"):
            bad.append(f"finding {f['id']} is {f['state']}; it must be fixed, refuted or, for an attack that failed, holds")
    if not any(f.get("tried") == "cold read" for f in found):
        bad.append("nobody has read the package cold against the brief (tried: `cold read`)")
    return bad + the_contract(flow, programs=True)


def gate_integrate(flow):
    return the_contract(flow, programs=True) or planted(flow)


def gate_hand_over(flow):
    path = flow.work / "open.md"
    if not path.is_file() or not path.read_text(encoding="utf-8").strip():
        return ["open.md is not written; if nothing is open it says so"]
    c = flow.json("contract.json")
    if not c.get("zip"):
        return the_contract(flow, programs=True)
    import tempfile
    import zipfile

    with tempfile.TemporaryDirectory() as t:
        with zipfile.ZipFile(flow.outputs / c["zip"]) as z:
            for name in c["files"]:
                target = pathlib.Path(t) / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(name))
        shutil.copy(flow.outputs / c["zip"], t)
        return the_contract(flow, programs=True, out=t)


GATES = [gate_smoke, gate_audit, gate_givens, gate_plan, gate_work, gate_review, gate_integrate, gate_hand_over]


# ---- hooks -------------------------------------------------------------------

def before_close(flow):
    if tree(flow.inputs) != flow.task["frozen"]:
        raise Fault("an input is not what it was when the task was opened; put it back")


def state_of(flow):
    """The bytes a gate could judge: the work folder without its own log, and the outputs."""
    kept = {k: v for k, v in tree(flow.work).items() if k != "flow.jsonl" and not k.startswith("checkpoints/")}
    return digest([kept, tree(flow.outputs)])


def on_failure(flow, bad):
    flow.write(event="failed", phase=flow.phase(), faults=len(bad), first=bad[0], state=state_of(flow))


def strikes(flow):
    """The faults of the failures in a row since the phase opened or was redesigned, newest last."""
    run = []
    for e in flow.log:
        if e["event"] == "failed":
            run.append(e)
        elif e["event"] in ("closed", "reopened", "redesign"):
            run = []
    return run


def after_close(flow, phase):
    if phase >= 3:
        to = flow.work / "checkpoints" / f"{len(flow.log):04d}-{PHASES[phase][0]}"
        shutil.copytree(flow.outputs, to)


# ---- commands ------------------------------------------------------------------

def open_task(flow, args):
    if flow.log:
        raise Fault("a task is already open here")
    network, without = "", []
    if "--network-open" in args:
        i = args.index("--network-open")
        network = args[i + 1]
        del args[i : i + 2]
    while "--without" in args:
        i = args.index("--without")
        tool, _, reason = args[i + 1].partition("=")
        if not reason.strip():
            raise Fault(f"--without {tool} needs a reason: {tool}=REASON")
        without.append([tool, reason])
        del args[i : i + 2]
    inputs, outputs, brief, categories = args
    flow.work.mkdir(parents=True, exist_ok=True)
    pathlib.Path(outputs).mkdir(parents=True, exist_ok=True)
    out, inn, work = (pathlib.Path(p).resolve() for p in (outputs, inputs, flow.work))
    for a in (out, work):
        if a == inn or inn in a.parents:
            raise Fault(f"{a} lies inside the inputs, which are frozen; pass the input folders' own parent without it")
    flow.write(event="opened", inputs=str(inn), outputs=str(out), brief=str(pathlib.Path(brief).resolve()),
               categories=categories.split(","), network_open=network, without=without, frozen=tree(inn))


def show(flow):
    n = flow.phase()
    if n == len(PHASES):
        print("all phases are closed; the package may be handed over")
        return
    name, work, wants = PHASES[n]
    print(f"phase {n} {name}\n  do:     {work}\n  closes: {wants}")
    run = strikes(flow)
    if run:
        print(f"  failed {len(run)} times; last: {run[-1]['first']} ({run[-1]['faults']} faults)")


def close(flow):
    n = flow.phase()
    if n == len(PHASES):
        print("all phases are closed")
        return 0
    before_close(flow)
    run = strikes(flow)
    if run and run[-1]["state"] == state_of(flow) and n:
        raise Fault("nothing has changed since this gate last refused")
    if len(run) >= 2 and run[-1]["first"] == run[-2]["first"]:
        raise Fault(f"two strikes on: {run[-1]['first']}. Say what will be done differently: flow.py WORK redesign TEXT")
    try:
        bad = GATES[n](flow)
    except (Fault, calc.Refused) as e:
        bad = [str(e)]
    if bad:
        on_failure(flow, bad)
        print("\n".join(bad[:60]) + (f"\nand {len(bad) - 60} more" if len(bad) > 60 else ""))
        print(f"phase {n} {PHASES[n][0]} stays open: {len(bad)} faults")
        return 1
    flow.write(event="closed", phase=n, state=state_of(flow))
    after_close(flow, n)
    print(f"phase {n} {PHASES[n][0]} is closed")
    show(flow)
    return 0


def main(argv):
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        flow, command, args = Flow(argv[0]), argv[1], argv[2:]
        if command == "open":
            open_task(flow, args)
            show(flow)
        elif command == "next":
            flow.task
            show(flow)
        elif command == "close":
            flow.task
            return close(flow)
        elif command == "reopen" and len(args) == 2:
            n = int(args[0])
            if not 0 <= n < flow.phase():
                raise Fault(f"phase {n} is not closed")
            flow.write(event="reopened", phase=n, reason=args[1])
            show(flow)
        elif command == "redesign" and len(args) == 1 and args[0].strip():
            flow.write(event="redesign", phase=flow.phase(), text=args[0])
            show(flow)
        else:
            print(__doc__, file=sys.stderr)
            return 2
    except (Fault, ValueError, IndexError, OSError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
