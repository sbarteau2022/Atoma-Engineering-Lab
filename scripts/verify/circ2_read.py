#!/usr/bin/env python3
# Provenance: written in this repository, 2026-12-26, by the author of draft PR-CIRC-2 (ONE_MIND.md section 6) before
# any reply was read against a store.
"""Reads what `om-server relay-draft` printed for the ten sessions of pilot 3 and decides PR-CIRC-2's lines.

  DIR/sNNN.txt    the replies of session sNNN against the five stores of the other arm, each named by its session
  steps           S = the walk on the request's own text alone; B(r) = the same with store r beside it
  saved(q, r)     (S - B(r)) / S over session q: what store r adds to the request's own text
  D(T)            mean over the task's two sessions of saved(q, own run) - mean saved(q, the four other tasks' runs)
  P1              holds when D > 0 on all five tasks; falsified when the mean of the five is 0 or less; else open
  P3              over all ten sessions, B(own run) is at least 1 % below S and below the mean B of the other four;
                  falsified when either is not so
  VOID            a session missing, a store missing, or over 5 % of a session's answered exchanges not walked

P2 (every accepted token names an atom of its store's run, and a second run gives the same bytes) is checked by
relay-draft's refusal, by `source` lines here against --atoms, and by scripts/bench/circ2.sh, which runs it all twice.
Usage: circ2_read.py DIR ATOMS   (ATOMS: lines `sNNN ATOM`, the atoms each store was built from)
"""
import pathlib, sys
from fractions import Fraction as F

# Task: the session that never resets early (arm K), the one that does (arm A).
PAIRS = {"decode_verified": ("s001", "s002"), "render_request": ("s004", "s003"), "check_reset_call": ("s005", "s006"),
         "decode": ("s008", "s007"), "encode_into": ("s009", "s010")}


class Void(Exception):
    pass


def read(text):
    """One session: totals by line kind and store, the sources, and how many exchanges were walked and refused."""
    s = {"walked": 0, "refused": 0, "reply": 0, "self": 0, "both": {}, "store": {}, "sources": set(), "skips": []}
    for line in text.splitlines():
        kind, *rest = line.split(" ")
        if kind == "skip":
            s["skips"].append(line)
            s["refused"] += "why=not_forceable" in line
            continue
        w = dict(x.split("=", 1) for x in rest)
        if kind == "with":
            s["both"][w["store"]], s["store"][w["store"]] = 0, 0
        elif kind == "exchange":
            s["walked"] += 1
            s["reply"] += int(w["reply"])
        elif kind == "self":
            s["self"] += int(w["steps"])
        elif kind == "both":
            s["both"][w["store"]] += int(w["steps"])
        elif kind == "store":
            s["store"][w["store"]] += int(w["accepted"])
        elif kind == "source":
            s["sources"].add((w["store"], w["atom"]))
        elif kind != "record":
            raise Void(f"an unknown line: {line}")
    return s


def decide(sessions, atoms):
    """The lines of the report; `sessions` maps a session to its text, `atoms` a session to its store's atoms."""
    out, got = [], {}
    for task, pair in PAIRS.items():
        for q in pair:
            if q not in sessions:
                raise Void(f"{q}: missing")
            got[q] = s = read(sessions[q])
            arm = pair.index(q)
            want = {p[1 - arm] for p in PAIRS.values()}
            if set(s["both"]) != want:
                raise Void(f"{q}: read against {sorted(s['both'])}, not {sorted(want)}")
            if s["self"] == 0 or s["refused"] * 20 > s["walked"] + s["refused"]:
                raise Void(f"{q}: {s['walked']} exchanges walked, {s['refused']} refused")
    ds, own_all, self_all, other_all = {}, 0, 0, F(0)
    for task, pair in PAIRS.items():
        d = F(0)
        for arm, q in enumerate(pair):
            s, own = got[q], pair[1 - arm]
            others = [r for r in s["both"] if r != own]
            saved = {r: F(s["self"] - b, s["self"]) for r, b in s["both"].items()}
            d += (saved[own] - sum(saved[r] for r in others) / 4) / 2
            own_all, self_all = own_all + s["both"][own], self_all + s["self"]
            other_all += F(sum(s["both"][r] for r in others), 4)
            out.append(f"session {q} task={task} walked={s['walked']} refused={s['refused']} skipped={len(s['skips'])} "
                       f"reply={s['reply']} self_steps={s['self']} own={own}")
            for r in sorted(s["both"]):
                out.append(f"  store {r}{' own' if r == own else ''} h={s['store'][r]}/{s['reply']} "
                           f"both_steps={s['both'][r]} saved={float(saved[r]):.6f}")
        ds[task] = d
        out.append(f"D {task} = {float(d):+.6f}")
    mean = sum(ds.values()) / 5
    p1 = "FALSIFIED" if mean <= 0 else "HOLDS" if all(d > 0 for d in ds.values()) else "OPEN"
    out.append(f"P1 {p1}: mean D = {float(mean):+.6f}, above 0 on {sum(d > 0 for d in ds.values())} of 5 tasks")
    strange = sorted((r, a) for s in got.values() for r, a in s["sources"] if a not in atoms.get(r, ()))
    out.append(f"P2 sources {'FALSIFIED' if strange else 'HOLDS'}: {len(strange)} accepted atoms are not their store's run's")
    p3 = own_all * 100 <= self_all * 99 and own_all < other_all
    out.append(f"P3 {'HOLDS' if p3 else 'FALSIFIED'}: steps {self_all} alone, {own_all} with the task's own run, "
               f"{float(other_all):.2f} with another task's")
    return out


def main():
    folder, listed = map(pathlib.Path, sys.argv[1:3])
    atoms = {}
    for line in listed.read_text().splitlines():
        s, a = line.split()
        atoms.setdefault(s, set()).add(a)
    try:
        print("\n".join(decide({p.stem: p.read_text() for p in folder.glob("s*.txt")}, atoms)))
    except Void as e:
        print(f"VOID {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
