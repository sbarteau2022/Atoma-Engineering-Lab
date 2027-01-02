#!/usr/bin/env python3
"""Opens boards of recorded runs in a real browser and holds what they show to
numbers worked out here from the records, apart from the page's own script.

    board_page.py OM_REPORT        BROWSER names another Chrome

Provenance: written in this repository (packet BOARD-1, 2027-01-02).
"""

import html
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "evidence/times/step-ledger/m1-local/8bit/runs/r2/streams-8"
RUN = ROOT / "evidence/harness/acp-1/live-2/acp/sessions/om-3bad3ec2d6265eee/run-1"
CHROMES = [os.environ.get("BROWSER"), "/usr/bin/google-chrome", "/usr/bin/chromium", "/opt/pw-browsers/chromium"]


def shown(chrome, profile, page, at):
    """The words of the page at a moment, one space between them."""
    sandbox = ["--no-sandbox"] if os.getuid() == 0 else []
    out = subprocess.run(
        [chrome, "--headless=new", "--disable-gpu", "--no-first-run", *sandbox, f"--user-data-dir={profile}",
         "--virtual-time-budget=2000", "--dump-dom", f"file://{page}#{at}"],
        capture_output=True, timeout=90, check=True).stdout.decode()
    body = re.sub(r"<(script|style)\b.*?</\1>", "", out, flags=re.S)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", body)).split())


def data(page):
    return json.loads(re.search(r'id="data">(.*?)</script>', page.read_text(), re.S).group(1))


def in_order(page):
    """What must be so of every run: each call stands in its own turn and after
    the one before it, and nothing is known before it began."""
    bad = []
    for agent in data(page)["agents"]:
        log, clock = agent["log"], agent["clock"]
        if "absent" in clock:
            continue
        rows = [("model call", r, c, r["attempt"]) for r, c in zip(log["model_calls"], clock["calls"], strict=True)]
        rows += [("tool call", r, c, 1000 + r["index"]) for r, c in zip(log["tool_call_rows"], clock["tools"], strict=True)]
        rows.sort(key=lambda r: (r[1]["turn"], r[3]))
        last = 0
        for what, row, (begun, done, kind), _ in rows:
            name = f"{what} of turn {row['turn']} {begun, done, kind}"
            if begun >= 0 and begun < last or 0 <= done < begun:
                bad.append(f"{name} begins before {last} or ends before it began")
            if (begun < 0) != (kind == 3) or kind < 2 and done < 0:
                bad.append(f"{name}: the kind is not what it says")
            last = max(last, begun)
        known = [high if high >= 0 else 1 << 60 for _, high in clock["decisions"]]
        if len(known) != len(log["decisions"]) or known != sorted(known) or any(0 <= h < l for l, h in clock["decisions"]):
            bad.append("the decisions are not in order")
    return bad


def middle(values):
    return sorted(values)[max(1, -(-len(values) // 2)) - 1]


def main():
    tool = Path(sys.argv[1]).resolve()
    chrome = next((c for c in CHROMES if c and Path(c).exists()), None)
    if chrome is None:
        sys.exit("no Chrome here; name one in BROWSER")
    bad = []

    def holds(where, text, *wants):
        bad.extend(f"{where}: does not show {w!r}\n  {text[:3000]}" for w in wants if w not in text)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, args in [("server", [SERVER]), ("run", [RUN]), ("words", [RUN, "--text"])]:
            subprocess.run([tool, "board", *args, "--out", tmp / f"{name}.html"], check=True, stdout=subprocess.DEVNULL)

        def at(name, moment):
            return shown(chrome, tmp / "profile", tmp / f"{name}.html", moment)

        s = data(tmp / "server.html")["servers"][0]
        for when in (5.0, 15.0, 99.0):
            ns = when * 1e9
            got = sum(n for w, given, _ in s["steps"] if w <= ns for n in given[1::2])
            firsts = [r[2] - r[1] for r in s["requests"] if 0 <= r[2] <= ns]
            held = [h for h in s["held"] if h[0] <= ns]
            text = at("server", f"0/{when}")
            holds(f"server at {when}", text, f"{got:,} tokens written", f"{len(firsts)} of {len(s['requests'])}",
                  f"{max(h[1] for h in held)} of {held[-1][2]}, the most so far")
            if firsts:
                holds(f"server at {when}", text, f"{middle(firsts) / 1e9:.2f} s median, from admitted")
            elif "median, from admitted" in text:
                bad.append(f"server at {when}: a first token is shown before there was one")
        holds("server", at("server", "0/99"), "Memory bus not recorded", "Kernel throughput not recorded")

        end, mid = at("run", "0/999"), at("run", "0/20.2")
        holds("run", end, "12 of 12 model calls, 9 of 9 tool calls", "The run ended: cancelled", "5 of 9 ran and passed",
              "Did not run or refused 4", "Sent 18,431", "Received 1,486", "holds no text of the run")
        holds("run at 20.2", mid, "10 of 12 model calls, 8 of 9 tool calls", "4 of 8 ran and passed")
        if "The run ended" in mid:
            bad.append("run at 20.2: the end is shown before it came")
        holds("run, the server's side", at("run", "1/0"), "No access", "Memory bus no access")
        holds("words", at("words", "0/999"), "sleep 20; echo slept", "run.txt says: acp: the user rejected the call in the editor")
        if "echo slept" in (tmp / "run.html").read_text():
            bad.append("run.html: holds the run's text")

        # Every recorded run this build can verify. Some are kept because they
        # do not verify, or are of a form it no longer reads.
        seen = 0
        for head in sorted((ROOT / "evidence").rglob("loop.head")):
            page = tmp / f"{seen}-each.html"
            if subprocess.run([tool, "board", head.parent, "--out", page], capture_output=True).returncode == 0:
                seen += 1
                bad.extend(f"{head.parent.relative_to(ROOT)}: {why}" for why in in_order(page))
        if seen < 20:
            bad.append(f"only {seen} recorded runs made a board")
        # Retries, a failed attempt among answered ones, and a call refused
        # before the loop read its clock for it.
        for name, *wants in [
            ("kimi-T1/run", "3 of 3 model calls", "606.05 s at most in model calls"), ("nemotron-T2/run", "Sent 1,960", "Received 228"),
            ("beam-T2-r2/run", "not read"),
        ]:
            subprocess.run([tool, "board", ROOT / "evidence/review/relay-live/records" / name, "--out",
                            tmp / f"{name.split('/')[0]}.html"], check=True, stdout=subprocess.DEVNULL)
            text = at(name.split("/")[0], "0/99999")
            holds(name, text, *wants)
            if "at most 0 µs in model calls" in text:
                bad.append(f"{name}: a failed attempt has no length")
    if bad:
        sys.exit("\n".join(bad))
    print(f"board pages: ok, {seen} recorded runs in order")


main()
