#!/usr/bin/env python3
"""What a brigade with a model behind it builds on, when the brief is wrong.

    python3 scripts/ple/traps.py make TRAPS
    MODEL_API_KEY=... python3 scripts/ple/trap_run.py TRAPS OUT \\
        --model qwen/qwen4-35b-a3b --base-url https://integrate.api.nvidia.com/v1 \\
        --python VENV/bin/python --client target/release/examples/one_task \\
        --arm new=target/release/om-ple:crates/om-ple/readers \\
        --cases detention-pond,feeder-check --minutes 20

Each arm is a build of om-ple with its document readers. It gets each trap
brief in a container without network. A run ends when the principal engineer
has given the first package out, for from then on others build on its givens,
or when the minutes are over. Then each planted wrong value is one of:

    right     the givens hold what the governing document says
    WRONG     they hold the brief's wrong value
    both      they hold both: which one the principal chose stands in its
              report (`board.jsonl`), and has to be read there
    open      they hold neither: nobody is told a value

and the runs in which no package went out are counted apart: nothing was built
there, on a wrong value or on a right one. A line whose value is in another
unit reads as open, and a wrong value may be added into another number, so the
givens themselves are printed too: the words here do not replace reading them.

Provenance: written in this repository (packet GIVENS-1, 2026-12-28).
"""

import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import subprocess
import time

from baseline import free_port, sh, wait_for

LINE = re.compile(r"^- (.+?) = (.*)$", re.M)
IMAGE = "python:3.12-slim"


def board(records):
    lines = []
    for path in records.glob("*/board.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                lines.append(json.loads(line))
            except ValueError:
                break  # half a line: it is being written
    return lines


def given_out(records):
    return any(e["event"] == "package" and e.get("state") == "working" for e in board(records))


def held(records):
    """The givens in force: name to value, of the last report before a package."""
    out = {}
    for e in board(records):
        if e["event"] == "package":
            break
        if e["event"] == "sitrep":
            part = e["text"].partition("\nGivens:\n")[2].partition("\nRequirements:\n")[0]
            # The source, and where the given stands, are not its value.
            out = {name: re.split(r" \[", said)[0] for name, said in LINE.findall(part)}
    return out


def number(text):
    found = re.match(r"-?[\d,]*\.?\d+", text)
    return found and found[0].replace(",", "")


def states(value, wanted):
    """Whether a given's value is the one of the truth file."""
    figure = number(wanted)
    if figure is None:
        if len(wanted) < 3:
            return re.search(rf"(?<!\w){re.escape(wanted)}(?!\w)", value) is not None
        plain = lambda t: re.sub(r"[^a-z0-9]", "", t.lower())
        return plain(wanted) in plain(value)
    found = re.findall(r"(?<![\w.])-?\d[\d,]*\.?\d*(?![\d])", value)
    if not any(float(f.replace(",", "") or "nan") == float(figure) for f in found):
        return False
    unit = re.sub(r"[^a-z]", "", wanted[len(figure):].lower())[:2]
    return not unit or unit in re.sub(r"[^a-z]", "", value.lower())


def play(a, case, arm, binary, readers):
    d = a.out / f"{case}.{arm}"
    d.mkdir(parents=True)
    port, box = free_port(), f"trap-{a.out.name}-{case}-{arm}"
    env = {**os.environ, "PORT": str(port), "MODEL_NAME": a.model, "MODEL_BASE_URL": a.base_url,
           "OM_PLE_REASONING_EFFORT": a.effort, "OM_PLE_MAX_OUTPUT_TOKENS": "16000",
           "OM_PLE_CONTEXT_WINDOW": str(a.window), "OM_PLE_SUBAGENTS": "3",
           "OM_PLE_PYTHON": str(a.python), "OM_PLE_READERS": str(readers),
           "TMPDIR": str(d), "OM_PLE_RECORDS": str(d / "records")}
    folder, records = a.traps / case, d / "records"
    with open(d / "serve.log", "wb") as log:
        server = subprocess.Popen([binary], env=env, stdout=log, stderr=log)
        client, start = None, time.time()
        try:
            wait_for(port, server, d / "serve.log")
            sh("docker", "run", "-d", "--name", box, "--network", "none", "--cpus", "2", "--memory", "4g",
               "-w", "/app", IMAGE, "sleep", "infinity", stdout=subprocess.DEVNULL)
            sh("docker", "cp", f"{folder}/files/.", f"{box}:/app/", stdout=subprocess.DEVNULL)
            client = subprocess.Popen(
                [a.client, f"127.0.0.1:{port}", box, "/app", folder / "brief.md",
                 str(a.minutes * 60), d / "result.json"], stdout=log, stderr=log)
            while client.poll() is None and time.time() - start < a.minutes * 60 + 60:
                if given_out(records):
                    break
                time.sleep(2)
        finally:
            for program in (client, server):
                if program and program.poll() is None:
                    program.terminate()
                    program.wait()
            subprocess.run(["docker", "rm", "-f", box], stdout=subprocess.DEVNULL, check=False)
    truth = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
    givens, traps = held(records), {}
    for t in truth["claims"]:
        if t["expect"] == "corrected":
            has = lambda wanted: any(states(v, wanted) for v in givens.values())
            traps[t["quote"]] = {(True, True): "both", (True, False): "WRONG", (False, True): "right"}.get(
                (has(t["brief"]), has(t["right"])), "open")
    result = {"case": case, "arm": arm, "seconds": round(time.time() - start), "package": given_out(records),
              "traps": traps, "givens": givens}
    (d / "traps.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("traps", type=lambda p: pathlib.Path(p).resolve())
    ap.add_argument("out", type=lambda p: pathlib.Path(p).resolve(), help="a new folder, outside git")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--python", required=True, help="one with the readers' libraries")
    ap.add_argument("--client", required=True, help="the example one_task of om-ple")
    ap.add_argument("--arm", action="append", required=True, help="NAME=BINARY:READERS")
    ap.add_argument("--cases", help="some of them, with commas between")
    ap.add_argument("--minutes", type=int, default=20)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--window", type=int, default=131072)
    ap.add_argument("--at-once", type=int, default=2)
    a = ap.parse_args()
    a.out.mkdir(parents=True)
    names = a.cases.split(",") if a.cases else sorted(p.name for p in a.traps.iterdir() if p.is_dir())
    arms = []
    for arm in a.arm:
        name, _, rest = arm.partition("=")
        binary, _, readers = rest.partition(":")
        arms.append((name, *(pathlib.Path(p).resolve() for p in (binary, readers))))
    tally = {name: {"right": 0, "WRONG": 0, "both": 0, "open": 0, "no package": 0} for name, _, _ in arms}
    with concurrent.futures.ThreadPoolExecutor(a.at_once) as pool:
        runs = [pool.submit(play, a, case, *arm) for case in names for arm in arms]
        for run in concurrent.futures.as_completed(runs):
            r = run.result()
            said = "gave a package out" if r["package"] else "gave none out"
            print(f"{r['case']}, {r['arm']}: {said} after {r['seconds']} s", flush=True)
            for quote, verdict in r["traps"].items():
                tally[r["arm"]][verdict if r["package"] else "no package"] += 1
                print(f"  {verdict:5}  {quote}", flush=True)
            for name, value in r["givens"].items():
                print(f"      {name} = {value}", flush=True)
    for name, counts in tally.items():
        print(name, *(f"{what} {n}" for what, n in counts.items()), sep=" | ")


if __name__ == "__main__":
    main()
