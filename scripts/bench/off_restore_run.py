# Provenance: written in this repository for stage OFF (PR-OFF-1, ONE_MIND.md §6 and §3.4.5.6), 2026-12-22, engine
# thread. Consumers: scripts/bench/off_restore.sh (which gates and calls it), scripts/bench/off_restore_read.py.
"""The runner of PR-OFF-1 on one checkpoint: one om-server per round and arm, so every arm-R round starts on a fresh,
empty restore directory and every run writes its own record.

    python3 -I scripts/bench/off_restore_run.py --server BIN --model DIR --label 8bit --digest HEX --ids FILE
        --commit SHA --out FILE (--rounds 20 | --dry) [--port 4823] [--max-running 2] [--context 1280]
        [--loads 4] [--load-tokens 1024] [--suffix 16] [--new 16]

A round, per prefix P in 128, 512, 1024 and arm (R: --restore-points on a fresh directory; C: off), on a server
started for that round alone with --prefix dag --checkpoint-stride 1:
  A     the first P ids of the ids file, one new token (it leaves A's checkpoints in the cache);
  load  --loads requests of --load-tokens ids each, from a region of the file A does not touch, sent --max-running at
        a time, one new token each (they need the snapshot slots A's idle checkpoints hold);
  B     A's P ids and the next --suffix ids, --new tokens, streamed: its time to first token is the time from sending
        to the first token event (the edge holds the status line until the engine answers once), its tokens and its
        prefix hit (the done event) are recorded.
Then the server is stopped (SIGINT, the record is written), `om-server decisions` reads the verified decision log,
and in arm R `om-server verify-run` replays the record. Arms alternate order by round (R first in even rounds).
After the rounds, one server with --prefix off answers every cell's B once: the no-reuse tokens H-OFF-0 compares to.

Round 0 is the warm-up and is recorded but not read for times. A dry run is round 0 only and records no time ("-").
Nothing is judged here: off_restore_read.py derives every figure from the record this writes.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

PREFIXES = (128, 512, 1024)


def die(code, msg):
    print(f"off_restore_run: error {code}: {msg}", file=sys.stderr)
    sys.exit(2)


def read_ids(path):
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) % 4:
        die("E_IDS", f"{path} is not a whole number of u32")
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


class Server:
    def __init__(self, a, work, name, flags):
        self.a, self.name = a, name
        self.run = os.path.join(work, name)
        self.log = os.path.join(work, name + ".log")
        os.mkdir(self.run)
        cmd = [a.server, "--listen", f"127.0.0.1:{a.port}", "--engine", "mlx", "--model", a.model,
               "--run-dir", self.run, "--context", str(a.context), "--max-running", str(a.max_running)] + flags
        self.cmd = cmd
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(self.log, "w"))
        for _ in range(480):
            text = open(self.log).read()
            if "listening on" in text:
                return
            if self.proc.poll() is not None:
                break
            time.sleep(0.25)
        die("E_START", f"{name}: the server did not start: {open(self.log).read()[-600:]}")

    def url(self, path):
        return f"http://127.0.0.1:{self.a.port}{path}"

    def stop(self):
        self.proc.send_signal(signal.SIGINT)
        if self.proc.wait(timeout=600) != 0:
            die("E_STOP", f"{self.name}: the server exited {self.proc.returncode}: {open(self.log).read()[-600:]}")
        return open(self.log).read()


def post(url, body, stream):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    t0 = time.perf_counter_ns()
    with urllib.request.urlopen(req, timeout=600) as r:
        if not stream:
            return json.loads(r.read()), None
        first, tokens, done, event = None, [], None, None
        for raw in r:
            line = raw.decode().rstrip("\n")
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if event == "token":
                    if first is None:
                        first = time.perf_counter_ns() - t0
                    tokens += data["t"]
                elif event == "done":
                    done = data
                elif event == "error":
                    die("E_REQUEST", f"the stream ended with an error: {data}")
        if done is None or first is None:
            die("E_REQUEST", "the stream ended without a token and a done event")
        return {"tokens": tokens, "prefix_hit_tokens": done["prefix_hit_tokens"]}, first


def generate(s, prompt, new, stream=False):
    body = {"prompt_tokens": prompt, "max_new_tokens": new, "stream": stream}
    try:
        return post(s.url("/v1/generate"), body, stream)
    except OSError as e:
        die("E_REQUEST", f"{s.name}: {e}")


def decisions(a, run):
    p = subprocess.run([a.server, "decisions", "--run-dir", run], capture_output=True, text=True)
    if p.returncode != 0:
        die("E_DECISIONS", f"{run}: {p.stderr.strip()}")
    return p.stdout.splitlines()


def one_round(a, work, ids, P, rnd, arm, timed):
    """Returns the round's line for the record."""
    name = f"P{P}-r{rnd}-{arm}"
    flags = ["--prefix", "dag", "--checkpoint-stride", "1"]
    points = os.path.join(work, name + ".restore")
    if arm == "R":
        flags += ["--restore-points", points]
    else:
        flags += ["--restore-points", "off"]
    s = Server(a, work, name, flags)
    info = json.loads(urllib.request.urlopen(s.url("/v1/engine"), timeout=60).read())
    got = info.get("engine", {}).get("weights_digest")
    if got != a.digest:
        s.stop()
        die("E_DIGEST", f"{name}: the server's weights digest is {got}, not {a.digest}")
    pa = ids[:P]
    pb = ids[: P + a.suffix]
    generate(s, pa, 1)
    base = 2048
    loads = [ids[base + i * a.load_tokens: base + (i + 1) * a.load_tokens] for i in range(a.loads)]
    if base + a.loads * a.load_tokens > len(ids):
        die("E_IDS", "the ids file is too short for the loads")
    errors = []

    def load(lp):
        try:
            post(s.url("/v1/generate"), {"prompt_tokens": lp, "max_new_tokens": 1, "stream": False}, False)
        except OSError as e:
            errors.append(str(e))

    for i in range(0, len(loads), a.max_running):
        ts = [threading.Thread(target=load, args=(lp,)) for lp in loads[i: i + a.max_running]]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    if errors:
        s.stop()
        die("E_REQUEST", f"{name}: a load request failed: {errors[0]}")
    b, ttft = generate(s, pb, a.new, stream=True)
    log = s.stop()
    lines = decisions(a, s.run)
    m = re.search(r"om-server: manifest digest ([0-9a-f]{64})", log)
    if not m:
        die("E_RECORD", f"{name}: no manifest digest in the server's log")
    verify = "-"
    if arm == "R":
        p = subprocess.run([a.server, "verify-run", "--run-dir", s.run, "--manifest-digest", m.group(1),
                            "--model", a.model, "--engine", "mlx"], capture_output=True, text=True)
        verify = "ok" if p.returncode == 0 else "fail"
        if verify == "fail":
            print(f"off_restore_run: {name}: verify-run failed: {p.stderr.strip()[-400:]}", file=sys.stderr)
    io = [(k, int(n)) for k, n in re.findall(r"om-server: restore point io=(spill|restore) ns=(\d+)", log)]
    size = 0
    if os.path.isdir(points):
        size = sum(os.path.getsize(os.path.join(points, f)) for f in os.listdir(points))
    spill_ns = ",".join(str(n) for k, n in io if k == "spill") or "-"
    restore_ns = ",".join(str(n) for k, n in io if k == "restore") or "-"
    # Revision 3: the page files' times, reported beside the round (not read by H-OFF-2).
    pio = [(k, int(n)) for k, n in re.findall(r"om-server: restore point io=page-(spill|restore) ns=(\d+)", log)]
    with open(os.path.join(a.keep, name + ".pages.txt"), "w") as f:
        f.write("".join(f"{k} {n}\n" for k, n in pio))
    # The decision lines of the run, in log order, kept whole for the reader.
    with open(os.path.join(a.keep, name + ".decisions.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    shutil.rmtree(s.run)
    if os.path.isdir(points):
        shutil.rmtree(points)
    t = str(ttft) if timed else "-"
    return (f"round {P} {rnd} {arm} ttft_ns {t} hit {b['prefix_hit_tokens']} "
            f"tokens {','.join(map(str, b['tokens']))} verify {verify} points_bytes {size} "
            f"spill_ns {spill_ns if timed else '-'} restore_ns {restore_ns if timed else '-'} "
            f"decisions {name}.decisions.txt")


def main():
    ap = argparse.ArgumentParser()
    for k in ("server", "model", "label", "digest", "ids", "commit", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--port", type=int, default=4823)
    ap.add_argument("--max-running", type=int, default=2)
    ap.add_argument("--context", type=int, default=1280)
    ap.add_argument("--loads", type=int, default=4)
    ap.add_argument("--load-tokens", type=int, default=1024)
    ap.add_argument("--suffix", type=int, default=16)
    ap.add_argument("--new", type=int, default=16)
    a = ap.parse_args()
    if a.dry == (a.rounds is not None):
        die("E_USAGE", "give exactly one of --rounds N and --dry")
    rounds = 0 if a.dry else a.rounds
    if os.path.exists(a.out):
        die("E_OUT", f"{a.out} exists; a record is taken once")
    a.keep = os.path.splitext(a.out)[0] + ".decisions"
    os.makedirs(a.keep)
    ids = read_ids(a.ids)
    work = tempfile.mkdtemp(prefix="off-restore-")
    out = [f"PR-OFF-1 {'dry' if a.dry else 'run'}", f"checkpoint_label {a.label}", f"weights_digest {a.digest}",
           f"commit {a.commit}", f"server_sha256 {hashlib.sha256(open(a.server, 'rb').read()).hexdigest()}",
           f"ids_sha256 {hashlib.sha256(open(a.ids, 'rb').read()).hexdigest()}", f"rounds {rounds}",
           f"max_running {a.max_running}", f"context {a.context}", f"loads {a.loads}", f"load_tokens {a.load_tokens}",
           f"suffix {a.suffix}", f"new {a.new}"]
    n = 0
    try:
        for P in PREFIXES:
            for rnd in range(rounds + 1):
                for arm in (("R", "C") if rnd % 2 == 0 else ("C", "R")):
                    out.append(one_round(a, work, ids, P, rnd, arm, timed=not a.dry and rnd > 0))
                    n += 1
                    print(out[-1][:120], file=sys.stderr)
        s = Server(a, work, "noreuse", ["--prefix", "off"])
        for P in PREFIXES:
            b, _ = generate(s, ids[: P + a.suffix], a.new, stream=True)
            out.append(f"noreuse {P} tokens {','.join(map(str, b['tokens']))}")
            n += 1
        s.stop()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    out.append(f"end {n}")
    with open(a.out, "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
