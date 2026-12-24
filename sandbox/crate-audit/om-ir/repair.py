"""What it is worth that a refusal says how to repair the call (V3 of evidence/crate-audit/om-ir/PREREG.txt).

Provenance: written in this repository, 2026-12-24.

    python3 -I -B repair.py EXCHANGES OM_LOOP OUT REPLIES.raw.jsonl.gz...

EXCHANGES holds the recorded requests of probe 2 of KIT-3 (NNNNNN.forwarded.json); the REPLIES files are the full
replies of the trials in evidence/harness/tool-contract/hosted. A line of OUT: request, trial, arm, time, outcome,
the gate's answer to the next call. The replies themselves go to OUT.raw.jsonl.
"""
import concurrent.futures
import gzip
import json
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

URL = "https://integrate.api.nvidia.com/v1/chat/completions"
# om_harness::agent::shown::untyped_text for one call.
NOTICE = "Not run: a call did not typecheck.\n- `work`: {}\nIt did not run, so it has no output to use or describe, and it is not kept in this conversation. Send the whole call again with this fixed."


def gate(om_loop, arguments):
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as f:
        f.write(arguments.replace("\n", " ") + "\n")
        f.flush()
        return subprocess.run([om_loop, "call", "check", f.name], capture_output=True, text=True).stdout.strip()


def refused(om_loop, files):
    for round_, path in enumerate(files, 1):
        for line in gzip.open(path, "rt"):
            (request, arm, time_), _, _, reply = json.loads(line)
            if arm != "json" or reply is None:
                continue
            message = reply["choices"][0]["message"]
            calls = [c["function"] for c in message.get("tool_calls") or []]
            if len(calls) != 1 or calls[0]["name"] != "work":
                continue
            says = gate(om_loop, calls[0]["arguments"])
            if says.startswith("untyped "):
                yield request, f"{round_}.{time_}", message.get("content") or "", says[len("untyped "):]


def ask(exchanges, om_loop, job):
    request, trial, said, says, arm, time_ = job
    body = json.load(open(f"{exchanges}/{request:06}.forwarded.json"))
    member = says.split(": ", 1)[0]
    if said:
        body["messages"].append({"role": "assistant", "content": said})
    text = says if arm == "repair" else f"{member}: is not valid"
    body["messages"].append({"role": "user", "content": NOTICE.format(text)})
    body["max_tokens"] = 16384
    for wait in (10, 20, 40, 60, None):
        try:
            r = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer none"})
            with urllib.request.urlopen(r, timeout=280) as f:
                reply = json.load(f)
            break
        except (urllib.error.URLError, TimeoutError) as e:
            if wait is None:
                return job, "no reply", str(e), None
            time.sleep(wait)
    calls = [c["function"] for c in reply["choices"][0]["message"].get("tool_calls") or []]
    work = [c["arguments"] for c in calls if c["name"] == "work"]
    if not work:
        return job, "other call" if calls else "no call", " ".join(c["name"] for c in calls), reply
    told = [gate(om_loop, a) for a in work]
    bad = [t for t in told if not t.startswith("typed")]
    return job, "refused" if bad else "typed", (bad or told)[0][:160], reply


def main():
    exchanges, om_loop, out, *files = sys.argv[1:]
    found = list(refused(om_loop, files))
    print(f"refused calls {len(found)} of {len({f[0] for f in found})} requests")
    jobs = [(*f, arm, t) for f in found for t in (1, 2) for arm in ("reason", "repair")]
    with concurrent.futures.ThreadPoolExecutor(6) as pool, open(out, "w") as f, open(out + ".raw.jsonl", "w") as raw:
        for job, outcome, told, reply in pool.map(lambda j: ask(exchanges, om_loop, j), jobs):
            request, trial, _, says, arm, t = job
            print(request, trial, arm, t, outcome, told, says[:120], sep="\t", file=f, flush=True)
            raw.write(json.dumps([[request, trial, arm, t], outcome, reply]) + "\n")


if __name__ == "__main__":
    main()
