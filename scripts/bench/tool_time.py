# Provenance: written in this repository, packet KIT-3 (ONE_MIND.md 8.4.43), 2026-12-24.
"""Where the time of an agent's session goes, and what each way to shorten it could save.

    cargo build --release -p om-telemetry --example run_times
    python3 -I -B scripts/bench/tool_time.py [evidence/mem/corpus-c3/sessions.tar.xz]

Reads the recorded sessions `sessions/sNNN/run` of the corpus. Times come from each run's chain, commands from the
model's own replies. Two parts are counts of what happened: the split between model and tools, and the cargo checks run
again although no command since the last run of the same check could have changed a file. The third part is arithmetic
on those times, not a measurement: what the sessions would have taken if a kind of waiting were gone.

A command counts as one that leaves the files alone only if every part of it is on the list READS; anything else counts
as a change, so a repeat is missed rather than invented. The same check means the same cargo subcommand and arguments;
what its output is piped to is set aside, and how often the whole script was the same is counted apart.
"""
import collections
import json
import pathlib
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
READER = ROOT / "target/release/examples/run_times"
CARGO = r"(?:env\s+)?\S*cargo\s+(?:\+\S+\s+)?"
READS = re.compile(
    r"^(?:cd|grep|rg|cat|sed\s+-n|ls|head|tail|wc|find|echo|sort|uniq|awk|cut|tr|diff|file|stat|pwd|true|test\b|\[|nl|"
    r"column|which|printf|xargs\s+(?:grep|wc|ls|cat)|"
    r"git\s+(?:-C\s+\S+\s+)?(?:diff|log|show|status|blame|grep|rev-parse|ls-files|merge-base)|"
    rf"(?:timeout\s+\d+\s+)?{CARGO}(?:test|check|build|clippy|tree|metadata))")
TO_FILE = re.compile(r"(?<![0-9&])>\s*(?!/tmp/|/dev/null|&)")
FILTERS = re.compile(r"(?:\s*\|\s*(?:tail|head|grep)\b[^|;&]*)+\s*$")


def checks(script):
    """Every cargo test, check, build or clippy of a script, without where its output goes."""
    found = []
    for part in re.split(r"&&|;|\n|\|\||\|", script):
        m = re.search(CARGO + r"((?:test|check|build|clippy)\b.*)", part)
        if m:
            found.append(re.sub(r"\s*(?:2>&1|2>/dev/null|&?>\s*/tmp/\S+)\s*", " ", m.group(1)).strip())
    return found


def leaves_files(script):
    """Whether no part of a script can change a file of the workspace."""
    if TO_FILE.search(re.sub(r"'[^']*'|\"[^\"]*\"", "", script)):
        return False
    for part in re.split(r"&&|\|\||;|\n|\|", re.sub(r"'[^']*'|\"(?:\\.|[^\"])*\"", "Q", script)):
        part = part.strip()
        if not part or part.startswith("#"):
            continue
        if not READS.match(part) or (re.search(r"--fix|-delete|-exec|\s-i\b", part) and not part.startswith("grep")):
            return False
    return True


def read(archive, into):
    """Each session's model time by turn, tool time by call, and the scripts of its shell calls."""
    with tarfile.open(archive) as tar:
        wanted = (m for m in tar if re.match(r"(?:\./)?sessions/s\d+/run/", m.name))
        tar.extractall(into, members=wanted, filter="data")
    runs = sorted(str(p.parent) for p in pathlib.Path(into).glob("sessions/s*/run/loop.log"))
    lines = subprocess.run([READER, *runs], check=True, capture_output=True, text=True).stdout.splitlines()
    model, tool, order = {r: collections.Counter() for r in runs}, {r: {} for r in runs}, {r: [] for r in runs}
    for line in lines:
        kind, run, turn, index, ms, *ended = line.split("\t")
        if kind != "tool":
            model[run][int(turn)] += int(ms) if kind == "model" else 0
            order[run].append((int(index), int(turn), kind))
        else:
            tool[run][int(turn), int(index)] = (int(ms), ended[0])
    scripts = {}
    for run in runs:
        # The transcript numbers every request, the failed ones too.
        for n, (_, turn, kind) in enumerate(sorted(order[run]), 1):
            if kind == "failed":
                continue
            reply = json.loads(pathlib.Path(run, f"transcript/{n:03d}-response.body").read_bytes())
            for i, call in enumerate(reply["choices"][0]["message"].get("tool_calls") or []):
                try:
                    given = json.loads(call["function"]["arguments"])
                except ValueError:
                    continue
                if call["function"]["name"] == "shell" and isinstance(given, dict):
                    scripts[run, turn, i] = given.get("script", "")
    return runs, model, tool, scripts


def repeats(runs, tool, scripts):
    """The calls whose every check had run since the last command that could have changed a file."""
    count, again = collections.Counter(), {}
    for run in runs:
        seen, texts, cut = {}, set(), set()
        for (turn, i), (ms, ended) in sorted(tool[run].items()):
            script = scripts.get((run, turn, i))
            if script is None:
                continue
            found, bare = checks(script), re.sub(r"\s*2>&1\s*$", "", FILTERS.sub("", script.strip()))
            if found:
                count["checks", "n"] += 1
                count["checks", "ms"] += ms
            if found and all(c in seen for c in found):
                again[run, turn, i] = ms
                for name, is_so in (("same script", script.strip() in texts), ("same but its last filter", bare in cut),
                                    ("next turn", all(seen[c] == turn - 1 for c in found))):
                    count[name, "n"] += is_so
                    count[name, "ms"] += ms * is_so
            if not leaves_files(script):
                seen, texts, cut = {}, set(), set()
            elif "timed_out" not in ended:
                seen.update((c, turn) for c in found)
                if found:
                    texts.add(script.strip())
                    cut.add(bare)
    return count, again


def main():
    archive = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "evidence/mem/corpus-c3/sessions.tar.xz"
    with tempfile.TemporaryDirectory() as into:
        runs, model, tool, scripts = read(archive, into)
    count, again = repeats(runs, tool, scripts)
    model_ms = sum(sum(m.values()) for m in model.values())
    tool_ms = sum(ms for t in tool.values() for ms, _ in t.values())
    both = model_ms + tool_ms
    print(f"sessions {len(runs)}")
    print(f"model {model_ms / 1e3:.0f} s ({100 * model_ms / both:.1f}%), tools {tool_ms / 1e3:.0f} s ({100 * tool_ms / both:.1f}%)")
    print(f"cargo checks: {count['checks', 'n']} calls, {count['checks', 'ms'] / 1e3:.0f} s")
    rep = sum(again.values())
    in_sessions = len({run for run, _, _ in again})
    print(f"run again on untouched files: {len(again)} calls, {rep / 1e3:.0f} s, {100 * rep / tool_ms:.1f}% of tool time, in {in_sessions} sessions")
    for name in ("next turn", "same script", "same but its last filter"):
        print(f"  of them {name}: {count[name, 'n']} calls, {count[name, 'ms'] / 1e3:.0f} s")

    # Rule C2 (packet PIN-1's read of it): what running a turn's read-only calls side by side could save at most. A
    # turn counts when it has two or more calls and every one leaves the files alone (a shell script that only reads,
    # or a call of another tool, taken as read-only: the case most favourable to C2). Its saving is the sum of its
    # calls' times less the longest. "no cargo" leaves out turns with a cargo check, which share one build lock.
    for name, allow_cargo in (("any read-only call", True), ("no cargo check", False)):
        turns, saved = 0, 0
        for run in runs:
            by_turn = collections.defaultdict(list)
            for (turn, i), (ms, _) in tool[run].items():
                by_turn[turn].append((ms, scripts.get((run, turn, i))))
            for calls in by_turn.values():
                reads = all(sc is None or (leaves_files(sc) and (allow_cargo or not checks(sc))) for _, sc in calls)
                if len(calls) > 1 and reads:
                    turns += 1
                    saved += sum(ms for ms, _ in calls) - max(ms for ms, _ in calls)
        print(f"C2 side by side, {name}: {turns} turns, at most {saved} ms saved, {100 * saved / both:.4f}% of all time")
    multi = sum(1 for t in tool.values() for k in {tu for tu, _ in t} if sum(1 for tu, _ in t if tu == k) > 1)
    turns_all = sum(len({tu for tu, _ in t}) for t in tool.values())
    print(f"turns with a tool call: {turns_all}, with two or more: {multi}")

    def spent(run, reuse, faster, ahead):
        """One session's milliseconds under a change; `ahead`: tools of a turn beside the next turn's request."""
        t = collections.Counter()
        for (turn, i), (ms, _) in tool[run].items():
            t[turn] += 0 if reuse and (run, turn, i) in again else ms
        m = {turn: ms / faster for turn, ms in model[run].items()}
        total, m_all, t_all = sum(m.values()) + sum(t.values()), sum(m.values()), sum(t.values())
        if ahead == "one":
            return total - sum(min(t[k], m.get(k + 1, 0)) for k in t)
        return max(m_all, t_all) if ahead == "any" else total

    was = [spent(r, False, 1, None) for r in runs]
    print("calculated, had it been so in every session (whole corpus, median session):")
    for name, change in (
        ("no check run again on untouched files", (True, 1, None)),
        ("model twice as fast", (False, 2, None)),
        ("one step planned ahead, every guess right", (False, 1, "one")),
        ("any number planned ahead, every guess right", (False, 1, "any")),
        ("no check again, model twice as fast", (True, 2, None)),
        ("no check again, one step ahead", (True, 1, "one")),
        ("no check again, model twice as fast, one ahead", (True, 2, "one")),
    ):
        now = [spent(r, *change) for r in runs]
        print(f"  {name}: {sum(was) / sum(now):.3f}x, {statistics.median(a / b for a, b in zip(was, now)):.3f}x")


if __name__ == "__main__":
    main()
