#!/usr/bin/env python3
# Provenance: written in this repository for PR-DISTILL-X1 (ONE_MIND.md section 6), 2026-12-29.
"""Everything the minting pilot asks a model, written out as folders.

    mint_x1_tasks.py OUT [--manifest FILE [--full N] [--abstract N] [--chat N]]

Without `--manifest`: the five work tasks, OUT/W1 .. OUT/W5. With it, also
the reading tasks OUT/R01 .. and the chat's prompts OUT/C1/prompts.txt, for
papers picked from the library's manifest by the rule below, and OUT/RUNS.txt,
the runs in the order they are made. OUT/TASKS.txt names every file with its
SHA-256.

A work task's folder holds `task.txt` (what the model is asked) and the files
the run starts from (under `work/`). The check of every work task is the one
command `sh check.sh`, run in the run's work folder: by the model, as the
task says, and by the pilot's driver once the run has closed, whose result is
the acceptance record `om-loop mind enrol --accept` reads.

The papers. A paper the manifest holds out is never picked. The others are
put in the order of SHA-256("om-mint-x1-papers-1" 0x00 paper id). Reading
takes the first N of them that have a full text (`--full`, default 10) and
the first N that have an abstract alone (`--abstract`, default 10); the chat
takes the next N with a full text (`--chat`, default 3). Each reading task
names one paper by its id and title; the chat asks two questions of each of
its papers. Ids and titles are arXiv metadata.

The tasks were written for this pilot on the day above. They are in no
benchmark and in no held-out set of this project, and they hold no text that
is not public here. They are small on purpose: the pilot measures the minting
path (what a run that did checked work leaves in the mind), not the model.
Standard library only. The bytes written are a function of this file alone;
`TASKS.txt` names every file with its SHA-256.
"""
import hashlib
import os
import sys

ASK = (
    "\n\nThe check is the command `sh check.sh`, run in this folder. Run it before you "
    "change anything, and again after every change, until it prints PASS. Do not change "
    "check.sh. When it passes, call finish and say in two sentences what was wrong or "
    "missing and what you did.\n"
)

CHECK_HEAD = "#!/bin/sh\n# The task's check. Prints PASS and exits 0, or says what differs and exits 1.\nfail() { echo \"FAIL: $1\"; exit 1; }\n"


def case(command, want):
    """One line of a check: the command's output must be exactly `want`."""
    return (
        f"got=$({command} 2>&1) || fail \"{command.replace(chr(34), chr(39))} exited $?\"\n"
        f"[ \"$got\" = \"{want}\" ] || fail \"{command.replace(chr(34), chr(39))}: expected {want}, got $got\"\n"
    )


TASKS = {
    "W1": {
        "task": "The file median.py prints the median of the numbers given as its arguments. Its check fails.",
        "files": {
            "median.py": (
                "import sys\n\n"
                "def median(values):\n"
                "    ordered = sorted(values)\n"
                "    return ordered[len(ordered) // 2]\n\n"
                "if __name__ == \"__main__\":\n"
                "    print(median([float(a) for a in sys.argv[1:]]))\n"
            ),
            "check.sh": CHECK_HEAD
            + case("python3 median.py 3 1 2", "2.0")
            + case("python3 median.py 4 1 3 2", "2.5")
            + case("python3 median.py 10 20", "15.0")
            + case("python3 median.py 7", "7.0")
            + "echo PASS\n",
        },
    },
    "W2": {
        "task": (
            "Write rle.py. `python3 rle.py encode TEXT` prints the run-length form of TEXT: each run of one "
            "character as its length followed by the character, so `aaabcc` gives `3a1b2c`. "
            "`python3 rle.py decode FORM` prints the text again. TEXT holds letters only."
        ),
        "files": {
            "check.sh": CHECK_HEAD
            + case("python3 rle.py encode aaabcc", "3a1b2c")
            + case("python3 rle.py encode z", "1z")
            + case("python3 rle.py encode aaaaaaaaaaaab", "12a1b")
            + case("python3 rle.py decode 3a1b2c", "aaabcc")
            + case("python3 rle.py decode 12a1b", "aaaaaaaaaaaab")
            + "echo PASS\n",
        },
    },
    "W3": {
        "task": (
            "The file wordfreq.py reads text on standard input and prints each word with its count, most "
            "frequent first and words of equal count in alphabetical order, one `word count` pair a line. "
            "Words that differ only in letter case are one word, printed in lower case. Its check fails."
        ),
        "files": {
            "wordfreq.py": (
                "import sys\n\n"
                "counts = {}\n"
                "for word in sys.stdin.read().split():\n"
                "    counts[word] = counts.get(word, 0) + 1\n"
                "for word in sorted(counts, key=lambda w: counts[w], reverse=True):\n"
                "    print(word, counts[word])\n"
            ),
            "sample.txt": "The cat saw the dog\nthe Dog saw a bird\n",
            "check.sh": CHECK_HEAD
            + "want='the 3\ndog 2\nsaw 2\na 1\nbird 1\ncat 1'\n"
            + "got=$(python3 wordfreq.py < sample.txt 2>&1) || fail \"wordfreq.py exited $?\"\n"
            + "[ \"$got\" = \"$want\" ] || fail \"expected the lines: $want; got: $got\"\n"
            + "echo PASS\n",
        },
    },
    "W4": {
        "task": (
            "Write roman.py. `python3 roman.py to N` prints the Roman numeral of the whole number N, 1 to 3999, "
            "in the usual subtractive form (4 is IV, 9 is IX, 40 is XL, 90 is XC, 400 is CD, 900 is CM). "
            "`python3 roman.py from NUMERAL` prints the number."
        ),
        "files": {
            "check.sh": CHECK_HEAD
            + case("python3 roman.py to 4", "IV")
            + case("python3 roman.py to 1994", "MCMXCIV")
            + case("python3 roman.py to 3999", "MMMCMXCIX")
            + case("python3 roman.py from XLII", "42")
            + case("python3 roman.py from MMXXVI", "2026")
            + "n=1\nwhile [ $n -le 3999 ]; do\n"
            + "  r=$(python3 roman.py to $n) || fail \"to $n exited $?\"\n"
            + "  b=$(python3 roman.py from \"$r\") || fail \"from $r exited $?\"\n"
            + "  [ \"$b\" = \"$n\" ] || fail \"$n became $r became $b\"\n"
            + "  n=$((n + 397))\ndone\n"
            + "echo PASS\n",
        },
    },
    "W5": {
        "task": (
            "The file merge.py reads intervals as `start-end` arguments, whole numbers with start not above "
            "end, and prints them merged: intervals that overlap or touch become one, and the result is in "
            "ascending order, separated by spaces. Its check fails, for more than one reason."
        ),
        "files": {
            "merge.py": (
                "import sys\n\n"
                "def merge(intervals):\n"
                "    merged = []\n"
                "    for start, end in intervals:\n"
                "        if merged and start < merged[-1][1]:\n"
                "            merged[-1] = (merged[-1][0], end)\n"
                "        else:\n"
                "            merged.append((start, end))\n"
                "    return merged\n\n"
                "if __name__ == \"__main__\":\n"
                "    pairs = [tuple(int(n) for n in a.split(\"-\")) for a in sys.argv[1:]]\n"
                "    print(\" \".join(f\"{s}-{e}\" for s, e in merge(pairs)))\n"
            ),
            "check.sh": CHECK_HEAD
            + case("python3 merge.py 1-3 2-5 8-9", "1-5 8-9")
            + case("python3 merge.py 1-2 2-4", "1-4")
            + case("python3 merge.py 8-9 1-3 2-5", "1-5 8-9")
            + case("python3 merge.py 1-10 2-3 11-12", "1-10 11-12")
            + "echo PASS\n",
        },
    },
}


READ = (
    "The library holds the paper {paper}, \"{title}\". Call `paper` with the id `index` to see "
    "which of its texts the library has, then read every text of this paper with `paper`. "
    "For each claim of the paper that a reader could use by itself (a result, a method, a limit, "
    "a number with its condition), call `cite` with the text's id, a quote of at least 40 "
    "characters copied exactly from one line of that text, and one sentence of your own that the "
    "quote supports and that says nothing the quote does not say. Cite at most 12 statements, "
    "all from this paper. Then call finish and say how many statements the library accepted.\n"
)

CHAT = (
    "Open the paper {paper} in the library, \"{title}\", and tell me in three sentences what it "
    "claims. Record each sentence with the cite call, with the paper's own words as the quote.",
    "What does that paper itself say limits its result? Record it with the cite call, or say "
    "that the text you read names no limit.",
)


def picked(manifest, full, abstract, chat):
    """The papers of the pilot from a library's manifest: (reading, chat), each a list of (id, title)."""
    texts, titles, held = set(), {}, set()
    with open(manifest, encoding="utf-8") as handle:
        first = handle.readline().rstrip("\n")
        if first != "om-papers 1":
            sys.exit(f"mint_x1_tasks: {manifest}: the first line is not `om-papers 1`")
        for line in handle:
            word, _, rest = line.rstrip("\n").partition(" ")
            if word == "text":
                texts.add(rest.split(" ")[0])
            elif word == "title":
                paper, _, title = rest.partition(" ")
                titles[paper] = title
            elif word == "held-out":
                held.add(rest)
            else:
                sys.exit(f"mint_x1_tasks: {manifest}: a line begins `{word}`")
    key = lambda paper: hashlib.sha256(b"om-mint-x1-papers-1\x00" + paper.encode("utf-8")).hexdigest()
    order = sorted((p for p in titles if p not in held), key=key)
    with_full = [p for p in order if f"{p}/full" in texts]
    alone = [p for p in order if f"{p}/full" not in texts and f"{p}/abstract" in texts]
    if len(with_full) < full + chat or len(alone) < abstract:
        sys.exit(
            f"mint_x1_tasks: {manifest}: {len(with_full)} papers with a full text and {len(alone)} "
            f"with an abstract alone, {full + chat} and {abstract} wanted"
        )
    reading = with_full[:full] + alone[:abstract]
    return [(p, titles[p]) for p in reading], [(p, titles[p]) for p in with_full[full : full + chat]]


def main(argv):
    usage = "usage: mint_x1_tasks.py OUT [--manifest FILE [--full N] [--abstract N] [--chat N]]"
    if len(argv) < 2 or len(argv) % 2:
        sys.exit(usage)
    out, options = argv[1], dict(zip(argv[2::2], argv[3::2]))
    if set(options) - {"--manifest", "--full", "--abstract", "--chat"} or (options and "--manifest" not in options):
        sys.exit(usage)
    if os.path.exists(out):
        sys.exit(f"mint_x1_tasks: {out} exists")
    folders, runs = {}, []
    if "--manifest" in options:
        count = lambda name, default: int(options.get(name, default))
        reading, chat = picked(options["--manifest"], count("--full", 10), count("--abstract", 10), count("--chat", 3))
        for n, (paper, title) in enumerate(reading, 1):
            folders[f"R{n:02d}"] = {"task.txt": READ.format(paper=paper, title=title)}
            runs.append(f"read R{n:02d} {paper}")
        prompts = [CHAT[0].format(paper=paper, title=title) for paper, title in chat]
        folders["C1"] = {"prompts.txt": "".join(f"{first}\n{CHAT[1]}\n" for first in prompts)}
    for name in sorted(TASKS):
        task = TASKS[name]
        folders[name] = {"task.txt": task["task"] + ASK}
        folders[name].update({f"work/{path}": text for path, text in task["files"].items()})
        runs.append(f"work {name}")
    if "C1" in folders:
        runs.append("chat C1 " + " ".join(paper for paper, _ in chat))
        folders["."] = {"RUNS.txt": "om-mint-x1-runs 1\n" + "".join(f"{run}\n" for run in runs)}
    lines = ["om-mint-x1-tasks 1"]
    for name in sorted(folders):
        for path in sorted(folders[name]):
            full = os.path.normpath(os.path.join(out, name, path))
            os.makedirs(os.path.dirname(full), exist_ok=True)
            data = folders[name][path].encode("utf-8")
            with open(full, "wb") as handle:
                handle.write(data)
            lines.append(f"file {os.path.relpath(full, out)} {hashlib.sha256(data).hexdigest()} {len(data)}")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out, "TASKS.txt"), "w", encoding="utf-8") as handle:
        handle.write(text)
    print(f"folders {len(folders) - ('.' in folders)} listing sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()}")


if __name__ == "__main__":
    main(sys.argv)
