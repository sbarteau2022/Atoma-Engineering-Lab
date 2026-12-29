"""Reads the engine's own lines of a run of `step_inproc.sh pass` (PR-PASS-M1, evidence/metal4/pass-m1/PREREG.txt).
Provenance: written in this repository, 2026-12-28. Standard library only.
One row a file and a count of rows in a pass: the median of each clock over the passes after the 32nd of that count,
their sum, and the host's CPU time as a part of it. A pass of one row is the engine's single-sequence step, whose
`eval_ms` is its encode and wait together.
Usage: python3 -I step_pass_read.py <dir of files of RT_PROFILE lines>"""
import os
import statistics
import sys

FIELDS = ["build_ms", "encode_ms", "wait_ms", "writeback_ms", "host_cpu_ms", "graph_nodes"]


def fields(line):
    return dict(p.split("=", 1) for p in line.split()[1:] if "=" in p)


for name in sorted(os.listdir(sys.argv[1])):
    if not name.endswith(".txt"):
        continue
    by_rows = {}
    for line in open(os.path.join(sys.argv[1], name)):
        f = fields(line)
        if "rows_in_one_pass" in f:
            by_rows.setdefault(int(f["rows_in_one_pass"]), []).append(f)
        elif f.get("L") == "1":
            by_rows.setdefault(1, []).append(f)
    assert by_rows, f"{name} holds no pass"
    for rows in sorted(by_rows):
        steady = by_rows[rows][32:]
        if len(steady) < 32:
            continue  # the passes while streams join or leave
        med = {k: statistics.median(float(f[k]) for f in steady) for k in FIELDS}
        parts = med["build_ms"] + med["encode_ms"] + med["wait_ms"] + med["writeback_ms"]
        print(f"{name[:-4]:12} rows {rows}  passes {len(steady):4}  build {med['build_ms']:6.2f}  encode {med['encode_ms']:6.2f}  "
              f"wait {med['wait_ms']:6.2f}  write-back {med['writeback_ms']:5.2f}  sum {parts:6.2f} ms  "
              f"host CPU {med['host_cpu_ms']:6.2f} ms ({med['host_cpu_ms'] / parts:.2f} of the sum)  nodes {med['graph_nodes']:.0f}  "
              f"ahead taken {sum(f.get('ahead_hit') == '1' for f in steady)}")
        if all("sdpa_host_ms" in f for f in steady):  # PR-ATTN-SETUP: the host's time in attention, inside build
            attn = statistics.median(float(f["attn_host_ms"]) for f in steady)
            sdpa = statistics.median(float(f["sdpa_host_ms"]) for f in steady)
            print(f"{'':12} rows {rows}  attention host {attn:6.3f} ms ({attn / parts:.4f} of the sum)  "
                  f"of it paged_sdpa_streams {sdpa:6.3f} ms ({sdpa / parts:.4f} of the sum)")
