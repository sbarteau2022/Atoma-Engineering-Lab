#!/usr/bin/env python3
"""PR-MEM-3 sampled-mode reading, second implementation (packet K-1).

Provenance: written for this repository from the frozen block PR-MEM-3 and its
Amendment 1 in ONE_MIND.md section 6, without reading or porting the Rust of
crates/om-bench. Only the printed line layout of `om-bench mem3 measure` is
taken from the crate, because the two outputs are compared as text. It is a
check on the Rust tool, not a part of it. Outside the model boundary.

Standard library only (hashlib, itertools, sys, pathlib). No numpy. It differs
from the Rust on purpose: distances come from Floyd-Warshall (the Rust runs a
breadth-first search from every node), the node draw takes the bit length of
n - 1 (the Rust counts leading zeros), and the means are formed from Python
integers before the two divisions.

What it does, from the definitions:
  1. Reads the edge file: line 1 `om-edges 1`, line 2 `nodes N`, then `u v`
     lines with u < v in ascending order, the file ending in exactly one
     newline. Anything else stops it with a message.
  2. Takes the largest connected component (lowest node first on a tie) and
     its all-pairs shortest-path lengths.
  3. The four-point value of four distinct nodes is half of (largest sum
     minus middle sum) of the three pairings d(x,y)+d(u,v), d(x,u)+d(y,v),
     d(x,v)+d(y,u). h of a batch = (mean four-point value) / (mean distance
     over all pairs of the component).
  4. If C(n,4) is at most 100,000 every quadruple is taken once and the twenty
     values are equal. Otherwise twenty batches of 100,000 quadruples. The seed
     of batch b is the first 8 bytes, little-endian, of SHA-256(the 32 bytes
     of the file's SHA-256 followed by b as 8 little-endian bytes). The
     generator is SplitMix64. A node index in [0, n) is the top k bits of one
     output, k the bit length of n - 1, drawn again while it is >= n. A
     quadruple with a repeated node is drawn again whole.
  5. Prints the measurement block and compares it to a reading file.

Usage: python3 -B scripts/verify/mem3_sample.py [edge file [reading file]]
Defaults: the committed graph and reading under crates/om-bench/tests/data/.
Exit status: 0 the printed text equals the reading file, 1 it differs,
2 the edge file or the reading file is refused or unreadable.
"""

import hashlib
import itertools
import sys
from pathlib import Path

MASK = (1 << 64) - 1
BATCHES = 20
BATCH_SIZE = 100_000

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "crates" / "om-bench" / "tests" / "data"
DEFAULT_EDGES = DATA / "tree63_chords.edges"
DEFAULT_READING = DATA / "tree63_chords.reading.txt"


class Refused(Exception):
    pass


def parse(raw):
    """Return (nodes, sorted edge list) or raise Refused naming the cause."""
    if b"\r" in raw:
        raise Refused("a carriage return is in the file")
    if not raw.endswith(b"\n"):
        raise Refused("the file does not end in a newline")
    if raw.endswith(b"\n\n"):
        raise Refused("the file ends in two or more newlines")
    lines = raw[:-1].split(b"\n")
    if len(lines) < 2 or lines[0] != b"om-edges 1":
        raise Refused("line 1 is not `om-edges 1`")
    head = lines[1].split(b" ")
    if len(head) != 2 or head[0] != b"nodes" or not head[1].isdigit():
        raise Refused("line 2 is not `nodes <N>`")
    n = int(head[1])
    if n == 0:
        raise Refused("nodes 0")
    edges = []
    for k, line in enumerate(lines[2:], start=3):
        parts = line.split(b" ")
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            raise Refused("line %d is not `u v`" % k)
        u, v = int(parts[0]), int(parts[1])
        if not u < v:
            raise Refused("line %d does not have u < v" % k)
        if v >= n:
            raise Refused("line %d names a node out of range" % k)
        if edges and (u, v) <= edges[-1]:
            raise Refused("line %d is out of order or a duplicate" % k)
        edges.append((u, v))
    return n, edges


def largest_component(n, edges):
    """Members (ascending) of the largest component; the lowest node wins a tie."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[max(ru, rv)] = min(ru, rv)
    groups = {}
    for x in range(n):
        groups.setdefault(find(x), []).append(x)
    best = None
    for root in sorted(groups):
        if best is None or len(groups[root]) > len(best):
            best = groups[root]
    return best


def all_pairs(members, edges):
    """Floyd-Warshall over the component; returns an n-by-n list of lists."""
    n = len(members)
    index = {g: i for i, g in enumerate(members)}
    inf = 10**9
    d = [[inf] * n for _ in range(n)]
    for i in range(n):
        d[i][i] = 0
    comp_edges = 0
    for u, v in edges:
        if u in index and v in index:
            d[index[u]][index[v]] = 1
            d[index[v]][index[u]] = 1
            comp_edges += 1
    for k in range(n):
        dk = d[k]
        for i in range(n):
            dik = d[i][k]
            if dik == inf:
                continue
            di = d[i]
            for j in range(n):
                if dik + dk[j] < di[j]:
                    di[j] = dik + dk[j]
    return d, comp_edges


def splitmix64(seed):
    state = seed & MASK
    while True:
        state = (state + 0x9E3779B97F4A7C15) & MASK
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        yield z ^ (z >> 31)


def node_draw(gen, n):
    k = (n - 1).bit_length()
    if k == 0:
        return 0
    while True:
        r = next(gen) >> (64 - k)
        if r < n:
            return r


def batch_seed(digest, b):
    out = hashlib.sha256(digest + b.to_bytes(8, "little")).digest()
    return int.from_bytes(out[:8], "little")


def doubled_four_point(d, x, y, u, v):
    sums = sorted((d[x][y] + d[u][v], d[x][u] + d[y][v], d[x][v] + d[y][u]))
    return sums[2] - sums[1]


def rust_float(x):
    """Shortest round-trip decimal, written the way the Rust crate prints an f64."""
    r = repr(x)
    if "e" in r or "n" in r:
        raise ValueError("unexpected float form " + r)
    return r[:-2] if r.endswith(".0") else r


def measure(raw):
    n_file, edges = parse(raw)
    digest = hashlib.sha256(raw).digest()
    members = largest_component(n_file, edges)
    n = len(members)
    if n < 4:
        raise Refused("the component has %d nodes" % n)
    d, comp_edges = all_pairs(members, edges)
    sum_d = sum(d[i][j] for i in range(n) for j in range(i + 1, n))
    diameter = max(d[i][j] for i in range(n) for j in range(i + 1, n))
    pairs = n * (n - 1) // 2
    mean_d = float(sum_d) / float(pairs)
    total = n * (n - 1) * (n - 2) * (n - 3) // 24
    h = []
    largest = 0
    if total <= BATCH_SIZE:
        acc = 0
        for x, y, u, v in itertools.combinations(range(n), 4):
            q = doubled_four_point(d, x, y, u, v)
            acc += q
            largest = max(largest, q)
        h = [(float(acc) / (2.0 * total)) / mean_d] * BATCHES
        mode, per_batch = "enumeration", total
    else:
        for b in range(1, BATCHES + 1):
            gen = splitmix64(batch_seed(digest, b))
            acc = 0
            for _ in range(BATCH_SIZE):
                while True:
                    q4 = [node_draw(gen, n) for _ in range(4)]
                    if len(set(q4)) == 4:
                        break
                q = doubled_four_point(d, *q4)
                acc += q
                largest = max(largest, q)
            h.append((float(acc) / (2.0 * BATCH_SIZE)) / mean_d)
        mode, per_batch = "sample", BATCH_SIZE
    out = [
        "om-bench mem3 measure 1",
        "edge_file_sha256 " + digest.hex(),
        "nodes %d" % n_file,
        "edges %d" % len(edges),
        "component_nodes %d" % n,
        "component_edges %d" % comp_edges,
        "diameter %d" % diameter,
        "mean_distance " + rust_float(mean_d),
        "largest_four_point " + rust_float(largest / 2.0),
        "batches %d per_batch %d mode %s" % (BATCHES, per_batch, mode),
    ]
    for i, value in enumerate(h, start=1):
        out.append("batch %d h %s" % (i, rust_float(value)))
    return "\n".join(out) + "\n", mode


def main(argv):
    edges_path = Path(argv[1]) if len(argv) > 1 else DEFAULT_EDGES
    reading_path = Path(argv[2]) if len(argv) > 2 else DEFAULT_READING
    try:
        raw = edges_path.read_bytes()
        pinned = reading_path.read_text(encoding="utf-8")
    except OSError as e:
        print("unreadable: %s" % e)
        return 2
    try:
        text, mode = measure(raw)
    except Refused as e:
        print("refused: %s" % e)
        return 2
    if text == pinned:
        print("AGREE: %s mode, %d lines equal to %s" % (mode, text.count("\n"), reading_path.name))
        for line in text.splitlines():
            if line.startswith("batch ") and " h " in line:
                print(line)
        return 0
    print("DIFFER: this implementation printed\n" + text + "the reading file holds\n" + pinned)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
