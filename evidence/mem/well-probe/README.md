# Tile addresses and offline memory lookup

This experiment tests the two-part address proposed for memory tiles.
The [Rust codec](../../../crates/om-reuse/src/memory_tile.rs) represents an
exact walk and local coordinates. It leaves the choice of chart, the six
corner labels and the face transitions to the caller. Two different walks
may identify the same geometric location. There is no group reduction,
canonical Whitehead tessellation or cross-chart distance in this experiment.

## Address format

The first byte is version 1. A little-endian u32 counts crossings. Eight
possible faces take three bits each, least significant bits first, with zero
padding in the last byte. The count distinguishes walks ending in zeroes.
One tag selects the body.

| Tag | Payload in little-endian order |
| --- | --- |
| 0 | Three signed Q1.31 coordinates in the bounded middle |
| 1–6 | A signed i32 octave, two signed i64 sheet cells and three unsigned 32-bit fractions |

For height h in a local upper half space, the octave is floor(log2 h).
Read it directly from the binary64 exponent so that a height just below
a power of two stays in its own octave. The unit is two to that power.
Divide x and y by the unit and take the floor for the cell. Store their
fractions and h/unit minus one by truncation to 32 fractional bits.
For normal input and exact arithmetic, the coordinate error is less than
one unit divided by 2^32. Decoding to f64 may lose low bits in large cells.
The codec rejects nonfinite inputs, nonnormal heights and cell overflow.
The middle constructor checks numeric range only.

Two points in the same tile and well can be shifted to a common octave.
The highest differing bit of either cell coordinate gives the number of
additional parent shifts. Opposite sides of the origin have no common
finite parent on this grid. This is an address hierarchy, independent of
confidence or evidence that a recalled trajectory is correct.

## Reproduction

From the repository root with Python 3, Rust and a checkout containing the
pinned code graph, run

```sh
python3 scripts/bench/well_paths.py > /tmp/well-paths
cargo test --locked -p om-reuse
CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo rustc --locked -p om-reuse -- -C opt-level=3
target/debug/om-reuse well-probe 63cf4f1705c90228f81d961614a49210c85b9b75d89a5e828a2ae6fddcbc45ce /tmp/well-paths
```

The extractor reads recorded arguments. It never runs the commands. Each
session, call ID and Rust path triple contributes one mention. A mention
does not guarantee a read. The historical tasks and this graph refer to
different snapshots. Coverage counts mentions, including repeated files.

The experiment fits each K-CODE component with at least 11 files under
crates/ separately via mem2c's embed_dim(3,3). Each query excludes itself.
A single chart is used for each fit. The benchmark assigns corner zero
locally. It measures both the original chart and the encode/decode round
trip of the well coordinates. Path identity and wire format are tested
separately. There are no changes to served memory or preregistered arms.

For a fixed query, upper-half-space hyperbolic distance increases with
squared Euclidean separation divided by candidate height. Group by octave
and recursively split the sheets. Squared distance to a bounding box
divided by maximum height bounds this score below. Prune only when the
bound is strictly worse than the tenth hit. Equal scores use file ID.
The probe aborts on any index versus scan discrepancy for either precision.
It separately reports changes in ordered IDs caused by quantization and
differences from the original Lorentz formula.

The raw run includes 20 rotations per query, with top-ten selection timed
for scan and index on the original chart. BFS only computes graph distances.
Timings exclude graph fitting, lookup of paths, uncovered queries, codec and
tree construction. Heap estimates count retained tree vector capacities.
This was a shared Linux CPU with concurrent work, rustc 1.101.0, optimized
binary crate and development dependencies. Do not use this run as a latency
or energy claim.

## Observed results

[Raw counters](run.txt) cover 19 components, 407 of 558 linked files.
Two fits reached their iteration ceiling. The geometric quality of the
embeddings is an open question even where indexing is exact.

| Query set | Covered | Scan candidates | Index candidates | Changed top-ten lists after quantization |
| --- | ---: | ---: | ---: | ---: |
| Read-only sessions | 732 / 1,302 | 23.1 | 21.5 | 0 |
| Refactoring sessions | 946 / 2,158 | 31.2 | 23.9 | 0 |
| All eligible files | 407 / 407 | 26.8 | 21.4 | 0 |

Both index checks matched the corresponding exhaustive scan. Ordered IDs
also agreed with the Lorentz calculation. These observations are workload
specific. Quantization can merge close points, so it cannot guarantee
exact floating-point ordering for arbitrary inputs. Retain the direct
scan on small components and a fallback for uncovered paths.

## Recall across recorded sessions

From the repository root, build the binary and run the offline evaluation.

```sh
cargo build --locked -p om-reuse
python3 scripts/bench/tit/tiled_recall.py /tmp/trajectories.csv
```

[Per-window results](trajectories.csv) use the first 72 corpus-c3 sessions
as memory and the remaining 24 as queries, matching the all-observed control
in [the dream pilot](../../../scripts/bench/tit/DREAM.md). Each four-tool
or longer prefix predicts the next three tool names. The two task families
have separate indices of 1,150 and 1,133 prefixes. Both vote variants
exclude the earlier session marked as failing checks. No test-session
outcome, continuation or command argument enters the index.

The chart here is a heuristic. For each of the latest twelve known calls,
halve the previous sheet coordinates and add half the indicator for shell
and file read respectively. Set height to the inverse square root of the
prefix length. Rust receives two arrays of points in a JSON pair via
`well-probe --recall PREFIX_JSON`. Only the bank gets indexed. Every query
checks the quantized index against a quantized scan and compares ordered
IDs with the original f64 scan. Each of the ten retrieved indices can
supply one vote, limited to the closest prefix per session. Vote ties
use lexical order. Timing the validation process includes both full scans.

| Exact three-tool hits | All 710 | Excluding 362 shell triples |
| --- | ---: | ---: |
| Last four tools, direct recall | 314 | 28 |
| Well lookup, outcome weights | 328 | 33 |
| Well lookup, equal weights | 334 | 30 |
| Direct, then well lookup on a miss | 320 | 30 |
| Direct, then shorter suffix | 318 | 30 |
| Direct, then shell triple | 319 | 28 |
| Always shell triple | 362 | 0 |

The well index examined 157,947 of 809,513 possible candidates. All 710
ordered results agreed with both scans. The weighted method gained 20 hits
on split tasks and lost six on deduplication. Relative to direct recall
it won 11 sessions, lost ten and tied three. A descriptive paired bootstrap
of sessions gives a 95% percentile interval from −1.53 to +5.85 percentage
points for the pooled hit-rate difference (Python Random(17), 5,000 draws,
24 sessions with replacement per draw, indices 125 and 4874). These windows
overlap and the split has been examined repeatedly. The data do not establish
superior prediction or any engineering-task quality gain.
