Provenance: ours, written for packet U-1 (PR-VERIFY-M-1, ONE_MIND.md §6), 2026-12-16. Consumer: the review that block asks for before its first run.

Development of U-1 on texts that are none of the gate's thirteen cases. Nothing here is a result of PR-VERIFY-M-1, and nothing is timed.

- `cases-dev.txt`: eight texts cut from the ids of `evidence/m1/mlx3/held-out/held-c.u32` followed by `held-d.u32` (offset, length): dev-1 (200, 1), dev-13 (101, 13), dev-late (131, 34), dev-60 (170, 60), dev-64 (233, 64), dev-130 (301, 130), dev-1015 (350, 1015), dev-1023 (470, 1023). dev-60 has drafts on two pages; dev-1015 and dev-1023 cross the 1,024 keys at which the attention kernel changes. The runner refuses a file that holds one of the thirteen.
- `cases-small.txt`: dev-13, dev-late and dev-60 of it, for the planted faults.
- `clean/`: `scripts/bench/verify_m_sitting.sh dev` on `cases-dev.txt`, both checkpoints, runs A and B: environment, records, the reader's output. The logits stayed on the M1.
- `faults/`: the planted changes; `engine-faults.txt` is the output of `scripts/bench/tests/verify_m_engine_faults.sh`, `reader-faults.txt` that of `scripts/bench/tests/test_verify_m_read.sh`.
- `engine-faults-first.txt`: the first run of that script, at 16b3db2. It expected MLX's own several-row product to fail at all four widths; it failed at 4, 8 and 16 and passed at 2. `mlx-rows-bits.txt` (`scripts/bench/tests/mlx_rows_bits.py`) says why: for 2 rows MLX runs its one-row kernel, and none of 139 matrices gives another bit; from 3 rows on they do. The script's expectation was corrected for that one width and the whole script run again: `engine-faults.txt`.

`reader-faults.txt` is the rerun with the three faults the certifier added (review `u1-build-R15.txt`).
`reader-mutants.txt` is `scripts/bench/tests/verify_m_reader_mutants.sh`: nine changes to the reader itself, each caught,
with the checks that caught it. As first pushed (e8a3c56) that script handed the mutant's name and text to the test as
its first arguments, so the test stopped on a missing directory and every mutant looked caught, as did no mutant at all.
It now passes the three directories only, requires the unchanged reader to pass first, and counts a mutant as caught only
when a check of the test says FAIL. The reader was not changed.
