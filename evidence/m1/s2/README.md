# S-2: `om-server --engine mlx` on the real model

Provenance: ours. Made on the Apple M1 (8 GB) by `crates/om-server/tests/mlx_server.rs`, 2026-12-15 (local time).
Consumers: ledger row R-033 in ONE_MIND.md, `scripts/repro/all.sh`, `scripts/verify/s2_accept.py`.

Files:

- `4bit-raw.txt`, `8bit-raw.txt`: every prompt, the reply to it alone, its reply in each of the two concurrent
  passes, the replies to R-030's 13 prompts, and the arrival time of every token around the 1,024-token prompt.
- `4bit-report.txt`, `8bit-report.txt`: what the test printed, the replay of the run record included.
- `before-fix/`: the same files from the runs before the fix below. They FAIL, and are kept for that.
- `planted.txt`: faults planted in the code and what the test said.
- `first-step.md`: the length of the first model step of every process behind an earlier MEASURED row.

Take the verdict again, with no Mac and no model:

    python3 scripts/verify/s2_accept.py evidence/m1/s2/4bit-raw.txt . 4bit
    python3 scripts/verify/s2_accept.py evidence/m1/s2/8bit-raw.txt . 8bit

Make the files again (Apple silicon, MLX 0.32.5, the two checkpoints):

    export OM_MLX_ROOT=<site-packages>/mlx OM_MLX_MODEL_4BIT=<dir> OM_MLX_MODEL_8BIT=<dir> OM_S2_REPORT=<out dir>
    cargo test --release -p om-server --features mlx --test mlx_server -- --nocapture --test-threads=1

The 8-bit files are from commit `58f02cb`, the 4-bit files from `d1c347e`; the two differ in tests and the document
checker only, not in served code. The 4-bit run was first taken at `58f02cb` too, with the same replies (sha256
`3c29631dc0575f1d...`) and 2,664 ms to the prompt's first token; its files are in the history at `da08439`. It was replaced because one token came in the same
microsecond as that first token, the test counted it by the nanosecond clock and the raw file could not show it, so
the report said 17 tokens where the file gives 16. The test now computes its report from the recorded microseconds.

The token times are not a benchmark: no thermal gate, no repeats, no other server. The head-to-head is PR-INF-1.

## The fault that byte-equality against solo did not see

In `before-fix/` every concurrent reply equals the reply alone, 200 of 200 at both widths, and yet 3 (4-bit) and 7
(8-bit) of R-030's 13 prompts get other tokens than R-030's run. Each first difference is at a position the float32
reference does not decide, so a rule of "near-ties only" passes it. The cause was not rounding from batching:

- MLX 0.32.5 chooses the chunk of `gated_delta_update` at its first call in the process, 8 if that call has more
  than 8 tokens and 1 otherwise, and keeps it. The two kernels give different bits.
- R-030's process began with a 13-token prompt (chunk 8). The server's began with a short step (chunk 1), and both
  halves of the comparison ran in that one process.

Shown with `parity history` (sandbox/mlx-executor/parity/src/history.rs), 8-bit, logits hash of the second step of
case `one` by the length of the first step the process ran: 6, 7, 8 tokens `9029893e0afbd8ff`; 9, 16, 32, 64, 512,
1024 tokens `716d705277dadb64`. Other pool slots, or the same prompt run twice, change nothing. With MLX's variable
`MLX_GATED_DELTA_CHUNK` set to 1 or to 8 the order of the prompts stops mattering.

The executor now makes the first call itself, with 64 tokens, and refuses the two variables that would replace the
kernel. The test and the verdict script now also require R-030's own 32 tokens wherever the prompt fits one prefill
step (64 tokens), which is how R-030 ran it. Both runs in `before-fix/` fail that.

## The start-up check (H-KERNEL-PIN-01)

That the warm-up settles the kernel is MLX's undocumented behaviour, so it is checked at every start. After the
warm-up the engine runs two fixed inputs, of 1 and 13 tokens, through the checkpoint's first recurrent layer with its
real weights and hashes every bit of the output, the convolution tail and the state. `om-server` compares the hash
with the one pinned beside the checkpoint (`om_server::mlx::PROVEN`) and refuses to serve on any other. It also
refuses an MLX library that is not the version it was built with, and a build on any version but 0.32.5.

| Checkpoint | Pinned answer | With the warm-up call taken out |
|---|---|---|
| 8-bit | `77223f953303d476...` | `c821dba5172dcd57...` |
| 4-bit | `efc9f28742677c91...` | `698061edc496d2b2...` |

Each value came out the same in two processes. The build that gives the pinned answers was then run over R-030's 13
cases in R-030's order (`paged-decode`, both widths): all 26 logits hashes equal those of R-030's run A.

The pins were taken on one Apple M1. Another GPU may give other bits with the same kernel and would be refused; it
needs its own parity row and its own pin.
