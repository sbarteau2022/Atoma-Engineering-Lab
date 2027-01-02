# om-times: SITREP

Crate audit, set H, stage 1. Written on `f79a6b8e`.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-times/PREREG.txt`.

**Goal.** The one format of `times.log`: clock readings beside a record, never in it (packet TAP, §8.4.64; version 2, STEP-LEDGER).
**Dependents.** om-drive and om-harness-model and om-ple write; om-seal, om-report and om-task read.
**Compatibility.** The bytes of versions 1 and 2.
**Trust boundary.** A log read back may be damaged, edited or replaced.

| Id | Severity | Finding and proof | Root cause |
|---|---|---|---|
| TIM-1 | medium | `read`: a pipe holds it for ever (no answer in 3 s); a link is followed to another folder's log; a 1 GiB file of zeros is read whole (peak 1.03 GB) before its header is looked at | `fs::read` with no look at the file and no bound |
| TIM-2 | medium | One byte changed in the length of frame 2 of 1,001: `decode` answers `Ok` with 1 frame, `torn = 92992`, and calls it a cut. om-seal and om-task refuse an unclosed log of a closed run; `om-report times` looks at neither | a length past the end is taken as a kill's cut without asking whether the frame is whole inside what is left |
| TIM-3 | low | The module says its frame is that of `om_gate`'s decision log and of `edge.log`; `edge.log` digests every byte before a frame and has no length field | text |
| TIM-4 | cleanup | Writer, reader, chain rule, cut rule, field cursor and wall clock are written twice, here and in om-energy | the second log was copied from the first |

**Measured** (release, shared 4-core machine): one call frame 0.6 us with no piece, 1.8 us with 100, 10.8 us with 1,000, 113 us with 10,000; a clock reading and push 42 ns; the server's three frames of a step with 8 streams 1.8 us and 443 bytes. A full disk: the writer keeps the first error and answers it from then on; 704 frames read back with the 9 torn bytes counted and the log not closed. No float, no unsafe. The clock is monotonic; the wall clock is in the header only.
**Recorded logs.** 74 of the 78 files named `times.log` in the repository decode, all closed, none torn, the largest 88,319 bytes; the other 4 (`evidence/kaggle/res-run*/5-res-times.log`) are a program's console text.
**Kept.** Version 1 reading, every frame kind, `Writer::check`.
**Open for the owner.** The largest log a reader takes (a long server run grows without end: 443 bytes a step).
