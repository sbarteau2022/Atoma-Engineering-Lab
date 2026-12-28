# om-core: SITREP

Crate 9 of the sweep. Written 2026-12-27 on `0dcbe35c`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph of the crate and its callers, as main stood then: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-core/PREREG.txt`.

**Goal.** A record that cannot be read as saying more, or less, than what ran; no code without a caller; the same bytes on any machine.
**Dependents.** om-drive (writes and replays logs), om-seal (reads them), om-server (attaches identities), om-discover (tests).

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| COR-1 | high | `replay::compare` calls two different logs equal once their entries were given away (`take_frames`); `steps_of` and `request` read such a log in part without saying so | only `encode` asks `whole()` | P1 |
| COR-2 | low | above 65,536 refused steps `finish` seals a receipt its own reader refuses | the refusals list alone is not bounded where it grows | P1 |
| COR-3 | medium | run files hold prompt token ids and are readable by every account; the folder is not synced; a failed write leaves a part file that blocks the next try | three hand-written `write_new` | P4 |
| COR-4 | medium | a log read back can be recorded into without its kernels, which its own reader then refuses | a read log is the same type and state as one being written | P1 |
| COR-5 | low | `verify_page`, `verify_state` have no caller; the restore store checks its own bytes by digest and is emptied when opened | superseded by `om-drive` `restore.rs` | P2 |
| COR-6 | low | `metric`, `kinds`, `read_verified`: tests only. No executor reports the bytes `metric` divides, and it holds the crate's one float division | built before its data | P1 |
| COR-7 | low | `ir.rs` is 4,537 lines for four records | grew by packet | P3 |
| COR-8 | low | `log.rs` has its own byte cursor beside `om_ir::reader::Reader` | written before the shared one | P1 |
| COR-11 | high | `mlx_engine` accepts an identity that names an adapter, or the CPU reference's numeric profile, or another norm epsilon, softcap, tying or rope scaling, and runs the plain checkpoint under it | it compares layers, vocabulary and hidden size only | P2 |

**Math.** Whole numbers only, all widths stated, little endian. Floats are carried as `f32` bits and never computed with once COR-6 is out.
The certificate is the pinned digests, run on x86-64, ARM64 and a big-endian machine; the engine refuses to compile for 32 bits.

**Rules for every packet.** Root cause first; a failing test before the fix; no recorded byte changes (`tests/digests.rs` stays as it is);
smallest code that does it; nothing without a caller; stay in the packet's files; do not push.

**After the review (2026-12-27).** COR-11 was only half closed and a tenth finding came of it, COR-12: `evidence/crate-audit/om-core/review-1.txt`.
Rules the next crate can copy: a certified crate denies `clippy::float_arithmetic` (text alone does not show a type); a refusal that
compares two things says what it does with an unknown one; a limit has a test on it and one past it.
