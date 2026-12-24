# History growth and the hashed-log lifecycle (HIST-0, 2026-12-24)

Asked by Stewart, 2026-12-24 04:08Z: keep everything we save (as training data, traceability, observability) without the saving overwhelming a consumer's or an enterprise's hardware, since he expects it to compound exponentially. This is measurement and a design for him to decide on. Nothing is built.

Code: `measure.py` (the exact cells that ran). Tables: `sessions.csv` (one row per recorded harness session), `turns.csv` (one row per turn), `lossless.csv` (lossless encoding per session).

## 1. What was measured

Every recorded run in the repository that has its raw bytes:

| Source | What it is | Runs | Turns per run (median / max) | Bytes as stored |
|---|---|---|---|---|
| `evidence/mem/corpus-c1` | om-loop code sessions through the relay (Beam) | 24 | 20 / 48 | 48.8 MB |
| `evidence/mem/corpus-c2` | same, 96 sessions | 96 | 16 / 30 | 378.6 MB |
| `evidence/mem/corpus-c3` | Beam refactor sessions (incl. 6-turn outage sessions) | 183 | 25 / 94 | 1,185.0 MB |
| `evidence/harness/har1-api/live-1,2` | PR-HAR-1 pilot, Beam and Nemotron | 183 | 12-18 / 64 | 180.3 MB |
| `evidence/m1/ts1c/fd0e237/runs/P-4bit` | one om-server run record (5 logs + manifest) | 1 | 8,282 engine steps | 13.4 MB |

All 486 harness sessions together: **1,792.7 MB stored.**

## 2. What the growth looks like

**It is not exponential, and nothing compounds across runs today.** Each run writes its own files and no run's record grows because another run exists. Across runs, storage is linear in use.

**Inside one harness session it is super-linear, about turns^1.66.** Over the 173 sessions of 20 turns or more, the cumulative stored bytes grow as turn^1.68 (IQR 1.53-1.84), while the new content per turn is roughly constant (cumulative new bytes ~ turn^0.86). The largest session (c3 s012, 94 turns) stored 44.8 MB, of which 0.35 MB was new content. Extrapolating the fit: 250 turns ~181 MB, 500 turns ~573 MB, 1,000 turns ~1.8 GB for one session. This is the "compounding" that is real, and it is self-inflicted.

**What drives it, from the files:**
1. **Every turn stores the whole conversation again.** A request carries every earlier message; the median request grows 2,591 bytes a turn, and only a median 1,056 bytes per turn are new messages. Across all requests, 423.4 MB of messages hold 26.4 MB of distinct messages (16x).
2. **Each request is stored four times.** The relay keeps `request.json` and `forwarded.json`; the loop keeps `transcript/NNN-request.json` and the same bytes again under `store/<sha256>`. In c2/c3 each of the four is 24-25% of all bytes; the model's own responses are 0.5-2%.
3. **The server record is linear and dense:** 1,620 bytes per engine step (core 593, forward 321, decisions 238, inputs 237, regulator 232). At one step per token, 30 tok/s, that is 175 MB per generating hour.

**What carries the information:** responses plus new messages are 1-3% of what is stored (amplification median 15-45x per corpus, up to 127x).

## 3. How small the record can be with nothing lost

The relay already chains content hashes, not bytes (`relay.log`: `request=<sha256> forwarded=<sha256> response=<sha256> chain=<sha256>`). So the bytes can be encoded any way that gives them back exactly.

Encoding tested on all 486 sessions: each request stored as (length of the byte prefix it shares with the previous request, the remaining bytes); the same for `forwarded`; responses as they are; one stream per session compressed with xz; the remaining run files (loop logs, plan, diff) compressed alongside; transcript and `store/` copies dropped as duplicates.

- **Every request and forwarded body was rebuilt and matched its SHA-256 (486/486 sessions).**
- **1,792.7 MB -> 13.4 MB (134x).** Per session (5+ turns, n=391): stored median 2.47 MB (p95 15.4 MB) -> 31.6 kB (p95 69.6 kB). About 1.5 kB per turn, flat in session length (encoded bytes ~ turns^0.52 across sessions).
- The hash chain alone (`relay.log`) is ~400 bytes per turn.

Server record: xz takes it from 1,620 to 367 bytes per step. `verify_run` (`crates/om-drive/src/run.rs`) already replays the input log on a fresh engine and regenerates the decision log, the core log and the regulator receipts, comparing them with the logged ones. So for a deterministic run only the inputs, the regulator tape (it feeds logged costs back) and the manifest are irreducible: 64.7 + 41.0 + 0.1 = **~106 bytes per step compressed**. That holds only where replay is bit-exact on the replaying machine (`--math fixed`, pinned build and weights).

## 4. Projections (usage numbers are my assumptions, not measured)

Consumer: 2 h/day of generation at 30 tok/s, 20 sessions/day. Enterprise seat: 8 h/day, 60 sessions/day. Sessions at the measured median of 25 turns. One engine step per token.

| | Consumer per day | Enterprise seat per day | Consumer days to fill 20 GB |
|---|---|---|---|
| Today | 350 MB server + 58.5 MB harness | 1,400 + 175.5 MB | 49 |
| Lossless encoding (L0) | 79.3 + 0.7 MB | 317 + 2.2 MB | 250 |
| L0 + drop derivable server logs (L2) | ~22.9 + 0.7 MB | ~91.6 + 2.2 MB | ~850 |

After L0 the harness history is no longer the problem (about 0.25 GB a year for the consumer). The server's per-step record becomes the dominant store.

## 5. What may be done to the history, and what it costs replay and the chain

Principle (already the owner's, R2 in the engine repo's mind plan): **coordinates name, hashes authorize.** The chain holds hashes of content. Any change that gives the exact bytes back on demand keeps the chain and replay intact.

| Class | Operation | Hash chain | Bit-exact replay | Training/learning data |
|---|---|---|---|---|
| L0 Encode | delta against the previous turn, content-addressed dedup, compression | unchanged | unchanged (bytes rebuilt, hash checked) | unchanged |
| L1 Move | to a vault or cold tier; local copy deleted only after the vault returns the per-object hashes and the chain head | unchanged; a location record is added | unchanged, but needs a fetch | unchanged |
| L2 Drop derivable | keep only the digest of a log that replay regenerates (decisions, core except measured parts, forward) | unchanged (digest kept) | unchanged where replay is deterministic on that machine; costs a re-run | the regenerated log is identical, so nothing lost; measured timings must be kept separately |
| L3 Summarize / mint | lessons and atoms written as new records that name their source runs by hash | new records added; nothing replaced | unchanged (raw kept) | this is what learning reads |
| L4 Delete raw | raw bytes removed; a signed tombstone in the chain says what and why | still verifiable (hashes stay) | **lost for that run**: verified, not replayable | lost, except what L3 already minted |
| Never | edit, rewrite or summarize a record in place | breaks the chain | broken | corrupted |

API model responses are never derivable (L2 does not apply): they are external, and small (1-2% of bytes).

## 6. The coordinator's device/vault split, tested

Proposal: the device keeps minted lessons plus a size-capped window of raw history; the vault holds the full record, compressed and deduplicated; lessons carry their source run hashes; nothing raw is deleted locally until the vault confirms a matching copy; a client may use their own storage; the vault has retention limits; training on a client's history needs that client's permission.

It holds, with these changes:
1. **Do L0 first, on the device, always.** It removes 99% of the harness bytes with nothing lost. Without it the vault is paying to store the same conversation four times and quadratically.
2. **The window is set by the server record, not the harness.** With L0 + L2 a consumer fills 20 GB in about 850 days and an enterprise seat in about 210, so offline operation for months is safe.
3. **Confirm-before-delete must check hashes, not an acknowledgment.** The vault returns each object's hash and the chain head; the device recomputes. `om-mind` already clones home-to-local bucket by bucket with a count and sum-of-SHA-256 per bucket; the same pattern serves the vault.
4. **Deduplicate only within a client.** Cross-client dedup tells one client that another holds the same bytes (a dedup oracle). Per-client keys make cross-client dedup impossible anyway.
5. **Deleting a run must withdraw what was minted from it.** `om-mind` already withdraws by run. A lesson keeps its source hashes, so deleting a client's runs (retention, or their request) withdraws those lessons too, including from any shared mind.
6. **Retention limits turn into L4 tombstones and must exempt pinned evidence** (ship-gate evidence runs, preregistered runs), or the replay evidence the ship gate needs ages out.

**Offline, or no vault, at the cap.** In order, each only when the one before is used up: L0 (always on) -> L2 on the oldest deterministic runs -> L3 minting for runs not yet minted -> then only L4 is left, which loses replay of the oldest runs. What to do at that last point is a choice that changes what the system promises (see the decision card).

## 7. What was not measured

- Usage hours, sessions per day and one step per token are assumptions.
- L2 on another device: bit-exact replay is proven on the CPU twin and `--math fixed`; float runs on Metal do not replay bit-exact elsewhere, so L2 applies to fixed-math runs only.
- The size of the measured (non-replayable) parts of `core.log` is not split out.
- Failed-draft (miss) atoms: the regulator thread's simulation is still running. Bounded instead: at most one correction atom per miss, keyed by context, so with repeats driven to zero their count is bounded by distinct contexts, not by steps. om-mind measured 120.4 MiB for 100,000 atoms (MIND-G6), about 1.2 kB per atom.
- The one store that can grow faster than linear: links. A cross-session link table among N nodes can reach N^2 (the "mycelium" joins of PR-MEM-2B). It needs a per-node degree bound to stay linear. Not measured; no link store is built.

## 8. Packets proposed (not built; waiting for Stewart's word)

- **HIST-1** Content-addressed delta store for relay and loop records: one copy, prefix-delta per turn, xz/zstd, hashes unchanged; `verify` rebuilds and checks. Gate: every existing corpus re-encoded, all hashes match, chain verifies.
- **HIST-2** Digest mode for derivable server logs in `verify_run` (fixed-math runs only), measured timings kept apart. Gate: `verify-run` passes on the compacted record for the same runs it passes on today.
- **HIST-3** Storage budget and the ladder L0 -> L2 -> L3 -> (L4 per Stewart's choice), with tombstones in the chain and pinned evidence exempt.
- **HIST-4** Vault sync on the om-mind clone pattern: per-client, hash-confirmed before any local delete, withdrawal propagated to lessons.
- **HIST-5** Degree bound on any link table before one is built.
