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

**Offline, or no vault, at the cap.** In order, each only when the one before is used up: L0 (always on) -> L2 on the oldest deterministic runs -> L3 minting for runs not yet minted -> then only L4 is left, which loses replay of the oldest runs. Settled by the owner below (§6a).

## 6a. The owner's order: condense, mint, then evict (decided 2026-12-24)

Stewart, 2026-12-24 04:22Z, verbatim: "condenses telemetry into actionable engineering intelligence, mints into global mind hosted atoma store, then evicts to maintain active telemetry and replayability". This settles the open card as "evict oldest raw, keep lessons". The lifecycle of one run, in order:

1. **Record** (L0 on write): the run's raw record, encoded losslessly, chained by content hash.
2. **Condense** (L3): telemetry and outcomes become lessons (engineering intelligence: what was decided, what it cost, what failed and why). Each lesson names its source runs by hash. Nothing raw is changed.
3. **Mint**: lessons go to the client's own store first, then, where allowed (below), to the hosted global Atoma store. **A mint counts only when the store returns the lesson's id and digest and the device recomputes them.** A device that is offline keeps its lessons in an append-only outbox, itself chained and counted against the budget (lessons are small: om-mind measured about 1.2 kB an atom), and sends it when it reaches the store. Outbox order is the chain order, so a resend is idempotent by lesson id.
4. **Vault** (L1, where the client has one): the raw record is copied to the client's vault; the vault returns each object's hash and the chain head; the device checks them.
5. **Evict**: the oldest raw run is removed from the device only when (a) its lessons are confirmed minted (step 3) and (b) it is not pinned (ship-gate evidence, preregistered runs, runs inside the active window). A signed tombstone in the chain records what left and where it went.
   - **Vaulted run:** still replayable bit-exact, after a fetch. Chain unchanged.
   - **Run with no vault copy:** the chain still verifies (hashes stay), but the run is no longer replayable; only its lessons remain. The tombstone says so, and a replay request for it fails loud naming the tombstone.
   - **Lessons not yet confirmed (offline):** the run is not evicted. If the device is also at its cap, L2 and lesson minting into the outbox go first; if still full, the device keeps working and records new runs, and refuses only to evict unconfirmed runs; it reports the overrun loudly. (Measured scale: with L0 + L2 a consumer reaches 20 GB after about 850 days, so this is an edge, not a routine state.)

"Active telemetry" is the window kept raw on the device: the newest runs plus every pinned run. "Replayability" is then: every run in the window, and every evicted run whose raw sits in a vault.

## 6b. What may cross into the store shared by all clients

The hosted global store is read by every client. A lesson that carries one client's data leaks it to all. Proposed rule (to be reviewed by the security thread, cmsg_019PkkHXg24P2ejpuPJTnTo2KTNhTJXfe5owZfmBT88bmp):

- **Two stores, two rules.** The client's own store (on device and in their vault) holds everything, including lessons built from their code, prompts and files. The shared store receives only lessons that pass the crossing rule; nothing goes there by default.
- **What may cross, by class:**
  - *System lessons* (no client content): measured kernel and step costs per hardware and model, scheduler and regulator decisions with their outcomes, draft acceptance statistics, failure kinds with their gate readings. Numbers, enum values and our own code's identifiers only.
  - *Content lessons* (derived from the client's code, prompts, files or model outputs): never cross without that client's explicit opt-in for that class, and are then stripped of paths, identifiers, literals and free text.
- **Never crosses:** prompt or response text, file contents, file paths, repository names, secrets, user or machine identifiers, and raw content hashes. A plain SHA-256 of a client's file lets anyone who holds a guess of that file confirm the client had it. Source-run references on a shared lesson are therefore keyed digests (HMAC under the client's key): the client can prove provenance and withdraw; nobody else can test membership.
- **Admission:** a shared lesson must be supported by evidence from at least k distinct clients before it is readable by others (k unset; the security thread to set it), so no single client's behaviour is readable from the store.
- **Permission:** the client (the enterprise admin, or the consumer) grants crossing per class, opt-in, and can revoke. Training on their history (the distillation path) uses the same grant. Revocation and deletion withdraw their contributions; a shared lesson whose support then falls below k is withdrawn too (om-mind already withdraws by run).
- **Hashing does not anonymise.** The keyed digests protect the reference, not the lesson body; the body must be clean on its own.

## 7. What was not measured

- Usage hours, sessions per day and one step per token are assumptions.
- L2 on another device: bit-exact replay is proven on the CPU twin and `--math fixed`; float runs on Metal do not replay bit-exact elsewhere, so L2 applies to fixed-math runs only.
- The size of the measured (non-replayable) parts of `core.log` is not split out.
- Failed-draft (miss) atoms: the regulator thread's simulation is still running. Bounded instead: at most one correction atom per miss, keyed by context, so with repeats driven to zero their count is bounded by distinct contexts, not by steps. om-mind measured 120.4 MiB for 100,000 atoms (MIND-G6), about 1.2 kB per atom.
- The one store that can grow faster than linear: links. A cross-session link table among N nodes can reach N^2 (the "mycelium" joins of PR-MEM-2B). It needs a per-node degree bound to stay linear. Not measured; no link store is built.

## 8. Packets proposed (not built; waiting for Stewart's word to build, after the crate refactor)

- **HIST-1** Content-addressed delta store for relay and loop records: one copy, prefix-delta per turn, xz/zstd, hashes unchanged; `verify` rebuilds and checks. Gate: every existing corpus re-encoded, all hashes match, chain verifies.
- **HIST-2** Digest mode for derivable server logs in `verify_run` (fixed-math runs only), measured timings kept apart. Gate: `verify-run` passes on the compacted record for the same runs it passes on today.
- **HIST-3** Storage budget and the §6a order (record, condense, mint with confirmation and an offline outbox, vault, evict with tombstone), pinned evidence exempt.
- **HIST-4** Vault sync on the om-mind clone pattern: per-client, hash-confirmed before any local delete, withdrawal propagated to lessons.
- **HIST-6** Crossing rule for the shared store (§6b): lesson classes, keyed source digests, k-client admission, per-class opt-in and withdrawal. Security review first.
- **HIST-5** Degree bound on any link table before one is built.

## 9. Security review of §6b (2026-12-24, security thread) and what changes

Full review: `/mnt/project-files/reports/security/hist-6b-review.md` (11 points; it will also land under `evidence/review/` with that thread's PR). Verdict: the shape holds. Accepted changes, which supersede §6b where they differ:

1. **Class by provenance, not by field type.** Any lesson computed from a client's prompt, file, tool output or model output is a content lesson, even when it is only numbers (embeddings, activations, token ids, context keys). Atoms minted from trajectories on client work are content lessons. Use the SEC-6 Class/Provenance types (sec-r22 §5.6).
2. **System lessons are restricted too:** model ids only from a public registry (a private weights digest names the client); hardware coarsened to a class list; aggregates only (no per-run trace, order or fine timestamp); names only from a registry compiled into the release (kit tool, skill and MCP names are client content); failure kinds as enums; no per-client counts.
3. **k = 5 distinct verified tenants (organizations, not seats) per cell** (hardware class, model id, lesson kind); never below 3; 20 where accounts self-register. One clipped, quantized value per tenant per cell per epoch; the store publishes a median. Admission and withdrawal only at epoch boundaries. k and the epoch live in a typed policy record whose digest is in the store's head.
4. **Keyed digest per lesson:** HMAC(K_client, lesson_id || run_hash), so two lessons from one run are not linkable. A vault names objects by keyed hash too.
5. **The store steers every client (memory poisoning).** A shared lesson may only reorder options that the device then verifies itself; it never skips a check and never carries free text.
6. **Content lessons do not cross in the first build.** The opt-in then gates only the client's own vault and their own training use. When crossing is built, consent is itself a chained record (who, when, which class, which rule version).
7. **Withdrawal cannot recall copies already synced** to other devices; say so in the client terms, and withdraw at the next epoch.
8. **Retention classes before eviction.** A record in a regulated class (EU AI Act Art. 19: high-risk logs kept at least six months) is not evicted before its floor even at the cap; it goes to the vault first, or the device stops recording new regulated runs and says so. The class is a deployment setting.
9. **"Signed" tombstones need SEC-5** (signing), which is not built; until then a tombstone is chained but unsigned.
10. **Vault requirements:** per-object data keys wrapped by a client-held key (AES-256-GCM, unique nonce); chain hashes over plaintext on the device, so checking needs no decryption by the vault; deletion by key destruction with a deletion record for the client; a chained access record of every read, write and delete. Remaining items in the review §11.
