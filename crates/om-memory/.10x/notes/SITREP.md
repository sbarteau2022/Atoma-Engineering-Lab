# om-memory: SITREP

Written 2026-12-29 on `f031097f`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-memory/PREREG.txt`.

**Goal.** The harness's short-term memory: summaries of past steps, each admitted by a receipt, kept in an embedded Qdrant Edge shard and recalled by BM25 in a fixed order.
**Dependents.** om-harness-model (`ShardMemory`: open, commit, recall, flush), om-hosted (open, commit).
**Compatibility.** The entry and answer digests, the identity file, the payload keys, the point ids, the names the two dependents use.
**Trust boundary.** Summaries and queries are written by a model. The directory can be damaged or edited. Whoever can write it can write a well-formed entry.

Proven with programs run against the `edge` build (the crate's own tests pass there: 9 + 1 + 19).

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| MEM-1 | medium | a damaged engine file can lose entries without a word: with `mutable_id_tracker.versions` cut in half a shard of 20 answers `len` 11, `verify` 11 checked and a recall of 11; emptied, it answers 1 | the crate has no account of its own of what it holds, and `verify` checks only what the engine still returns | owner question |
| MEM-2 | medium | `open` panics on a shard whose `mutable_id_tracker.mappings` or `vector_storage-text/deleted/status.dat` is cut short or empty (4 of 72 damaged copies) | the engine panics and the crate lets it through | P1 |
| MEM-3 | low | the head of the crate says it does not lock the directory and a second open is the caller's fault; the engine does lock it, and a second process is refused (`Can't init WAL`) | written before it was checked | P1 |
| MEM-4 | low | an entry takes any number of sources (200,000 were accepted and stored) | only the summary has a limit | P1 |

Damage sweep for MEM-1 and MEM-2: 20 entries, each of 24 files with its first 64 bytes set to 0xFF, cut in half, or emptied. 40 refused, 26 intact, 4 panics, 2 silent losses.

**Also seen.** A withdrawal followed at once by an abort of the process stays withdrawn. Nothing was found wrong in the digests, the tie rule or the identity reader.
**Suspected, not shown.** The identity file is renamed into place without a sync of its directory. A power loss between a withdrawal and the next flush may bring the entries back (`withdraw` does not flush).
**Unused outside tests.** `Memory::withdraw`, `verify`, `optimize`, `len`, `is_empty`. None is proposed for deletion: withdrawal by receipt is what the crate is kept for, and it has no command yet.

**Open for the owner.** MEM-1 needs a record of our own (a count and a sum of the entry ids, written with each commit), which is a change of the directory's format and of `SCHEMA_VERSION`, or it stays a stated limit of the engine.

## After the fixes (2026-12-29)

Results against the predictions: `evidence/crate-audit/om-memory/RESULTS.txt`.

MEM-2: a panic of the engine, at open or in a later call, is a refusal that names the folder and keeps the engine's words; after
one the `Memory` refuses every call, and its drop leaves the shard to the process, which keeps the engine's lock until it ends. MEM-3: the head of the crate is corrected. MEM-4: a commit takes at most 4096 distinct sources
(an entry an earlier build stored with more is read). A withdrawal is flushed before it returns, one that finds nothing too, and the folder is synced after the
identity record is renamed into it; no test can show the second.

MEM-1 is a stated limit. Counting the engine's mappings against its versions before it opens would refuse a sound folder: a flush
writes the mappings first and the versions last (the engine's `segment/entry.rs`), and its log repairs what a crash between them
leaves. The smallest change that would tell: a file beside the identity record holding the count of entries and the sum of their
content digests modulo 2^256, rewritten and synced after the engine is flushed at each commit and withdrawal; `open` and `verify`
refuse a shard that holds less. It adds a flush and two syncs to each commit, and is an owner decision.

Seen in the sweep and not a fault of the answers: a damaged file can also make `commit`, `recall` or `verify` refuse later.

MEM-5, found after the report above: the memory folder was made under the umask (0755 here). `open` now takes it through
`om_private::keep`, as om-mind does: for this account only, and refused where a folder above it is writable by others. A symbolic link to the folder is
followed first.

## The ledger (2026-12-29): MEM-1 closed by a change of the folder's format

The owner decided it. `om-memory.ledger` holds the count of entries and the sum of their entry digests (content and stored
search terms) modulo 2^256, with
magic, version and a SHA-256 of its own bytes (92 bytes, mode 0600). `SCHEMA_VERSION` is 2. `open` and `verify` read every
entry back and refuse a shard that does not add up, naming the folder and the found and wanted counts.

**Order of a write.** `ledger.next` (temporary file, sync, rename, sync of the folder); one operation to the engine; flush;
`ledger.next` renamed over the ledger, sync of the folder. At open a shard that adds up to the ledger had nothing of the write,
one that adds up to `ledger.next` had all of it and is finished; any other is refused. So a save costs one flush and three disk
syncs for the ledger (the owner was told two): the third makes the final rename durable. Without it the order stays sound
after a power cut; dropping it is the owner's to choose.

Found while doing it, and fixed with it:

| Id | Severity | Finding |
|---|---|---|
| MEM-6 | medium | one flipped bit in the stored BM25 vectors changes a recall while every entry, `len` and `verify` stay as they were; the ledger's sum now covers each stored vector |
| MEM-7 | low | one flipped bit in `mutable_id_tracker.mappings` or `deleted/status.dat` makes the engine abort the process on a failed allocation of 48 to 64 GB. Loud, not silent, and not fixed: no catch reaches an abort |

**For callers.** `Memory::migrated` says that this open gave a version 1 folder its ledger, and how many entries it held;
om-hosted and om-loop print it. `commit` is durable when it returns, and `flush` after it does nothing. A tampered or damaged
entry is now refused at `open`, not first at the recall that meets it. The memory port identity of om-harness-model changes with
the schema.

**Not covered.** MEM-7. The index files the engine writes only after `optimize` (nothing outside the tests calls it). A power
cut, which no test here can make. A writer of the folder, who can write a ledger too. A folder restored whole from an older
copy. A refused folder keeps the engine's lock until the process ends. A migration cannot tell a damaged value from a sound one
where the damage turns it into the other count of two words that share a token id.

## After the review of the ledger (2026-12-30)

| Id | Severity | Finding |
|---|---|---|
| MEM-8 | high | two words of a summary under one token id: the open refused the folder at random, and the entry could not be withdrawn |
| MEM-9 | medium | two opens of one folder could write an empty ledger over entries |
| MEM-10 | low | a pipe at the identity record held the open for ever |

All fixed; the numbers are in RESULTS.txt, third part. The vector cannot be made again from a summary (MEM-8), so the ledger
holds it as stored. A refusal for a changed vector therefore no longer names the point, except at a migration. `open` locks the
directory before it reads the records it goes by; the one read before the lock only refuses a folder of another version, so
that its mode too stays as it is.

