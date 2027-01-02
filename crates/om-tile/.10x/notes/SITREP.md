# om-tile: SITREP

Crate of set J of the sweep. Written 2027-01-02 on `f79a6b8e`, before any fix.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-tile/PREREG.txt`.

**Goal.** One address format for a memory: a face walk and local coordinates in the middle of a tile or in one of its six wells, with its stored bytes (ONE_MIND §8.4.52, §3.7.25 Part 4). The owner's TIT experiment codec.
**Dependents.** om-mind (places atoms), om-ple (`recall`: the walk alone), om-reuse (`well-probe`: `Well::encode`, `decode`).
**Compatibility.** The bytes of version 1, the 38 bytes in om-mind's record version 2, the walk text om-ple prints, and what `evidence/mem/well-probe/` was made with.
**Trust boundary.** Bytes read from a mind's files.

**Floats.** `Local::middle` and `decode`, `Well::encode` and `decode`, and the finiteness check of `from_parts` and `from_bytes`. Stored: the integers `encode` and `middle` make. Compared: what `decode` returns, by the well probe. No `exp`, `ln` or `sin`. `floor` and `round` are library symbols on x86_64, both exact by IEEE 754.
Checked: 10,000,000 inputs (any bit pattern, moderate values, edges) and random integer wells gave one digest over every byte and decoded bit on x86_64, aarch64 and s390x (`87aeaebbe95658e0`, the last two under qemu). A second `encode` written in whole numbers agreed on all 10,000,000, once it rounded as the float code does.
**Bytes.** 10,000,000 byte strings: every one of the 593,846 accepted is what `to_bytes` writes for the address read. `decode` does accept wells `encode` never writes: of 7,838,559 random wells it takes, 6,536,069 do not come back from `encode(decode(w))`, since a 64-bit float holds 53 bits of a cell and fraction. All 2^32 values of a middle coordinate do come back.

| Id | Severity | Finding | Root cause | Plan |
|---|---|---|---|---|
| TL-1 | low | `encode` makes a well that `from_parts` and `from_bytes` refuse, and `to_bytes` writes it: x = -MAX, h = MAX decodes to -inf. 2,473 of the 2,459,883 wells encoded from the random inputs. Needs a coordinate near 1.8e308, so no caller of this repository reaches it | `encode` builds the struct itself and skips the check | end `encode` with `from_parts` |
| TL-2 | low | x = -5e-324 at h = 4 lands in cell 0, the other side of zero. For a small negative x the fraction stored can be one unit above the truncation of the exact value (-(2^-32 + 2^-70) at h = 1 stores 4294967295, exact 4294967294) | the quotient and `sheet - cell` are rounded | state it; a change of the second would change bytes for some inputs |
| TL-3 | low | The crate's head and ONE_MIND §3.7.25 say the store's rule uses no float. `Well::from_parts` calls `decode`, which is float arithmetic; only its yes or no is used, and that is the same on every machine. `scripts/checks/crate_math.toml` reads om-mind's own source alone | the check of finiteness is shared with the reader | correct the sentence |
| TL-4 | low | Run by tests alone: `shared_level`, `Local::decode`, `TileWord::face`, and `Ord` on `TileWord` has no user | moved whole from om-reuse | see open question |

**Integers for the codec.** The stored bytes are written and read in integers already. The chart in integers gives the same bytes only if it repeats the float code's two roundings, and takes about 45 lines where `encode` takes 30: not smaller. Not proposed.
**Decided (2027-01-02, by the orchestrator of the sweep).** `shared_level` kept. `face`, `Local::decode` and `Ord` on `TileWord` removed. TL-2 said, no byte changed.

**After the fixes.** TL-1 to TL-4 done. Measured: `evidence/crate-audit/om-tile/RESULTS.txt`.

**After the independent review (2027-01-02).** `Local::middle` removed (tests alone called it). A test holds `shared_level` for octaves far apart.
