# om-seal: SITREP

Crate 13 of the sweep. Written 2026-12-28 on `27b130ec`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-seal/PREREG.txt`.

**Goal.** One record that binds a harness run to the server runs that served it; whoever checks it learns the first thing that differs.
**Dependents.** om-report (reads runs, builds the body), om-harness-model (tests only).
**Compatibility.** The seal's bytes (version 2), the body digest, the signed message and the algorithm numbers stay to the byte.
**Trust boundary.** The seal file and both run folders are not trusted. The keys the caller names are.

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| SEA-1 | high | the program says the order of the server folders does not matter; it does. `verify` and `sign` refuse a good seal when they come in another order, and `steps` reads another server's log for the call or panics when fewer folders are given than the seal has records | the seal holds an index into the list as given | P3 |
| SEA-2 | medium | `steps` prints from a seal it never checked | written as a viewer | P3 |
| SEA-3 | medium | one signature copied into the list twice counts as two, by anyone, with no key | a second entry by the same key is refused when signing and not when checking | P3 |
| SEA-4 | medium | private and HMAC keys are read from files other accounts may read or have written, and the process that holds one does not hide its memory | `om_private` came later | P3 |
| SEA-5 | medium | the seal, a signed seal and a public key are written unsynced and can stay half written; a public key that cannot be written leaves the private key, and a second try is refused | its own writer | P3 |
| SEA-6 | medium | checking costs the square of the calls: each call searches the input log, the core log and the admission log from the start | `find` per call | P3 |
| SEA-7 | low | counts are cut to 8, 16 and 32 bits when written, without a check | `as` | P3 |
| SEA-8 | low | two admission frames with one ticket: the first is dropped before the check | collected into a map | P3 |
| SEA-9 | low | a reader of its own; `sha` twice; the two ways to open a server run repeat each other; the table of algorithms in five matches; a comment above the wrong function; `verify` has callers in tests only | grew by packet | P3 |

**Math.** None in the crate. The signatures are aws-lc's.

**Found later** (while fixing, and by the review):

| Id | Severity | Finding |
|---|---|---|
| SEA-10 | medium | a closed run whose scheduler had refused a request could not be sealed |
| SEA-11 | medium | adding a refusal to the decision log hid a request that was served |
| SEA-12 | medium | `--require all:2,2` was met by one signature |
| SEA-13 | low | a pipe in a run folder held the reader for ever |
| SEA-14 | low | a run that reached no server had to name one |
