# om-ares: SITREP

Crate 32 to 37 group, set F. Written 2026-12-29 on `e5ce33f2`, before any fix. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-ares/PREREG.txt`.

**Goal.** The app edge (ONE_MIND §3.4.2.1): a loopback HTTP listener behind `om-gate` that shows the runs of one root after verifying them, replays them, starts them from a plan library, takes a person's acts on a run under way, and serves the page of `apps/ares`.
**Dependents.** The `om-ares` binary and the page. om-harness-model and om-report use its readers and view types. `bindings/ares/view.ts` is generated from `view`.
**Compatibility.** `edge.log`, the events log of a run, the view types' JSON and the TypeScript made from them, the route table, the commands and flags.
**Trust boundary.** A request from any local program or web page; a run folder's files, written by a run; what a model said, shown in the page; the plan library, the page's folder and the principals file, which are the owner's.

The edge stands on `om-edge` (accept, limits, admit, host and origin rule, framing, header fields) and `om-gate` (tokens, roles, decision log). It has no second copy of either. Its body reader is its own, with smaller bounds (64 KiB, 10 s).

No wrong result, panic or lost bound was found. The four findings are repeats and one rule not followed, shown by reading.

| Id | Severity | Finding and proof | Root cause |
|---|---|---|---|
| AR-1 | low | Three functions each check that a store folder is there and then call `DirStore::open` (`record.rs` `walk`, `replay.rs` `store`, `seat.rs` `store_of`): that is `DirStore::open_recorded` | written before the shared form was there |
| AR-2 | low | `start.rs` `write_new` repeats `om_private::write_new_own`, and unlike it neither syncs the file nor removes a part of one | the same |
| AR-3 | low | A digest of 64 hex digits is read in three places (`app.rs` `digest`, `serve.rs` `hex_id`, `record.rs` `head_file`) | no one function |
| AR-4 | low | The page passes other text through `plain`, which shows hidden characters by number, but not a replay's `first_fault` (`run.ts`, `replayPart`). No way was found for such a character to get into one | missed |

**Shown on a running edge, one request at a time.** A connection that sends nothing, half a request line, or nothing after a request is closed after 10 s; one that sends the HTTP/2 preface and nothing more after 40 s. A wrong `Host` gets 421. A foreign or `null` `Origin` and `Sec-Fetch-Site: cross-site` get 403. Odd `Last-Event-ID`, `limit`, `after`, run and receipt paths get a typed 4xx.

**Math.** No floats in the crate.

**Kept and why.** The body reader: `om-server` counts a byte budget across bodies, and here the bound of one body times the bound of connections is 16 MiB. No heartbeat on a stream, as ONE_MIND §3.4.2.1 says. Nothing was found dead.

**Run.** `cargo test -p om-ares`: all passed. Clippy with `-D warnings` clean.

**Not read or not shown.** The tests of the crate were not read, but for the first part of `tests/serve.rs`; nor `apps/ares/test/page.mjs` and `app.css`. The page was not driven in a browser here. The start and seat routes were not driven on the edge here.

**Open questions for the owner.** None.
