# om-hosted: SITREP

Crate 15 of the sweep. Written 2026-12-28 on `022af912`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-hosted/PREREG.txt`.

**Goal.** Everything of the harness that leaves the machine: one HTTP client, the research library (ask, queue, send), the telemetry export.
**Dependents.** om-harness-model, om-ple; om-harness-mcp in its tests.
**Compatibility.** To the byte: the queue file and its records, a pull record, an entry and its digests, the cursor's lines, every request body, the identities. What was written before must still be read.
**Trust boundary.** The far server and the network between. Its answers are hostile until read. The key must reach the declared host and nothing else. The folders are the account's own.

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| HOS-1 | medium | a request that is read slowly can take far longer than its time limit: the limit is set once and starts again with each partial write | `write_all` under one socket timeout; the reader re-applies the deadline, the writer does not | P1 |
| HOS-2 | medium | an answer can hold far more memory than its bound: the reader's buffer is freed only when a read ends exactly where a line does, and trailers have no bound | consumed bytes are never dropped; the trailer loop bounds a line and not the section | P1 |
| HOS-3 | low | a line is searched from its start after every read, and one longer than its limit passes if its end had already come; a header value may hold a bare CR or LF, and is trimmed by Unicode's rule | hand-written line reader | P1 |
| HOS-4 | medium | two processes can write one queue and break its chain; a crash inside an append makes the queue unreadable for ever; the folder is open to other accounts, and names and sent bodies are not synced | no writer lock and no rule for a torn tail (om-coord has both), own file writers | P2 |
| HOS-5 | medium | the export's cursor has the same two faults, and a dry run moves it | the same; a dry run shares the path of a real one | P2 |
| HOS-6 | medium | a batch the endpoint took is sent again if its answer cannot be read | the answer is judged before the acceptance is written down | P2 |
| HOS-7 | medium | a library server that always names a next page keeps `by_source` running and growing without end | no bound on pages or points | P3 |
| HOS-8 | medium | a date the server sends is not checked, and is written as ten bytes: the pull record then cannot be read back | the reader accepts more than the writer can write | P3 |
| HOS-9 | low | `https://::1` is read as host `:` and port 1; what stands in brackets is not checked to be an address | the split at the first or last colon | P1 |
| HOS-10 | low | the status of a failed send is read back out of the error's words | no typed error | P2 |
| HOS-11 | low | the export asks each table for each run from its start, so its time grows with the square of the runs | no index | P2 |
| HOS-12 | low | copies: a byte reader beside `om_ir::reader::Reader`, two readers of a digest and of a point, a private file writer, a body built three times | written before the shared ones | P2, P3 |
| HOS-13 | low | public names only tests use, wrappers with one caller, a comment on the wrong function | never narrowed | all |
| HOS-14 | low | looking up a host's name has no time limit | the system's resolver has none | stated, not fixed |

**Math.** None. Whole numbers only.

**Found later, fixed:**
- HOS-15 (medium), a TLS library makes several socket calls inside one, so a limit on the socket is stretched in the handshake too; `http1::Timed` keeps the moment. om-ple's wire had the same hole and uses it.
- HOS-16 (medium), an error that quoted a server could hold the key in its quoted form, or cut in two; the scrub now comes first and knows both.
- HOS-17 (low), over TLS a body that only the connection's end frames was taken as whole when the peer sent no close (RFC 9112 §9.8).
- HOS-18 (low), a pull record had a file writer of its own; a name with several addresses gave each the whole time limit; the key's header could be one the client writes; only the first `Content-Encoding` was looked at; a 408 was not tried again.
- HOS-19 (medium, by the review), connecting had one time limit and all after it a second one, so a call could take twice its limit.
- HOS-20 (low, by the review), a queue or cursor whose new size was on the disk and whose last bytes were not was refused for ever, or read with zeros in an entry's text; it is cut like any unfinished write, and an entry with a zero byte is refused.
- HOS-21 (low, by the review), three processes keeping the same pull record at once could fail; a key was not found where a server had escaped it.
- HOS-22 (medium, by the run on an Apple M1), macOS refuses a time limit on a connection that has ended both ways, so the reply of a server that said no and hung up was lost behind "Invalid argument".

**Stated, not changed:** HOS-14; `Arrivals` keeps 24 bytes a read, so a server that sends its body a byte at a time costs up to 24 times the body's bound in memory; a queue entry cannot be submitted while a send holds the queue; a `sent` record whose last bytes were lost to a power cut cannot be told from a whole one, since a record's digest stands only in the next; `library query --record DIR` now makes DIR the account's own (0700) and refuses a link or a folder others may write.
