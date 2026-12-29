# om-harness-mcp: SITREP

Crate 16 of the sweep. Written 2026-12-28 on `022af912`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-harness-mcp/PREREG.txt`.

**Goal.** The harness's one MCP client: a pinned program behind pipes or one declared URL, a strict handshake, one bounded call at a time.
**Dependents.** om-harness-model, om-ple.
**Compatibility.** To the byte: both identity schemes, the tool ids, the digest of the tool list, every request, the offers a model is shown, the turn contract. Recorded runs replay.
**Trust boundary.** The server. Everything it writes is hostile until read; its program is pinned by digest, what it does is not.

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| MCP-1 | medium | at a timeout, a fault and the end only the server's own process is killed: what it started goes on working after the call was called over, and may hold the pipes and two threads | `Child::kill`; the crate had no way to end a tree when it was written, `om_jail::tree` is one now | P1 |
| MCP-2 | medium | a long line is searched from its start after every read, so the time grows with the square of its length, up to the 1 GiB a configuration may allow | the place reached is not kept | P1 |
| MCP-3 | medium | over HTTP the handshake can pass its deadline by ten seconds | the notification has a time limit of its own | P2 |
| MCP-4 | low | the rules for what a server may send (one answer, the right id, no request of its own, 64 notifications) are written twice, for pipes and for HTTP | HTTP was added beside stdio | P2 |
| MCP-5 | low | `Wire` for a stdio session only passes five calls on; a second `put`; a second reader of the loopback rule | the same | P2 |
| MCP-6 | low | public names with no user outside the crate | never narrowed | P2 |
| MCP-7 | stated | the program is hashed and then started by its path; whoever can write that path between the two wins | no portable way to start an opened file that may be a script | not fixed |
| MCP-8 | stated | the client speaks 2025-11-25 and 2025-06-18; revision 2026-07-28 drops the handshake, and a server that speaks only that one is refused by name | the harness brief asks for the handshake | the owner's call |

**Math.** One conversion: a number of a manifest is parsed to `f64` for the engineering checker, by the standard library's correctly rounded reader. To be named in `crate_math.toml`.

**Found later, fixed:**
- MCP-9 (medium), the shared JSON reader compared each member's name with all before it: an object of 1 MiB from a server took 20 s to read, outside any deadline. A long object now keeps a set of names (om-json); the offer's `required` the same.
- MCP-10 (medium), a value handed on by name, or a bearer key, stood in a refusal when the server wrote it to its error stream, in a bad line or in an answer; it is starred out before anything is cut, quoted or kept, also where it is escaped (the last by the review).
- MCP-11 (medium, by the run on an Apple M1), on macOS `om_jail::tree` said a tree was gone before its first process was reaped, so each ended server, and each ended shell command, stayed in the process table until the harness exited. It is reaped first now.

**Stated, not changed:** MCP-7, MCP-8; a process this program starts itself, after the server, in a session of its own and not through `om_jail::tree`, is ended with the server's tree (nothing in the workspace does it); a refusal after a timeout also says how the server ended (`exit=`); a harness that is killed, or stopped with Ctrl-C, ends the server and not what the server started (`om_jail::tree`); a result a stdio server returns is passed on as it is, also when it holds a value handed on by name.
