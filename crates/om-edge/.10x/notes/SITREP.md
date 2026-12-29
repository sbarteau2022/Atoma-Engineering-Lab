# om-edge: SITREP

Crate 14 of the sweep. Written 2026-12-28 on `022af912`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-edge/PREREG.txt`.

**Goal.** What every HTTP listener does before a route is asked: the transport limits, the accept loop, the framing, one request before the host rule and the gate.
**Dependents.** om-ares, om-server.
**Compatibility.** The names of `LimitField` (reported at `GET /v1/engine`), the values of `EdgeLimits::STATED`, every status, code and header of `Denied`.
**Trust boundary.** Whoever can reach the port. Nothing here has been authenticated yet.

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| EDG-1 | medium | the accept loop reports with `eprintln!`, which panics when standard error is a pipe nobody reads any more: one failed accept then ends the listener. While file descriptors are short it also writes 20 lines a second | a macro that panics on a write error, used where the loop must not stop | P1 |
| EDG-2 | to prove | the 503 for a gate log that cannot be written carries the error's whole text to a caller who has shown nothing: a path or a system error may be in it | the operator's text and the caller's text are one | P1 |
| EDG-3 | medium | `admit`, `listen` and `request` have no test of their own; what they answer is only seen through om-server's | moved here without their tests | P1 |
| EDG-4 | low | the text still speaks of om-server ("this server", the prefix `server.limits`) | moved text | P1 |
| EDG-5 | low | three helpers and a macro column turn a field into a number where one conversion does | written per type | P1 |

**Math.** None. Whole numbers only.

**Found later:** EDG-6 (low), a header list limit of 1 byte passed `check` and then no HTTP/2 request was served; the least is now 1,024. EDG-7 (low, by the review), a lasting log fault was said again whenever a refusal over the rate, which writes nothing, had been answered in between.
**Stated, not changed:** a limit of one header field and clocks of one millisecond pass `check`: each serves, if narrowly.
