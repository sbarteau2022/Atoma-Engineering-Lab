# om-json: SITREP

Crate 19 of the sweep. Written 2026-12-29 on `bf1cc8ba`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-json/PREREG.txt`.

**Goal.** One strict JSON reader and one writer for everything outside the model boundary. Each value knows its bytes in the input; a key said twice is refused.
**Dependents.** om-ares, om-calc, om-harness-mcp, om-harness-model, om-hosted, om-ple, om-report, om-task.
**Compatibility.** What is taken and refused, the spans, the canonical form and its numbers, to the byte.
**Trust boundary.** Tool servers, model endpoints, browsers and files on disk write what is read here. The callers bound its size.

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| JSN-1 | low | `spelled` takes a sign inside a `\u` escape (`\u+041` reads as `A`), and an empty text as spelled at 0 | `from_str_radix` takes a sign | P1 |
| JSN-2 | low | a string is copied a byte at a time and then checked as UTF-8 again, with an error nothing can reach; 20 MB take 45 ms to read and 111 ms to write | runs without an escape are not copied whole | P1 |
| JSN-3 | low | the offset of an error is said to be the first byte that could not be taken; for a wrong literal and a wrong escape it is where that began | text and code apart | P1 |
| JSN-4 | to prove | a value of two bytes becomes 48 bytes of memory (an object member 80), so a text takes about 24 times its size: whether every caller of foreign text bounds it with that in mind is not said anywhere | the bound is the caller's and unnamed | P1 |
| JSN-5 | low | the loop over digits stands three times | written per case | P1 |

**Math.** None: a number is kept as its text, and canonical numbers are whole.
