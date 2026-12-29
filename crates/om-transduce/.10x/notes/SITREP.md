# om-transduce: SITREP

Crate 22 of the sweep. Written 2026-12-29 on `f031097f`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-transduce/PREREG.txt`.

**Goal.** The one tokenizer of the boundary: a checkpoint's typed vocabulary compiled once; text to ids, ids to text, typed chat to ids cut into hashed spans.
**Dependents.** om-server, om-intel, om-reuse, om-dag (span identity only), om-harness-model; the parity harness and bench programs outside the workspace.
**Compatibility.** The ids, the program digest, the span identities (`rt-node-v1`), the recorded expected files of its tests.
**Trust boundary.** Request text and message content are anyone's. The vocabulary and template come from a checkpoint's files through om-discover; ids come from a model.

**Seen to hold**, on the 248,044-piece Qwen3.5 tokenizer of this machine:
 - 200,000 random texts of hard characters: the normal form, place by place, equals the normal form of the whole; ids of the text that comes back equal the ids.
 - 20,000 chats whose contents are pieces of control markers: not one added token more or less than with plain contents (GUARD-1).
 - The 10 tests that need the real tokenizer pass; all tests pass on ARM64 and s390x.
 - No quadratic path found in the split rule, the merges or NFC (1 MB runs of one letter, `<`, white space, combining marks).

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| TR-1 | medium | every word is merged anew. 1 MB of this repository's prose: 223 ms, 4.5 MB/s, of which the split rule is 27 ms; its 262,752 words are 12,230 distinct ones. One word of 4 MB takes 6.3 s | no memory of a word already merged | P2 |
| TR-2 | low | `compile` accepts an added token that is not UTF-8, and `ingress` then panics on a text that holds part of one character (`Vocabulary` of one added token of the byte A9, input "é"). No file can make one | `compile` trusts the content to be text | P1 |
| TR-3 | low | `compile` accepts a merge whose result does not spell its pair: "ab" then comes back as "zz". om-discover builds only true ones | the law the crate states is not checked where the program is made | P1 |
| TR-4 | low | the parity tests against the real tokenizer are marked ignored and no CI job runs them | they need the fixtures branch | orchestrator: a step in gate.yml |
| TR-5 | low | `render_chat` hashes every span identity and the server throws them away (9 ms for 283,023 ids); only tests read the field | ONE_MIND §3.3.1 "found on the way" | ask: a public field |
| TR-6 | low | `merge_count`, `added_count`, `is_special`, `SPAN_IDENTITY_TAG`, `render_text`, `RenderedText`, `Cut`, `jinja_trim` have no user outside the crate and tests | | keep those the parity tests read; the rest private |

**Kept by design.** The completion route reads markers as markers, as the reference does: the caller writes the whole prompt. Ids that do not spell UTF-8 are refused, not replaced.
**Speed beside the frontier**, other machines and texts, so the order only: tiktoken 10.6 and Hugging Face tokenizers 3.3 MB/s on four cores, and Gigatoken 278 MB/s (MarkTechPost, 2026-07-23, the project's own figures); a linear-time streaming encoder reports 2.4 to 7 times tiktoken (arXiv 2610.19139, abstract and search summary).
**Math.** No float.

**Done (2026-12-29).**
 - TR-1: a call keeps the ids of the first 8,192 distinct words of 2 to 32 bytes (under 1 MB) and copies them. CPU time for 1 MB of prose 87.7 to 41.1 ms; for 125,000 distinct words 60.9 to 65.0 ms. Ids equal the old code's. One word of megabytes is as before.
 - TR-2, TR-3: `compile` refuses by name; tests in `tests/small_vocabulary.rs`. 200,000 hostile vocabularies: no panic, no text or id changed on the way back.
 - TR-4: the job `tokenizer` of `.github/workflows/crate-heavy.yml`.
 - TR-5: `Transduced.identities` and the `salt` of `render_chat` and `render_plain` are gone; `span_identities` names the spans.
 - TR-6: `is_special` and `SPAN_IDENTITY_TAG` are private; the tests read the rest.
 - Planted faults: of 309 tried, the first run left 37 unnoticed. After the added tests, runs of those alone leave 13 (about 4 %; not one full rerun), each of which gives the same results as the code it replaces.
