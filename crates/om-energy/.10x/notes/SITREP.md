# om-energy: SITREP

Crate audit, set H, stage 1. Written on `f79a6b8e`.
Call graph: `graph.txt` beside this file (the linker gave no name of this crate; callers were found by search). Predictions: `evidence/crate-audit/om-energy/PREREG.txt`.

**Goal.** `energy.log`: the machine's own energy counters beside a run, absent with the reason where none can be read (packet ENERGY-1, §8.4.83).
**Dependents.** om-harness-model (starts and stops the recorder), om-task (reads).
**Compatibility.** The bytes of version 1.
**Trust boundary.** The kernel's files and NVIDIA's library are trusted to be what they are, not to answer. A log read back may be damaged.

| Id | Severity | Finding and proof | Root cause |
|---|---|---|---|
| ENE-1 | high | A machine with the platform zone `psys`: package 10 J, psys 25 J, `total` says 35 J. psys is a top-level zone `intel-rapl:N` of the whole platform, the packages in it (Linux `intel_rapl_common.c`: the platform domain is registered with no parent, named `psys`) | every top-level zone is taken for a package |
| ENE-2 | medium | `read`: a pipe holds it for ever (run); links and size as om-times TIM-1 (same code, not run here) | `fs::read` |
| ENE-3 | medium | An NVML call that does not return holds `Recorder::start` and `Recorder::stop` for ever (a stand-in library; `stop` unanswered after 3 s) | the counters are read on the caller's path with no bound on waiting |
| ENE-4 | low | The first library a process loads answers every later `Probe`, also one that names a path that does not exist | one `OnceLock` for any path |
| ENE-5 | low | A GPU name with no zero byte is read past its 96 bytes (stand-in library; the printed name holds the stray bytes) | `CStr::from_ptr` on a fixed buffer. Needs a broken library |
| ENE-6 | cleanup | The log's format code is a second copy of om-times' (TIM-4) and shares TIM-2; here `used` refuses an unclosed log, so no wrong number follows | copy |

**NVML.** Unsafe: `dlsym` (line 47), `dlopen` (59), `dlerror` (62), the six casts and `nvmlInit_v2` (74), `nvmlErrorString` and its text (101, 108), count, handle, name, name text and energy (123, 134, 145, 148, 156). No structure crosses the boundary, only numbers and pointers, so there is no structure size to get wrong. The library is asked by bare name, so the system loader's search applies. A null symbol, null message and null handle status are answered. A lost GPU gives `no handle: GPU is lost (NVML 15)` for that reading, and then its total and the machine's are absent.
**Maths.** No float. mJ to uJ, each step and each sum are checked; a wrapped step is `(range - before) + now`, which is less than the range. A sum is never estimated.
**Suspected, not shown.** Any fall of a RAPL counter is counted as one wrap, so a counter set back (suspend, say) would add up to a whole range; the monotonic clock does not count time asleep. The range the kernel states is the largest value and not the period, so a wrap may lose one unit (about 61 uJ). No hardware counter was read in this audit.
**Kept.** The refusals of `used`, absent-with-reason, the 5 s period.
**Open for the owner.** ENE-1 changes what a log holds and what is totalled on machines with psys (no recorded `energy.log` is in the repository): leave psys out with that as its stated reason, or keep it as a figure of its own that is not added.
