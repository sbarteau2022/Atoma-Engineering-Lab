# om-calc: SITREP

Crate 18 of the sweep. Written 2026-12-29 on `bf1cc8ba`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-calc/PREREG.txt`.

**Goal.** The engineering calculator the model must use instead of arithmetic in its head: a book of givens with sources, lines and rechecks, exact rationals with units, functions to a stated number of digits, and the same book as an Excel workbook that works itself out.
**Dependents.** om-ple.
**Compatibility.** The JSON of a book and of an answer, the name and meaning of every function and unit, the public names om-ple uses. A right answer keeps its text.
**Trust boundary.** Every expression, unit, name and note is written by a model. A book on disk can be edited: it is worked again when opened.

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| CAL-1 | high | `floor` and `ceil` are one off where the true value is whole and was reached through a root or a function: `floor(sqrt(8)*sqrt(2))` gives 3, `ceil(exp(ln(3)))` gives 4. The workbook's own formula gives 4 and 3, so the two engines disagree | the cut-off digits of an inexact value are taken as true ones | P1 |
| CAL-2 | high | what is left when two inexact values cancel is noise shown as a result: `sqrt(3)*sqrt(3)-3` is `-1e-79`, and one over it passes the check for zero as `-1e79` | a value knows that it is not exact and not how far it is known | P1 |
| CAL-3 | medium | powers of units wrap around in a release build: a unit raised three times to 8000 ends as another unit without a word | unchecked whole-number products | P1 |
| CAL-4 | medium | `cos(90 deg)` and `sin(180 deg)` are refused as too close to zero | the same as CAL-2 | P1 |
| CAL-5 | medium | a line may use the built-in `pi` and a given of that name can come later: the workbook then writes the earlier line over the new cell | the name is looked up at the end and not when it was used | P1 |
| CAL-6 | medium | a given in `deg` is marked exact though its scale is a rounded pi | the mark is set by the text and not by the unit | P1 |
| CAL-7 | medium | 80 digits are promised of every function; for large angles, large exponents, broken powers and `log10` fewer are held | the working precision does not grow with the argument | P1 |
| CAL-8 | low | an entry that is a given and a line at once is read as the given; an entry mended later in the same call still takes what rests on it along; a recheck sent twice is kept twice | each case unasked | P1 |
| CAL-9 | low | `interp` refuses a value that is over the last row by its unknown digits alone | the same as CAL-2 | P1 |
| CAL-10 | low | `examples/calc.rs` has no user and writes over a book it cannot read; `expr::whole` is used by tests alone; text speaks of a `calc.py` that is not in the tree | left from the move | P1 |
| CAL-11 | low | sizes in the zip are cast with `as` | no limit asked | P1 |

**Math.** No float. Whole numbers of any size and fixed point on them, so the same digits on every machine by construction; the pinned answers are run on ARM64 and s390x as well.
**A stored book** is refused on opening if a line works out to another text than it shows. A book that holds a line of CAL-1 or CAL-2 is therefore refused after the fix, and should be. None is recorded in this repository.
