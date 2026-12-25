---
name: engineering-givens
description: Facts and habits every engineering category shares - units, conversions, rounding, margins, edge cases - each with its source. Read before the workbook is opened.
---
# Engineering givens

The brief and its documents come first. Use a value from here only where they are silent, and cite the source named here. Never carry a design limit from here into a package in place of the document that sets it.

## Conversions (NIST SP 811, Appendix B; exact unless marked ~)

| From | To |
|---|---|
| 1 ft | 0.3048 m |
| 1 lb (mass) | 0.45359237 kg |
| standard gravity | 9.80665 m/s2 |
| 1 kip | 1000 lbf |
| 1 lbf | ~4.448222 N |
| 1 psi | ~6894.757 Pa |
| 1 gpm (US) | ~6.309020E-05 m3/s |
| 1 cfm | ~4.719474E-04 m3/s |
| 1 hp (550 ft lbf/s) | ~745.6999 W |
| 1 Btu (International Table) | ~1055.056 J |
| 1 ft of water (conventional) | ~2989.067 Pa |

`calc.py` holds these units and converts; do not convert by hand. A US survey foot is not the foot: NIST retired it from 1 January 2023, but older coordinates still use it. They differ by 2 parts in a million, which matters on state-plane coordinates and nowhere on a member length.

## Rules of the workbook

- Every number is a given with a source, or a line with a formula and a second route.
- Units on every line. Adding unlike units is refused; let it refuse.
- Keep full precision to the end. Round once, in the deliverable, in the way the brief asks.
- Compare the unrounded value with the limit. A value that passes only after rounding does not pass.
- Counts (bolts, bays, posts, conductors) round up to whole pieces after the last division.
- Near a limit, say the margin and which input moves it most.

## Before believing a result

1. Limits: what does the formula give at zero, at very large, at the known case?
2. Balance: loads against reactions, flow in against out, energy in against out, parts against the total.
3. Size: within the range of the other rows? The odd one out is an error or the point of the task.
4. Load path: follow every load to the ground, every current back to its source, every flow to its outlet.
5. What the whole does while it is being built, tested, switched or emptied, not only when finished.

## Edge cases, four kinds; answer each in edges.json

- **Environmental**: wind, snow, rain on snow, flood, high and low temperature, frost, humidity, corrosion, altitude.
- **Wear**: fatigue, creep, settlement, corrosion loss, fouling, insulation ageing, loosened fixings, reused parts.
- **Code** (only if something is programmed): float compared with a limit, off by one at a day or a row, integer division, overflow, time zones, text sorted as numbers, an empty input, a file half written.
- **Acts of God**: earthquake, tornado, fire, extreme flood, loss of the grid.
Say what the record requires for each and what meets it. A load no document gives is said to the engineer of record, not invented.

## What has gone wrong before, and what to do about it

- **Mars Climate Orbiter** (NASA board report, 1999): one side wrote pound-force seconds, the other read newton seconds, a factor of 4.45. *Units at every hand-over between people, files and programs.*
- **Hyatt Regency walkways** (NBS BSS 143, 1982): a changed hanger rod detail roughly doubled the load on the connection, and the original detail also fell short of the code. *A change of detail is a new calculation, and the drawing before it is not proof.*
- **FIU bridge** (NTSB HAR-19/02): errors in load and capacity at one node, a peer review that did not find them, and growing cracks nobody acted on. *Check the node, not only the members; a crack is data.*
- **I-35W bridge** (NTSB HAR-08/03): gusset plates too thin from the start, then more dead load and construction load on top. *Check connections, and check them again for the work under way.*

A signature, seal or approval is a person's act. Prepare the page and leave the line empty.
