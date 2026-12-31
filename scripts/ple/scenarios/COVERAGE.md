# What the hidden tasks may ask, and what can test it

Written 2026-12-31 from public descriptions alone, so that the harness is not fitted to the 29 dev tasks.
Provenance: written here for the om-ple scenario bench.

**Sources.** The benchmark's task page (ple-bench.com/tasks), its paper (arXiv 2610.30537, sections 3 to 5) and the
dataset card. They describe what each discipline covers and count the hidden tasks. They name no hidden task, and none
was looked for. **Basis P** below means the public text names the activity. **Basis I** is inferred here from the
discipline's description and ordinary practice: it is a guess, and none of it is known to be in the hidden set.

## The hidden set is not the dev set

| Discipline | Dev | Hidden | Hidden: checks | Hidden: judged | Hidden: both |
|---|---|---|---|---|---|
| Mechanical | 7 | 23 | 4 | 15 | 4 |
| Electrical | 9 | 18 | 8 | 10 | 0 |
| Civil | 9 | 9 | 3 | 4 | 2 |
| Structural | 4 | 6 | 2 | 0 | 4 |
| **All** | 29 | 56 | 17 | 29 | 10 |

Hidden counts are the page's totals less its dev tasks. The page and the kit disagree on how one dev task is graded
(the witness-test package), so one electrical task may move between the last two columns.

What follows for the harness:

1. **Half of the hidden tasks are judged on their writing alone**, most of them mechanical and electrical. The paper calls
   such tasks plan-review responses, submittal reviews, capacity and energization decisions, geotechnical checks, tank
   shell-thickness review, close-out letters and cost positions. Several numbers in the memo carry high weights each.
2. **One missed hard limit caps a design item at 0.4.** The paper's best agent met 91 % of constraints, and 41.3 % of its
   items met every hard one. Finding the one that fails is worth more than another soft one met.
3. **Cost is scored only after every hard limit holds.** So: first pass, then make it cheaper, then pass again.
4. **Which document governs comes first.** Tasks hold 61 files on average with superseded revisions among them. A perfect
   simulation of the wrong revision fails. The bench asks each number for its source; it cannot tell if that source governs.

## Scenario list

"Bench" names the system kind here that tests it. "Calculator" means a formula in `om-calc` is enough.

### Mechanical, 23 hidden

| Work | Basis | Bad days to work | Tested by |
|---|---|---|---|
| Cooling or heating plant sizing, heat rejection | P | hottest day, one unit out, part load, warm supply | Bench `cooling` |
| Data hall cooling after a power cut | I | all units stopped, store of cold only | Bench `cooling` (ride-through) |
| Pipe sizing, pump duty, flushing speed | P | top flow, rough old pipe, cold thick fluid, valve shut | Bench `pipe`, one run at a time |
| Pipe networks with branches | I | one branch shut, pump lost | **Gap** |
| Pressure vessels, pipe walls, test pressure | I | test pressure, vacuum, corrosion, hot metal | Bench `vessel` |
| Storage tank shell thickness | P | full, corroded, empty in wind or earthquake | Bench `tank` |
| Pipe or duct growing with heat, anchors | I | start-up, shut-down, stuck guide | Bench `frame` (heated member) |
| Building envelope, condensation | I | coldest day, lost insulation | Bench `wall` |
| Clash-free routing of services | P | clearance to sprinklers and panels, moved grid | `om-ple` manifest check; full routing is a **gap** |
| Judging a fire simulation: validation, mesh, convergence | P | finer mesh, other time step, against the test's scatter | Reading and calculator; **gap** as a tool |
| Fan duty, duct friction, room pressures, smoke control | I | filters loaded, one fan out, doors open | **Gap** |
| Equipment performance against its schedule or test | P | at the site's height and temperature | Calculator |
| Life-cycle cost | P | dearer energy, shorter life, other discount rate | Calculator |

### Electrical, 18 hidden

| Work | Basis | Bad days to work | Tested by |
|---|---|---|---|
| Feeders and branch circuits: ampacity, voltage drop, sets, cost | P | hottest duct bank, all loads on, one set out | Bench `feeder`, with the table values as givens |
| Service to branch: load totals, transformer and panel loading | P | demand added, one transformer out | Calculator; `cooling` shows the pattern for a unit out, **gap** as its own system |
| Fault current and breaker ratings | I | largest source, shortest cable | Bench `feeder` (far-end fault); trip curves and arc flash are a **gap** |
| Motor starting dip | I | weak source, long cable | Bench `feeder` with the starting current |
| Solar interconnection review: feeder limits, screens | P | least load with full sun, backfeed, open feeder | Calculator and reading; voltage rise is a **gap** (`feeder` refuses backfeed) |
| Energization, witness tests, permission to operate | P | a test missing, a date that cannot hold | Reading: a list of what must be closed before the date |
| Takeoff and priced bill of materials | P | none: a count | Reading; count twice by two routes |
| Specifications | P | none: a text | Reading |
| Grounding, lighting, batteries and generators | I | generator lost, battery old and cold | **Gap** |

### Civil, 9 hidden

| Work | Basis | Bad days to work | Tested by |
|---|---|---|---|
| Drainage, basins, spillways | P | design storm, outlet blocked, late second peak | Bench `basin` |
| Storm drains and channels | P | top flow, tailwater | `pipe` when full; open channel is a **gap** |
| Grading and utilities | P | least cover, crossing pipes | Calculator |
| Footings: bearing, settlement, sliding, overturning | P | high water, uneven load, soft layer | Bench `footing` (settlement by both spreads) |
| Piers or improved ground | P | as above | Calculator; **gap** as a system |
| Shoring and excavation | P | water higher than logged, surcharge, one strut lost | `frame` for wall and struts, with the earth pressure as givens; base heave is a **gap** |
| Building over occupied space, lifts | P | half-built and unbraced, wind during erection | Bench `frame`, one scenario for each stage |
| Compaction and test acceptance | P | a failed test retested, the wrong curve | Reading |
| Estimates against plans | P | none | Calculator |

### Structural, 6 hidden

| Work | Basis | Bad days to work | Tested by |
|---|---|---|---|
| Wind and earthquake through roof and walls | P | either direction, twist, a wall line lost | Bench `lateral` |
| Roof deck, joists, beams, columns | P | uplift, drifted snow, ponding | Bench `frame`; deck tables as givens. Ponding is a **gap** |
| Equipment supports and anchorage | P | earthquake with the tank empty and full | Bench `frame` and uplift; bolt groups are a **gap** |
| Connections | P | load off centre | Calculator; **gap** as a system |
| Corrections carried through drawings | P | one place missed | Reading: list every place the value stands |

## Gaps, in the order they seem worth closing

1. Which document governs, for every given (all disciplines; not a simulation).
2. Transformer, panel and generator loading with one unit out (electrical).
3. Pipe and duct networks with a branch shut (mechanical).
4. Voltage rise with backfeed (electrical).
5. Bolt groups, and open channels (structural, civil).

The order is a judgement from the counts above. No score was measured.
