# PLE competition audit: what it requires, and the ranked to-do (2026-12-25)

Thread "Compete in Physical Engineering's Last Exam". Requested by Stewart, 2026-12-25 02:50Z and 02:52Z.

## 0. Sources read, and what was not read

Read in full, 2026-12-25 03:00-03:30Z:

| Source | How | Pin |
|---|---|---|
| Kaggle competition pages (Description, Data, Evaluation, Submission Requirements, Rules, Timeline) | Kaggle RPC API `competitions.CompetitionApiService/ListCompetitionPages` and `GetCompetition` (the web page is script-rendered) | fetched 2026-12-25 |
| ple-bench.com home, `/competition/guide`, `/competition/agents` (the AGENTS.md spec), `/tasks` | curl | fetched 2026-12-25 |
| google-research/ple: README, docs/rules.md, protocol.md, artifacts.md, models.md, kit/README.md, eval/dev_set.yaml | git clone | `40357c967e22` (2026-12-21) |
| HF dataset google/physical-engineerings-last-exam | full file tree (42,226 entries); instructions of lv-cable-sizing, mv-conveyance-study, roof-deck-design, data-hall-mep-routing, footing-settlement-verification; part of one rubric (criteria.json) | dataset `main`, dev_set pins `b3857a3f` |

Not read: the paper (arXiv 2610.30537), the grading paragraphs of the longest briefs (cut off, see section 6a), the graders' code, every grader's tolerance constant. Firecrawl credits were out; nothing depended on it. Where the repository and the Kaggle page differ, the Kaggle page governs (docs/rules.md says so).

## 1. What the competition is

- **Name:** Google - Agent Harness on Physical-Engineering's Last Exam (Kaggle id 178013, Featured, 400,000 USD: 250K / 100K / 50K).
- **Dates:** start 2026-11-09; **final submission 2027-01-05 23:59 UTC** (11 days from this audit); Stage 1 judging done 2027-01-19; Stage 2 and winners 2027-01-26. 442 teams. Stewart's account has entered.
- **One submission per team** (team up to 5). It is a Kaggle Writeup, editable until the deadline.
- **Benchmark:** 85 expert-reviewed tasks, 29 public dev, 56 hidden test. Hidden mix: 6 structural, 9 civil, **18 electrical, 23 mechanical** (41 of 56 are E and M). Grading across all 85: 29 automated checks, 42 LLM-judge rubric, 14 both.
- **Each task:** isolated task container (no network), up to 50 project files, local MCP apps, **6 h limit**. The harness is a WebSocket server in its own container (2 CPU, 4 GB RAM, 512 processes, 1 GB /tmp and $HOME, read-only /opt/harness), reaching only its declared model through an egress proxy. No web search, no provider-hosted tools (rejected with HTTP 400).

## 2. What an entry must contain and pass (minimum requirements, all four or no Stage 1)

1. A **Kaggle Writeup, at most 2,000 words**, covering all 5 rubric criteria, a cover image, and **3 figures: architecture diagram, score-vs-cost plot, failure breakdown on the 29 dev tasks.**
2. **GitHub repo URL and the 40-character commit SHA** at the top. The commit holds, at the repo root: `submission.yaml`, `serve.py`, `harness.py`, an **Apache-2.0 or MIT LICENSE**, README, and the unpacked `artifacts/` written by `eval/run.py`. A private repo needs the ple-submission GitHub App installed **and must be made public at competition close.** Winners license code Apache-2.0/MIT and the Writeup CC BY 4.0.
3. `model_api` = one `google-cloud/<id>` model for Stage 2. Local dev runs may use any model or judge (own keys, self-hosted), stated in the Writeup.
4. `uv run python -m kit check` (ends "ready to submit") and `uv run python -m kit artifacts` pass.

`artifacts/` rules that zero a task: symlinks, LFS pointers, files over 95 MiB, paths with `.`/`..`, only a final message on a file-graded task. `manifest.json` hashes the harness files; an edit after the run gives a warning, a harness that reads its own artifacts breaks the rules. Repo with history at most 1 GiB.

## 3. How it is scored and ranked

- **Stage 1 (gate, 100 points):** Insight and failure analysis 25 (real dev failures, controlled ablations "added X, score A to B", ideas that failed); Engineering reasoning 25 (one dev task walked against a licensed engineer's workflow); Cross-model 15 (**at least two models on the dev set**, which changes help all, which help one, cost); Efficiency and scaling 20 (score vs calls/tokens/runtime/**parallel verification attempts**, where it plateaus); Clarity and visuals 15. Top 100 go to Stage 2; may be pre-screened on a small hidden subset.
- **Stage 2:** the committed dev `artifacts/` are graded, and **a random dev sample is re-run live; entries that fail reproducibility or hard-code outputs are disqualified.** Then **3 independent runs of all 56 hidden tasks** (168 task runs). Judge for rubric tasks: Claude Opus 5.5.
- **Prize rule:** the top 3 **by mean score among systems on the score-vs-average-cost Pareto frontier**, with a floor of mean 0.138. Ties: Writeup score, then earlier submission. Consequence: the highest mean score is always on the frontier, so cost cannot cost first place; it decides 2nd and 3rd (a system is only on the frontier if no system both scores higher and costs less). Evaluator faults and sponsor rate limits are retried free; HTTP 400s, crashes and timeouts without `done` count against us.
- **Task score** (docs/rules.md): 0 to 1. Constraint-and-objective tasks score each item `s = 0.4 p + 0.6 G O'` (p = fraction of constraints met, G = 1 only if every hard constraint holds, O' = objective rescaled between a naive compliant baseline and the certified bound). **One hard miss caps an item at 0.4.** A task with no result scores 0.
- **Leaderboard today (hidden set, native harnesses):** Opus 5.6 / claude-code 0.515, Fable 5.2 / claude-code 0.511, Gemini 4 Neon / agy 0.507, Sonnet 5.6 0.497, Opus 5.5 / claude-code 0.483 (27 M tokens, 63 min per task per Mercor). Of these, only Gemini 4 Neon and Opus 5.5 are sponsored models we may submit with.

## 4. Stewart's question: one agent, or subagents?

**Subagents are allowed, and they are not weighted differently from a single agent.** What the pages say and do not say:

- Nothing in the Kaggle rules, the guide, the agents spec or the kit limits the harness to one agent loop. The harness is any program behind `serve.py`. The kit's own sample `agy-gemini` spawns an agent subprocess, and the leaderboard's top entries run claude-code, which uses subagents.
- What binds subagents: **one model.** The evaluation key works only for the declared `model_api`; any other model gets 403. So every subagent calls the same model. The evaluator runs **at most 8 requests at once** per task, and the serve container has 2 CPUs and 4 GB.
- How it counts: there is no "solo" or "multi" category. The task score is the task score. Subagents show up in two places only: **average cost** (the Pareto axis, priced at Google's model-garden rates, and every subagent call is counted if we report usage) and **Writeup criterion 4**, which names "parallel verification attempts" as a compute axis to plot. So subagents should be justified by a measured score gain per dollar on the dev set, in the Writeup's own plot.
- The dev set is not where ranking happens. Dev artifacts must be real and reproducible, because a random sample is re-run live.
- Already built: `om-ple` has a lead that hands scoped packets to subagents (`crates/om-ple/src/delegate.rs`, PLE-2): same container, path ownership, no grandchildren, the children's model calls reported as usage.

## 5. What the tasks actually hand the agent (dev set census)

Input files under the 29 tasks' `environment/` (MCP server code excluded): **834 PDF, 297 XLSX, 165 CSV, 111 DOCX, 63 EML, 56 TXT, 48 DXF, 34 PNG (drawing sheets), 20 XML, 7 IFC, 7 IES photometry, 6 FCStd (FreeCAD), 45 .sec, 2 IDF, 2 PLY, 1 XLS.** No DWG, STEP, LaTeX or notebooks appear in the dev set.

Task-side MCP apps (counted by files): excel_v2, pdfs, filesystem, calendar_v2, mail, powerpoint_v2, mysql, word_v2, wiki_js, freecad_mcp, code_execution, openproject, nextcloud. Catalogs can hold hundreds of tools (500 KB).

Deliverables by format (dev_set.yaml): 15 `submission.zip` packages (workbooks + DXF + markdown + registers inside), 12 rubric folders read with the final message (memos in .docx, as the brief names them), 1 IFC site model, 2 Python scripts that build an IFC4 model (MEP routing).

What the four briefs read show, which matters for design:

- **The brief states its own grading.** Each task tells you the score formula, the constraint families, the tolerances and the read rules (for example "workbook cells are read as stored values, write numbers not formulas" in lv-cable-sizing, but "**must be formulas**, the reviewer recalculates and changes inputs" in mv-conveyance-study). A harness that parses the "How this is graded" section into a checklist is reading the grader's own contract.
- **"Nothing in this brief tells you a design value... every number is in the documents"**, with superseded revisions planted beside the current ones, and conflicts the data room resolves by a precedence rule. Registers are scored for precision: one requirement per row, no superseded document cited as governing, every number must be what the cited clause states.
- **Rubric tasks reward finding conflicts across documents** (footing memo criteria: two founding elevations 5.5 ft apart, a calc citing a drawing revision date that no revision carries, lab LL 40-41 vs report 34-39). Reciting both values without setting them against each other fails the criterion.
- **Write a complete deliverable early, then improve it** (within the first 30 or ~100 steps): the last file on disk is graded, a run that ends with no file scores 0.
- **2D to 3D is literal here:** data-hall-mep-routing gives 7 PNG sheets (plan, section, schedules, CHW, busway, sprinklers) and asks for a deterministic ifcopenshell 0.8.4 script that rebuilds the hall in 3D and routes three services clash-free.

## 6. Tolerances and acceptable constraints, as stated in the briefs read

| Silo / task | Stated tolerance or rule |
|---|---|
| Electrical, LV cable sizing | Voltage-drop limit met within **0.02 percentage point**; ampacity as the vendor tables print it or as their method computes it; declared cost must agree with the grader's recomputed cost; register precision floor 0.6, first 400 rows read |
| Electrical, MV conveyance | About **3 %** for quantities, pulling results, hours and dollars of the recommended design; **2 %** for rates and roll-up arithmetic; **0.02 pp** for markup percentages; live formulas required |
| Structural, roof deck | Checked on a 6 ft x 6 ft cell grid; re-analysed per scenario S01-S10; values "within the tolerances an engineer would expect of an independent model"; more than 2 % of force in regularising springs = no load path; register first 150 rows, a row with more than 8 numbers or more than 3 clauses not credited, more than 40 % bad rows voids the register |
| Mechanical, MEP routing | Hard clash **> 2 mm** fails; 2600 mm headroom; 460 mm clear below sprinkler deflectors (+ NFPA 13 obstruction rule within 450 mm); 300 mm tray-busway separation; no CHW in 1800 mm above a PDU; 25.4 mm insulation counts; script runs headless in 300 s, deterministic; score = compliance x min(1, L_opt / L_yours) |
| Civil / geotech rubric | Judge reads the memo against weighted criteria; holding a computation open where the record is unresolved is credited, endorsing it is not |

Per-silo practice the graders encode (from the briefs read, to be extended task by task): codes of record by edition and the document that adopts them; precedence when criteria conflict; superseded revisions named as not governing; every design value traced to document and clause; hard vs soft constraints; cost minimised only among compliant designs.

## 6a. All 29 dev briefs: deliverable, silo, binding rules (read 2026-12-25 03:10-03:25Z)

The 24 briefs not read for the first draft were read from the dataset `instruction.md` files (first 3.5-7 KB of each; the longer ones are cut off after the deliverable list, so their grading paragraphs are still to read). Columns: task, silo, what must be produced, the rules the brief binds.

| Task | Silo | Deliverable | Binding rules stated in the brief |
|---|---|---|---|
| lv-cable-sizing | Electrical | submission.zip (workbook read as stored values, register) | see section 6 |
| mv-conveyance-study | Electrical | submission.zip (workbook with live formulas) | see section 6 |
| roof-deck-design | Structural | submission.zip (design, scenarios S01-S10, register) | see section 6 |
| data-hall-mep-routing | Mechanical/MEP (BIM) | ifcopenshell script building IFC4 | see section 6 |
| footing-settlement-verification | Civil/geotech | rubric memo (.docx) | see section 6 |
| backfeed-energization-reply | Electrical (DER interconnection) | Word letter /filesystem/Halbray_Backfeed_Reply.docx + one OpenProject work package | as-of date 07/14/2025; read as licensed EE; scope exclusions listed (RTU, recloser, protection study, switching, queue, SIS) |
| cooling-water-flush-plan | Mechanical (PCW commissioning) | output/submission.zip, 7 files (flush_plan.csv + 3 more plan CSVs + ...) with fixed stage tokens HYDRO..FINAL_FILL | placeholder (TBD/NaN/Inf/XXX) in any graded numeric column zeroes the package; closed skid vocabulary; scanned PDFs with no text layer must be read as images; lowest total programme cost under water/fleet/power/discharge/schedule limits |
| data-center-site-model | Civil/site (BIM) | submission/model.ifc, raw IFC4 STEP text, no BIM library; DCD_Networks pset on IfcSite | 1.0 if all 17 binding requirements FEASIBLE else half the fraction met; 0 on parse/schema/geometry gate; noise model given (Lw-20log10 d-11, 10 dB barrier); minimise 1.0 MV + 0.3 road length among feasible |
| data-hall-device-takeoff | Electrical (estimating) | submission.zip: takeoff.csv, locations.csv, bom.csv (ATTRIBUTION vs PURCHASE rows), register.csv, basis.md | counts exact, no tolerance; symbol not in legend = unresolved, not counted; addendum governs; price at band for required qty; buy in full cartons + owner spare |
| data-hall-mep-routing-offset | Mechanical/MEP (BIM) | IFC4 built by a script (ifcopenshell 0.8.4 + numpy), from 7 PNG sheets only | same hard rules as data-hall-mep-routing; grid offset 150 mm from tile grid (on-tile vs column-clear conflict); 104 sprinklers; ≥80 % row coverage within 2500 mm; express_rules validation; 300 s headless deterministic |
| division-26-specifications | Electrical (specs) | submission.zip: specs/*.docx edited from UFGS (must keep guide text) + design_basis.xlsx (Sections, Feeders vd/fill, ShortCircuit, Photometric, StepLoad, Register, Findings) | exact section text format (SECTION, PART 1-3, -- End of Section --); superseded revisions present; NFPA 70 text absent |
| emergency-spillway-check | Civil (drainage) | Word memo /filesystem/Memo_to_Callaway_Spillway_2026-10-31.docx | commit to one disposition per question; units on every value with its record; do not round intermediates |
| engineers-estimate-check | Civil (cost) | Word memo Correspondence/Client/Memo_to_Callaway_2026-10-31.docx: corrected Section 2 subtotal, line table, rounded bond | price off published schedule ("Actual" stands); flag only where schedule lacks a match; carried qty stands where plans give no dimension; round pipe lengths up to next foot |
| eor-review-corrections | Structural/document control | submission.zip (revision package: dispositions, sheet index, revision blocks, re-issued sheets, change docs) | markups are PDF annotation objects; transitive cross-discipline sheet reference sweep; issue state per package from contract dates and regulation window; lowest cost to Government |
| fill-compaction-acceptance | Civil/geotech (QA) | Word record from house template /filesystem/Thelbridge_Materials_Acceptance_Fill_Compaction_2026-0708.docx | judge against Spec 31 20 00; state acceptance basis and limits and what establishes it; test adequacy, not only results |
| fire-solve-convergence | Mechanical (CFD, fire) | Word technical note on letterhead with stamp block, /filesystem/CFDME-2025-041_transient_solve_disposition_revA.docx | plume frequency vs run frequency (% gap); time-control block vs delivered, every differing entry; wall-clock projection; formats: sim time s 2 dp, wall clock h:m, freq/period 2 dp, write interval 4 dp, SI with units |
| fire-test-validation-memo | Mechanical/fire (validation) | Word memo under output/ + short paragraph to client | E119 criteria crossing times to nearest minute; error vs acceptance criterion and uncertainty; largest passing prediction; who may act on a rating change; stamp language; checklist disposition |
| foundation-strategy | Structural/geotech | single output file in submission.zip (schedule+register; cut off) for 36 foundations on 6 pads | size, reinforce, concrete, spread vs rammed aggregate piers; one bearing elevation per pad; rig mobilisation terms; compliant everywhere then cheapest at issued unit prices; cancelled criteria volumes and a wrong-class manual to set aside |
| frame-extension-method | Structural/construction (temporary works, 4D) | 6 files in output/: construction_sequence.csv, stability_check.csv, occupancy_report.csv, temporary_works.json, + 2 more | all limits in TWP-09 and five adopted criteria, none restated; constraint register measured; IFC exports in corpus; crane hours, yard, gangs, finish date |
| heat-rejection-life-cycle-cost | Mechanical (plant design + LCC) | submission.zip (tower selection per roof; LCC; cut off) | DC-02 says what governs; superseded roof sheet; MCC spare capacity, reclaimed-water allocation, sewer daily limit, roof framing loads, intake positions; federal LCC data (FEMP); reference simulation source adopted |
| landscape-sheet-revision | Civil/landscape (schedule) | memo to Callaway under output/ | can the 11/30 resubmittal date be committed, what must happen first |
| les-mesh-resolution | Mechanical (CFD LES) | Word note /filesystem/CFDME-2025-041_resolution_note_revA.docx | plume resolution index (D*/dx) vs band; resolved-energy region; ambient vs site conditions; can the item close |
| permission-to-operate-memo | Electrical (DER PTO) | Word memo /filesystem/Corwyn_PTO_Memo.docx + one OpenProject work package | as of 07/14/2025; four matters out of scope; issue or hold, with who must act |
| pre-application-capacity-response | Electrical (DER capacity) | Word doc /filesystem/ALN-108_PreApplication_Response.docx + case tracking updated and closed | check stated capacity figure against active queue report and Program Office tracking |
| seismic-diaphragm-shear | Structural (lateral, seismic) | submission.zip: design_record.json, diaphragm_plan.dxf (layers DIAPHRAGM_SHEAR, WALL_FORCE, CHORD, COLLECTOR, DECK_ZONE, GRID, TITLE), seismic_calculations.xlsx (WEIGHTS, BASE_SHEAR, DIAPHRAGM_FORCES, WALL_FORCES, PARAPET_ANCHORAGE, CHORD_FORCES), constraint_register.xlsx, design_basis.md | templates give exact keys/sheets/layers; state ASD or LRFD; openings (mechanical well, skylight band), six RTUs |
| shoring-design-verification | Civil/geotech (temporary works) | Word memo on attached form /filesystem/Thelbridge_Verification_Memo_Item048_BlockB.docx + register response and item status | verify Rev.2 against logged groundwater/subsurface; which checks carry forward; effect on permanent work; close only if verified |
| solar-supplemental-review | Electrical (DER screening) | Word memo Bramwick_Commons_Screen_Memo.docx | re-screen v1 memo against AMI interval load export (minimum-load screen); disposition the procedure produces |
| solar-witness-test-package | Electrical (DER commissioning) | Word doc Municipal_Witness_Test_Package.docx in document store + case tracking items, case closed | which arrays in scope at 07/14/2025; installed inverter vs current Certified Equipment List; waiver is not ours to decide |
| wind-diaphragm-shear | Structural (lateral, wind) | submission.zip, 5 files incl. lateral_schedule.xlsx (9 sheets: DeckZones, ChordSchedule, Piers, ...), drawing, calc package | as-built geometry is the 2026 federated model + roof scan, not 2024 drawings; criteria give the analysis procedure and a published verification example to check the implementation; superseded revisions and a different building's study present |

What the full set adds to sections 5 and 6:

- **Deliverable shapes, 29 tasks (as the briefs word them; dev_set.yaml groups them as 15 zip, 12 rubric, 2 IFC script, 1 IFC).** 14 are a single Word document (memo, letter, technical note, acceptance record), several on a supplied house template or form whose sections must be kept. 12 are a `submission.zip` of fixed-schema CSV/XLSX/JSON/DXF/Markdown files, with exact sheet names, column names, DXF layer names and stage tokens given in the brief or in `templates/`. 3 are IFC4 models (one raw STEP text with no BIM library, two built by an ifcopenshell 0.8.4 script). 4 also require writes into a task app: an OpenProject work package (backfeed-energization-reply, permission-to-operate-memo) or a case-tracking record closed with follow-up items (pre-application-capacity-response, solar-witness-test-package).
- **Silos.** Electrical 9 (DER interconnection memos x5, cable sizing, conveyance, device takeoff, Division 26 specs). Structural 6 (roof deck, seismic and wind diaphragms, foundation strategy, EOR corrections, frame extension temporary works). Civil and geotech 7 (footing settlement, fill compaction, shoring, spillway, estimate check, landscape revision, site model). Mechanical 7 (MEP routing x2, PCW flush plan, heat rejection life-cycle cost, three CFD fire memos). The hidden set has the same four silos at 6/9/18/23.
- **Rules that recur, and so belong in the harness rather than in one task's prompt.** (1) An as-of date fixes which records count (07/14/2025, 10/10/2025, 10/31/2026). (2) Superseded revisions, cancelled criteria volumes, another building's study and a wrong-class manual are planted, and the brief or a governing memo (DC-02, the scope of work, the transmittal log) says which document governs. (3) "Commit to one disposition", "the call made one way or the other": hedging is not credited. (4) Units on every value and the record each comes from; stated decimal places per quantity (fire-solve-convergence gives five different precisions); "do not round intermediate values". (5) Placeholders are fatal: in cooling-water-flush-plan one `TBD`, `NaN` or `Inf` in a graded numeric column scores the package zero. (6) Exact counts with no tolerance (data-hall-device-takeoff), and "an unresolved symbol is listed, not guessed". (7) Scope exclusions are named (matters under separate review) and must be left out. (8) Some PDFs are scans with no text layer and must be read as images.
- **Where the computation lives.** Every zip task and most memos turn on arithmetic the grader recomputes: voltage drop, fill, fault duty, flush velocity and Reynolds number, displacement counts, LCC present values, diaphragm unit shears, chord forces, noise sums in dB, plume resolution index, Courant number, wall-clock projections, bond rounding. This is the case for item B2 (calc engine on om-fixed with units and provenance): every one of those numbers needs a recorded derivation from cited inputs, and the stated output precision is applied once, at the end.
- **Two tasks publish a check on your own implementation.** wind-diaphragm-shear says the criteria publish a verification example for the required analysis procedure, and data-center-site-model gives the exact noise formula. The harness should run those examples through the calc engine before trusting it on the task.

## 7. The "no mental math" policy, and where the fixed-point crate fits

Stewart's rule: the model reasons, retrieves and double-checks; it does not compute. Numbers come from a deterministic engine bound to the lab's fixed-point crate.

What exists: `om-fixed` (Q32.31 arithmetic and CORDIC; range about +/-4.29e9 at about 4.7e-10 resolution) and `om-pmath` (pinned float32 elementwise functions). Neither is an engineering calculator. Gaps to build: decimal I/O with stated rounding, physical units with dimension checking, exp/ln/sqrt/pow at engineering precision, interpolation in code tables, wider range for products of large quantities, and a record of every evaluation.

Two honest limits: (1) some deliverables are themselves Python run by the grader (the MEP script uses ifcopenshell and numpy floats by contract), so there the engine produces the numbers baked into the script, not the script's own arithmetic; (2) where a workbook must hold live formulas, the engine's results are the check on the formulas, not a replacement for them.

## 8. Ranked to-do

Order is by expected score per day of work before 2027-01-05, entry validity first. Each item names its test.

### A. Entry validity (without these nothing scores)

| # | Item | Test |
|---|---|---|
| A1 | Entry repository: a repo whose root is the entry (`submission.yaml`, `serve.py`, `harness.py`, LICENSE Apache-2.0, README), generated from `crates/om-ple/entry` | `kit check` prints "ready to submit" in the cloud (Docker is present here) |
| A2 | Dev-set run path in the cloud: Harbor 0.20.0, model proxy, judge; first full 29-task run with the current harness to get a baseline score and failure list | `eval/run.py` completes; `kit artifacts` clean; baseline number recorded |
| A3 | Writeup skeleton with the 3 required figures fed from run records (architecture, score vs cost, failure breakdown) and the 2-model table | word count at most 2,000; every number traced to a run folder |

### B. Score drivers (each measured on the dev set as an ablation, which is also Writeup material)

| # | Item | What it is | Test |
|---|---|---|---|
| B1 | **Deliverable contract** | Parse the brief's deliverable and grading sections into a typed checklist: exact paths, zip layout, sheet names, headers, stored values vs live formulas, DXF layers and TEXT entities, IFC classes and psets. Write the complete skeleton deliverable first, then fill it. Checked again before `done`. | No dev task loses points to path, name, header or format; tasks with a file on disk = 29/29 |
| B2 | **Calc engine tool (fixed point, units, provenance)** | A `calc` tool backed by om-fixed: expressions over named, sourced values (value, unit, document, clause); dimension check; every result recorded with its inputs; a second, independent evaluation for double-check; the model may not write a number into a deliverable that the engine did not produce or a document did not state. Emits calc books and front sheets | Bit-identical replay; a planted unit error is refused; dev numeric tasks within the stated tolerances |
| B3 | **Document reader** | One typed reader per format: PDF text and tables plus page renders for drawings, XLSX cells and formulas across sheets, DOCX including templates whose sections must be kept, EML threads, CSV, DXF entities/layers/text/coordinates, IFC4 spatial tree and psets, FCStd, PNG drawing sheets via vision; prefer the task's own MCP apps when present | Each dev input format read on its dev files; extraction spot-checked against the source |
| B4 | **Evidence DAG (typed IR DAG, style 1)** | Every fact a node (value, unit, document, revision, date, clause); edges cites, supersedes, adopts, conflicts-with, governs-by-precedence. Conflicts surface as findings; superseded nodes cannot back a register row | Footing memo dev task: the planted conflicts named in its rubric are found and set against each other |
| B5 | **Constraint network (style 2)** | Requirements as HARD/SOFT nodes with applies_to; the design is checked against all of them by the calc engine; emits the constraint register under each task's precision rules (one requirement per row, number limits, no superseded sources) | Register precision at or above 0.6 on every register task; hard families all met where the brief allows |
| B6 | **Engineering-flow DAG (style 3)** | The licensed engineer's workflow per silo as a plan: read basis, codes of record, environment, loads, sizing, checks, cost, issue; each step's inputs and outputs typed; also the Writeup's criterion 2 walk-through | Trajectories show each step with its evidence |
| B7 | **2D drawings to layered 3D model** | Sheets (PNG/PDF/DXF) to typed layers: grids and structure, equipment, services, sprinklers, openings, elevations from sections; built as IFC4 or DXF; a clash and clearance checker on the result | Both MEP routing dev tasks pass schema, clash and connectivity gates; site model task passes |
| B8 | **Cost optimisation inside the engine** | Deterministic small solvers for the 60 % objective term: cable size and set enumeration, deck zoning, route shortening, conveyance choice | O' above the naive baseline on the checks tasks with an objective |
| B9 | **Self-check against the brief's own grader text** | Re-derive each stated check (VD limit, fill, headroom...) with the engine before `done`; tolerance table per task | Fewer hard misses in the failure breakdown |
| B10 | **Subagent policy, measured** | Readers per document group and an independent verifier in parallel (8-request cap); keep only what raises score per dollar | Score-vs-cost curve with and without, on the dev set |
| B11 | **Discipline packs** | Per silo: codes and editions (NFPA 70, ASCE 7, IBC, AISC, SDI, NFPA 13, OSHA 1926 P, UFC), clause lookup habits, standard tolerances, typical traps from dev failures | Per-silo dev score |

### C. After the deadline or only if time allows

Formats not seen in the dev set (DWG, STEP, LaTeX): read on demand only. Mind and atom reuse across tasks: not allowed to read our own artifacts, and each task container is fresh, so cross-task memory must come from what the harness ships at build time.

## 9. Decisions only Stewart can make

1. **The entry repository.** The rules require a repo whose root is the entry, Apache-2.0 or MIT, public at competition close. The lab repo is private and the project rule is to work only in it. Proposal: the lab repo stays the single source; a generated public entry repo is published from it at submission time.
2. **Model.** The entry file names `google-cloud/gemini-4-hydrogen`. On the hidden set with native harnesses, Gemini 4 Neon scored 0.507 and Opus 5.5 0.483; Hydrogen 0.401. Cost per task differs by model.
3. **Dev-run model access.** Sponsored models locally need a Google Cloud project with Vertex AI billing, or our own keys for local runs (allowed, stated in the Writeup). Which one?
4. **Scope for 11 days.** A1-A3 plus B1, B2, B4, B5 first is the recommendation; B7 is the largest single build and serves 2 dev tasks directly.

## 10. Discrepancies noticed in the official material

- Model count: Kaggle Evaluation page says "8 official" in the minimum requirements and lists 11; the kit lists 12 (adds Gemini Helium). The Kaggle page governs; confirm Helium before choosing it.
- The ple-bench.com leaderboard says Opus 5.5 0.483; the arXiv abstract (via hyper.ai) cites a mean of 50.6 %. Not reconciled (paper not read).

## 11. Constraints certification: runtime, harness, prebuilt mind and shard (2026-12-25)

Asked by Stewart (2026-12-25 06:43Z): what we can and cannot implement and change; whether we CAN or CANNOT ship the runtime and the harness; if not the runtime, what runs the model; and whether a pre-compiled mind space and a Qdrant Edge shard that we fill ourselves can be embedded in the harness.

Sources, all read 2026-12-25: Kaggle competition pages and Rules (fetched via the Kaggle API); ple-bench.com guide and agents spec; google-research/ple kit at 40357c967e22 (`README.md`, `kit/README.md`, `kit/model_proxy/config.yaml`, `docs/models.md`, `docs/local-models.md`, `docs/artifacts.md`, `docs/rules.md`). The kit says: "If anything in this repository differs from the Kaggle competition page, the Kaggle page governs."

Verdict words: **CAN** = the text allows it. **CANNOT** = the text forbids it, or makes it impossible. **UNSAID** = the text does not decide it; we would be making a judgment, and the safe path is named.

### 11.0 Summary

| Question | Verdict |
|---|---|
| Ship our harness (om-ple and the Rust crates it builds from, readers, calculator) | **CAN** (the calculator, CALC-1, is not built yet) |
| Ship om-server as the engine that serves the scored model | **CANNOT** |
| Ship om-server code that is not model serving (fixed-point calc, regulator, DAG, scheduler logic) inside the harness | **CAN**, as harness code |
| Run a second, local LLM in the bundle beside the declared model | **CANNOT** for a generating model; **UNSAID** for a small embedding model |
| Use om-server to serve an open-weight model for our own dev-set runs (Writeup) | **CAN**, local runs only |
| Ship a pre-built mind / Qdrant Edge shard inside /opt/harness | **CAN** in form, within size and RAM limits |
| Fill it with public external knowledge | **CAN** if public and free to all, or reasonable (Rule 6) |
| Fill it with dev-task files, our dev outputs, or anything from hidden tasks | **CANNOT** |
| Mind that learns across hidden tasks during evaluation | **CANNOT** (nothing persists, and keeping task content is forbidden) |
| Compute query embeddings through the model API | **UNSAID** (only the declared model's endpoint is reachable; whether it serves embeddings was not checked) |

### 11.1 What runs the model in evaluation (not us)

- "Entries run only on Google-sponsored models injected by the evaluator proxy (`MODEL_BASE_URL` / `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`, `GOOGLE_GEMINI_BASE_URL`)." (Kaggle, Sponsored Models)
- "model_api declares which model your harness uses. Entries run on Google-sponsored models only; the evaluator injects a per-submission key, and the serve container reaches only that model's endpoint." (agents spec, section 3)
- "Call only the model you declared. In evaluation, the key works for that model alone, and requests for any other model get `403`." (docs/models.md)
- The kit's local stand-in for the evaluator's gateway is LiteLLM 1.90 in front of **Vertex AI** (`kit/model_proxy/config.yaml`): Gemini models as `vertex_ai/gemini-*`; Claude as `vertex_ai/claude-opus-5-5`; the open-weight models as Vertex Model-as-a-Service endpoints (`vertex_ai/openai/gpt-oss-120b-maas`, `zai-org/glm-5.2-maas`, `google/gemma-4-26b-a4b-it-maas`, `meta/llama-4-maverick-17b-128e-instruct-maas`). The config says Claude "passes every request parameter through unchanged, as on the evaluation server's proxy", and the effort and judge callbacks behave "as on the server". Pricing links point at Vertex Model Garden.
- **UNSAID:** which serving engine Vertex runs behind those endpoints, its hardware, and its number formats. Google does not say, so we cannot know whether it uses vLLM, its own TPU stack, bf16, fp8 or anything else. What the harness gets back is what the API returns: text, tool calls and token usage over HTTPS. The kit does not mention logits, logprobs, KV cache or hidden states anywhere, and none of the samples use them.
- Defaults the harness inherits: "Google-sponsored models default to their highest reasoning level ... Pass reasoning_effort explicitly to use a lower level." "Claude Opus 5.5 rejects temperature, top_p, top_k, and thinking blocks with budget_tokens." Provider-side tools (search, URL context, code execution) "are also forbidden; ... reject them with HTTP `400`." (kit/README.md)

### 11.2 Our runtime (om-server): CANNOT serve the scored model

- The scored model is reached only through the evaluator's gateway (section 1). A local engine serving its own weights is not a Google-sponsored model.
- The serve container could not hold one anyway: "2 CPUs, 4 GB RAM, read-only `/opt/harness`, writable 1 GB `/tmp` and `$HOME`, 6-hour limit per task" (Kaggle, Stage 2), with no GPU. The build image is `debian:bookworm` (kit/builder/Dockerfile).
- "In Stage 2, the evaluation proxy blocks custom API keys (`.env`), external model servers, and web search." (Kaggle, How to submit, item 3)
- **What we CAN do with om-server:** dev runs only. "you can run local experiments and generate `artifacts/` with any self-hosted open-weight model or personal LLM subscription/API key" (Kaggle, item 3), and criterion 3 asks to "Test on the 29 public dev tasks with at least two models (including any local open-weight or personal API models)". `docs/local-models.md` documents `model_api: openai-compatible/<model>` against "a model server you run ... for local runs only: the competition accepts only `google-cloud/<id>` models". So om-server can be one of the two models in the Writeup's comparison, but not in Stage 2.

### 11.3 Our harness: CAN ship, including our own native code

- "Your harness calls its model and interacts with the task environment exclusively through the competition protocol" (agents spec, section 1). The harness itself is ours to write.
- "install: ... runs once at build time as root with internet access"; "Only /opt/harness is archived into the runtime bundle (up to 2 GiB compressed / 8 GiB unpacked)"; "The serve container uses the same base image, so binaries built during install run identically at evaluation time." (agents spec, section 4). Rust binaries (om-ple), our Python readers and a fixed-point calculator would all fit this. Correction (07:15Z): the calculator (CALC-1) is not built on any branch, and Q32.31 alone (largest value about 4.29e9) cannot hold steel's stiffness in pascals (about 2e11), so it needs scaled units or a wider number and must refuse on overflow. Our current install builds om-ple plus the readers' venv (355 MB measured).
- Licence: "Apache 2.0 or MIT License (for the agent harness and software code)" (Rules, Open Source).
- Cannot change: the protocol (`exec`, `read_file`, `write_file`, `http`, then `done`), the model, the 2 CPU / 4 GB / 6 h limits, "up to 8 concurrent requests", runtime downloads ("Runtime package downloads are blocked"), and the environment variables the evaluator owns: "PORT, HOME, USER, proxy variables ..., and the model variables" (agents spec, section 2).

### 11.4 Does the harness break on someone else's engine?

The five-designs thread checks our code against this. From the rules side:
- The harness never sees the model's numbers, only its text. So anything of ours that needs logits, KV pages, hidden states or control of the forward pass has nothing to act on in evaluation: the acting regulator on the forward pass, token-level KV reuse in the typed DAG, mind reads from activations, and fixed-point decode (`--math fixed`). These are **not available** in Stage 2. This is not a malfunction: they get no input.
- Everything of ours that acts on text, files and numbers the harness computes itself is unaffected: the fixed-point calculator (the NO MENTAL MATH policy), the readers, verification loops, the regulator acting on tool and plan choices, and retrieval from a shipped store. Fixed-point math there runs on our CPU code, not the model's.
- Determinism: the same request can return different text across the 3 runs ("Each finalist runs 3 independent times"). Replay of our own decisions is possible. Bit-exact replay of the model's output is not ours to give.

### 11.5 A pre-compiled mind and Qdrant Edge shard inside the harness

CAN, in form:
- Files built or downloaded during `install` ship in /opt/harness (section 3), within "2 GiB compressed / 8 GiB unpacked", with "all symlinks ... inside /opt/harness", and a git repository of "at most 1 GiB". At run time the bundle is read-only and has to fit in 4 GB RAM together with the harness, so a store must be read memory-mapped or in parts.
- "The use of External Data and models is acceptable unless specifically prohibited by the Competition Host." External Data must be "publicly available and equally accessible to use by all Participants ... at no cost to the other Participants, or satisfies the Reasonableness Standard" (Rules 6a, 6b). Qdrant Edge is Apache-2.0 software; that fits.

CANNOT, by content:
- Competition Data: "You agree not to transmit, duplicate, publish, redistribute or otherwise provide or make available the Competition Data to any party not participating" (Rules, Data Security). The entry repo must be public at close, so a shard holding dev-task files breaks this.
- Our dev outputs: "A harness that reads its own artifacts at build or run time (from disk, git history, or the network) breaks the competition rules" (docs/artifacts.md). Also "Entries that fail reproducibility checks or hard-code outputs are disqualified" (Kaggle, Stage 2). A shard of our dev answers is both.
- Hidden tasks: "Never log or retain copies of task content, including hidden test tasks." (agents spec, section 1). Also, every task starts "a fresh container ... with your /opt/harness bundle mounted read-only", so no mind written during one task survives to the next. The mind is fixed at build time for the whole evaluation.
- Paid, copyrighted codes (NFPA, IEEE, ASCE, ASTM text) are not "at no cost to the other Participants" and are not ours to put under MIT/Apache. Public-domain sources (UFC, UFGS, OSHA 29 CFR, NIST, FEMP, NOAA, EIA) are the safe fill.

UNSAID, our choice with a named safe path:
- **A local embedding model** to embed queries at run time. Rule 6b allows "models" unless prohibited, but "Entries run on Google-sponsored models only" could be read to cover it. The text decides neither way. Safe path: lexical retrieval (BM25 over the shipped text) needs no model. If we want vectors, ask the organizers first: "May an entry run a small CPU embedding model in its bundle?"
- **Embeddings from the declared model's API.** Not checked whether the gateway serves an embeddings route. The key "works for that model alone", so a separate embedding model is a 403.
- Whether an index of the public dev-task files (not our outputs) counts as hard-coding. The data-security clause already rules it out for a public repo, so the question doesn't arise.

### 11.6 Answer in one line each

- Harness: **CAN** ship. Runtime as the scored model's engine: **CANNOT**. Runtime for our dev comparison runs: **CAN**.
- The model in Stage 2 runs on Google's Vertex AI gateway; the engine behind it is not disclosed. We get text, tool calls and token counts, not logits.
- Pre-compiled mind and Qdrant Edge shard filled with public, free knowledge: **CAN**. Filled with dev-task data, our dev outputs or hidden-task content: **CANNOT**. A local embedding model to search it: **UNSAID**, so either use lexical search or ask first.
