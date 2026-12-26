// Generated from crates/om-ares/src/view.rs by ts-rs. Do not edit.
export type Digest = string;
export type RunId = string;
export type RunSummary = { id: RunId, 
/**
 * The digest of the plan its record names (in a coordinated run, of the
 * coordinator's policy); `null` while it has no whole record.
 */
plan: Digest | null, 
/**
 * For a run started here, the plan's digest in the plan library.
 */
library: Digest | null, 
/**
 * The name, in the principals file, of the one who started it; for a run
 * added by `om-ares runs add`, the name given with `--as`.
 */
started_by: string, 
/**
 * The `edge.log` place of the entry that started or added it.
 */
started_seq: string, state: RunState, };
export type RunState = { "kind": "starting" } | { "kind": "running" } | { "kind": "closed", head: Digest, outcome: string, } | { "kind": "stopped", by: StopBy, } | { "kind": "failed", hole: string, };
export type StopBy = "coordinator" | "seat" | "edge" | "wall";
export type AgentStatus = { name: string, chain_head: Digest, entries: string, };
export type OpenProposal = { agent: string, 
/**
 * The coordinator's entry that took it in: its receipt.
 */
entry: Digest, proposal: Digest, why: string, approach: string, 
/**
 * What it asks the coordinator, when it asks something.
 */
ask: string | null, };
export type SentNudge = { agent: string, 
/**
 * The coordinator's entry that sent it: its receipt.
 */
entry: Digest, nudge: Digest, text: string, };
export type RunStatus = { summary: RunSummary, agents: Array<AgentStatus>, 
/**
 * The `seq` of the last entry of the run's `events.log`.
 */
events_head: string, 
/**
 * The run is under way and its plan has a seat; `false` once it has closed.
 */
seat: boolean, 
/**
 * Both only while a person can act on the run, oldest first; of the
 * nudges the newest [`MAX_NUDGES`](crate::seat::MAX_NUDGES).
 */
proposals: Array<OpenProposal>, nudges: Array<SentNudge>, };
export type RunList = { runs: Array<RunSummary>, next: RunId | null, };
export type StartRun = { plan: Digest, 
/**
 * The task, 1 to `MAX_TASK_BYTES` bytes of UTF-8.
 */
task: string, 
/**
 * Must say what the plan says ([`PlanRow::seat`]); a request that differs
 * is refused and nothing is started.
 */
seat: boolean, };
export type EventSource = { "kind": "loop" } | { "kind": "tap", agent: string, } | { "kind": "coord" } | { "kind": "engine", request_id: string, } | { "kind": "seat" } | { "kind": "edge" };
export type EventBody = { "kind": "loop_entry", entry: string, prev: Digest, } | { "kind": "coord_entry", entry: string, } | { "kind": "engine_call", turn: number, attempt: number, ticket: string, frame: Digest, core: Digest | null, } | { "kind": "seat_act", act: SeatAct, principal: Digest, } | { "kind": "cut", bytes: string, } | { "kind": "end", head: Digest, };
export type RunEvent = { seq: string, source: EventSource, receipt: Digest, body: EventBody, };
export type SeatAct = { "kind": "nudge", agent: string, text: string, } | { "kind": "order", agent: string, nudge: Digest, } | { "kind": "answer", agent: string, proposal: Digest, verdict: SeatVerdict, } | { "kind": "cancel", agent: string, };
export type SeatVerdict = { "kind": "approve" } | { "kind": "amend", text: string, } | { "kind": "stop", text: string, };
export type SeatReceipt = { edge_seq: string, message: Digest, coord_entry: Digest, };
export type LogName = { "kind": "loop" } | { "kind": "coord" } | { "kind": "tap", agent: string, } | { "kind": "events" } | { "kind": "edge" } | { "kind": "seal" };
export type ReceiptView = { digest: Digest, run: RunId, log: LogName, place: string, path: Array<Digest>, head: Digest, };
export type LegVerdict = "pass" | "fail" | "not_run";
export type ReplayLeg = { name: string, verdict: LegVerdict, first_fault: string | null, };
export type ReplayVerdict = { run: RunId, legs: Array<ReplayLeg>, verdict: LegVerdict, edge_seq: string, };
export type FactsSheet = { digest: Digest, generated_from: string, body: string, };
export type Method = "get" | "post";
export type RouteClass = "public" | "read" | "act" | "own";
export type RouteRow = { method: Method, path: string, class: RouteClass, };
export type Limits = { runs_page: number, task_bytes: number, };
export type PlanRow = { name: string, digest: Digest, 
/**
 * A run of it has a seat, and `StartRun.seat` must say so.
 */
seat: boolean, };
export type EdgeInfo = { version: string, routes: Array<RouteRow>, limits: Limits, plans: Array<PlanRow>, 
/**
 * The page the edge serves: the digest of its manifest.
 */
app: Digest | null, };
export type EdgeError = { status: number, code: string, hole: string | null, detail: string, };
