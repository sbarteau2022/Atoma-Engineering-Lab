// The page's own words for what the edge says in short ones.
//
// Provenance: written in this repository (packet EDGE-7, 2026-12-25). No
// source file is carried.

import { plain } from "./dom.js";
import type { EventBody, EventSource, LogName, RunState, SeatAct, StopBy } from "./view.js";
import { Refused } from "./wire.js";

const BY: Record<StopBy, string> = {
  coordinator: "its coordinator", seat: "a person", edge: "the edge", wall: "its time limit",
};

export function state(s: RunState): string {
  switch (s.kind) {
    case "starting": return "starting";
    case "running": return "running";
    case "closed": return `closed: ${spaced(s.outcome)}`;
    case "stopped": return `stopped by ${BY[s.by]}`;
    case "failed": return `failed: ${plain(s.hole)}`;
  }
}

export const spaced = (word: string): string => plain(word).replaceAll("_", " ");

/** The lane of an event: whose log it stands in. */
export function lane(s: EventSource): string {
  switch (s.kind) {
    case "loop": return "agent";
    case "tap": return plain(s.agent);
    case "coord": return "coordinator";
    case "engine": return "engine";
    case "seat": return "people";
    case "edge": return "edge";
  }
}

/** Short label for an event body kind, used in filter pills and badges. */
export function eventKindLabel(kind: EventBody["kind"]): string {
  switch (kind) {
    case "loop_entry": return "Loop";
    case "coord_entry": return "Coord";
    case "engine_call": return "Engine";
    case "seat_act": return "Seat";
    case "cut": return "Cut";
    case "end": return "End";
  }
}

const LOOP: Record<string, string> = {
  open: "opened its record", input: "read the clock and the stop flag", intent: "is about to act",
  turn: "took a turn", archive: "put part of its context away", attempt: "tried the gate",
  served: "was answered by its model", sealed: "was answered by its model, with a ticket",
  governed: "asked the governor", reset: "started again from a report",
  handed: "was handed files after a reset", user_turn: "was given a new message",
  text_yield: "ended its turn with text", redesign: "is to think again",
  outbox: "wrote to the coordinator", inbox: "read what the coordinator sent",
  close: "closed its record",
};
const COORD: Record<string, string> = {
  open: "opened its record", read: "read an agent's record", sent: "sent an agent a message",
  took: "took in an agent's message", close: "closed its record", asked: "asked its model",
  accept: "settled an order among messages", governed: "asked the governor",
  seat: "took in a person's act", seat_refused: "refused a person's act",
  lost: "stopped watching an agent",
};

export function act(a: SeatAct): string {
  switch (a.kind) {
    case "nudge": return `nudged ${plain(a.agent)}`;
    case "order": return `ordered ${plain(a.agent)} to think again`;
    case "cancel": return `cancelled ${plain(a.agent)}`;
    case "answer": return {
      approve: `approved what ${plain(a.agent)} proposed`,
      amend: `changed what ${plain(a.agent)} proposed`,
      stop: `stopped ${plain(a.agent)} on its proposal`,
    }[a.verdict.kind];
  }
}

export function event(b: EventBody): string {
  switch (b.kind) {
    // A kind this page has no words for is shown by its own.
    case "loop_entry": return LOOP[b.entry] ?? spaced(b.entry);
    case "coord_entry": return COORD[b.entry] ?? spaced(b.entry);
    case "engine_call": return `answered turn ${b.turn}, attempt ${b.attempt}`;
    case "seat_act": return act(b.act);
    case "cut": return `cut ${b.bytes} bytes that a crash left unfinished`;
    case "end": return "closed the run";
  }
}

export function log(l: LogName): string {
  switch (l.kind) {
    case "loop": return "the agent's record";
    case "coord": return "the coordinator's record";
    case "tap": return `the record of ${plain(l.agent)}`;
    case "events": return "the run's list of events";
    case "edge": return "the edge's own log";
    case "seal": return "the run's seal";
  }
}

/** What went wrong and, where the page knows it, what to do. */
export function fault(e: unknown): string {
  if (!(e instanceof Refused)) {
    return e instanceof TypeError ? "The edge does not answer. Is om-ares still running?"
      : e instanceof Error ? plain(e.message) : String(e);
  }
  const { code, detail, hole, status } = e.error;
  switch (code) {
    case "unauthenticated": return "The edge does not know this token.";
    case "not_taken": return "The coordinator has not taken this in yet, and may still do so. "
      + "Do not send it again: if it is taken, it appears in the events.";
    case "no_such_receipt": return "No closed run holds an entry with this digest. "
      + "Receipts of a run that is still open are found once it has closed.";
    case "no_plans": return "This edge was started without plans, so it starts no runs.";
    case "no_facts": return "This edge was started without a facts sheet.";
  }
  if (status === 403) {
    return `Your token does not allow this (${plain(detail)}).`;
  }
  return `${plain(detail)} (${plain(code)}${hole === null ? "" : `, ${plain(hole)}`})`;
}
