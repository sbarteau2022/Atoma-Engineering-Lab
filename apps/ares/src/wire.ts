// Everything that crosses the wire: the token, the requests and the stream of
// a run's events. No other file asks the network or reads JSON (G-APP-1), and
// every type of a body is the one generated from the edge's own.
//
// Provenance: written in this repository (packet EDGE-7, 2026-12-25). No
// source file is carried.

import type {
  Digest, EdgeError, EdgeInfo, FactsSheet, ReceiptView, ReplayVerdict, RunEvent, RunId, RunList,
  RunStatus, SeatAct, SeatReceipt, StartRun,
} from "./view.js";

/** Kept here and nowhere else: gone with the page. */
let token = "";

/** Uses `given` for every request from now on; the empty string for none. */
export function useToken(given: string): void {
  token = given;
}

/** The edge answered, and refused. */
export class Refused extends Error {
  constructor(readonly error: EdgeError) {
    super(error.detail);
  }
}

async function send(method: "GET" | "POST", path: string, more: RequestInit): Promise<Response> {
  const headers = new Headers(more.headers);
  headers.set("authorization", `Bearer ${token}`);
  const got = await fetch(path, {
    ...more, method, headers, cache: "no-store", credentials: "omit", redirect: "error",
    referrerPolicy: "no-referrer",
  });
  if (!got.ok) {
    throw new Refused(await refusal(got));
  }
  return got;
}

async function refusal(got: Response): Promise<EdgeError> {
  const text = await got.text();
  try {
    return JSON.parse(text) as EdgeError;
  } catch {
    return { status: got.status, code: "unreadable", hole: null, detail: text.slice(0, 400) };
  }
}

async function get<T>(path: string): Promise<T> {
  return JSON.parse(await (await send("GET", path, {})).text()) as T;
}

async function post<T>(path: string, body: StartRun | SeatAct | null): Promise<T> {
  const more: RequestInit = body === null ? {} : {
    body: JSON.stringify(body),
    headers: { "content-type": "application/json" },
  };
  return JSON.parse(await (await send("POST", path, more)).text()) as T;
}

export const edge = (): Promise<EdgeInfo> => get("/v1/edge");
export const runs = (after: RunId | null): Promise<RunList> =>
  get(after === null ? "/v1/runs" : `/v1/runs?after=${after}`);
export const run = (id: RunId): Promise<RunStatus> => get(`/v1/runs/${id}`);
export const receipt = (of: Digest): Promise<ReceiptView> => get(`/v1/receipts/${of}`);
export const facts = (): Promise<FactsSheet> => get("/v1/facts");
export const start = (what: StartRun): Promise<RunStatus> => post("/v1/runs", what);
export const act = (id: RunId, what: SeatAct): Promise<SeatReceipt> =>
  post(`/v1/runs/${id}/seat`, what);
export const replay = (id: RunId): Promise<ReplayVerdict> => post(`/v1/runs/${id}/replay`, null);

const pause = (ms: number, until: AbortSignal): Promise<void> =>
  new Promise((done) => {
    const wake = (): void => {
      clearTimeout(timer);
      until.removeEventListener("abort", wake);
      done();
    };
    const timer = setTimeout(wake, ms);
    until.addEventListener("abort", wake);
  });

/** The events in `text` that are whole, and what is left of it. */
export function frames(text: string): { events: RunEvent[]; rest: string } {
  const parts = text.split("\n\n");
  const rest = parts.pop() ?? "";
  const events = parts.map((part) => {
    // Not `.`: it stops at U+2028 and U+2029, which JSON may hold as they are.
    const line = /^id: (\d+)\ndata: ([^\n]+)$/.exec(part);
    const event = line?.[2] === undefined ? null : JSON.parse(line[2]) as RunEvent;
    if (event === null || event.seq !== line?.[1]) {
      throw new Error("The stream sent something that is no event of a run.");
    }
    return event;
  });
  return { events, rest };
}

/**
 * Gives every event of a run once and in order, from the first to its `end`,
 * and takes the stream up again after the last one when it breaks. `lost` is
 * told when it broke and, with null, when it goes on. Throws `Refused` when
 * the edge will not show the run's events, and returns at the end or once
 * `until` says so.
 */
export async function follow(
  id: RunId, until: AbortSignal, event: (e: RunEvent) => void, lost: (why: string | null) => void,
): Promise<void> {
  let next = 0n;
  let wait = 500;
  while (!until.aborted) {
    let why = "The edge ended the stream before the run closed.";
    const attempt = new AbortController();
    until.addEventListener("abort", () => attempt.abort(), { signal: attempt.signal });
    try {
      const headers: Record<string, string> = next === 0n ? {}
        : { "last-event-id": String(next - 1n) };
      const got = await send("GET", `/v1/runs/${id}/events`, { headers, signal: attempt.signal });
      const from = got.body?.pipeThrough(new TextDecoderStream("utf-8", { fatal: true })).getReader();
      let held = "";
      for (;;) {
        const chunk = await from?.read();
        if (chunk === undefined || chunk.done) {
          break;
        }
        const { events, rest } = frames(held + chunk.value);
        held = rest;
        for (const e of events) {
          if (e.seq !== String(next)) {
            throw new Error(`Event ${next} did not come; the stream went on with ${e.seq}.`);
          }
          next += 1n;
          wait = 500;
          lost(null);
          event(e);
          if (e.body.kind === "end") {
            return;
          }
        }
      }
    } catch (e) {
      if (until.aborted) {
        return;
      }
      // Too many streams, or an edge that is being started again: both pass.
      if (e instanceof Refused && e.error.status !== 429 && e.error.status !== 503) {
        throw e;
      }
      why = e instanceof Error ? e.message : String(e);
    } finally {
      // However it ended: a stream left open counts against this person's.
      attempt.abort();
    }
    lost(why);
    await pause(wait, until);
    wait = Math.min(wait * 2, 15_000);
  }
}
