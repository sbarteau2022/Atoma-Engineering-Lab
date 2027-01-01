// One run: its state, its agents, every event as it comes in the lane of
// the log it stands in, what its agents ask, and what a person can do.
//
// Provenance: written in this repository (packet EDGE-7, 2026-12-25). No
// source file is carried.

import { badge, button, copyButton, digest, el, field, keep, plain, quote } from "./dom.js";
import { receiptLink } from "./receipt.js";
import type {
  AgentStatus, EventBody, OpenProposal, RunEvent, RunId, RunStatus, SeatAct, SeatVerdict,
  SentNudge,
} from "./view.js";
import * as wire from "./wire.js";
import {
  act as actWords, event as eventWords, eventKindLabel, fault, lane, spaced, state,
} from "./words.js";

/** The most events on the screen; earlier ones are kept and shown on asking. */
const WINDOW = 500;

type KindFilter = "all" | EventBody["kind"];

const KIND_FILTERS: ReadonlyArray<{ key: KindFilter; label: string }> = [
  { key: "all", label: "All" },
  { key: "loop_entry", label: "Loop" },
  { key: "coord_entry", label: "Coord" },
  { key: "seat_act", label: "Seat" },
  { key: "end", label: "End" },
];

/** Shows the run until `until` says so. */
export function showRun(at: HTMLElement, id: RunId, until: AbortSignal): void {
  const title = el("div", "run-header",
    el("h1", "", "Run ", digest(id)),
    copyButton(id, "Copy run id"));
  const facts = el("dl", "facts card");
  const said = el("p", "fault");
  said.setAttribute("role", "status");
  const people = el("section", "people");
  const agents = el("ul", "agents");
  const replays = el("section", "replays");
  const timeline = new Timeline();
  at.append(title, said, facts, el("h2", "", "Agents"), agents, people, replays,
    el("h2", "", "Events"), timeline.root);

  const seat = new Seat(id, people, () => void read());
  let reading = false;
  let again = false;
  let over = false;

  async function read(): Promise<void> {
    if (reading) {
      again = true;
      return;
    }
    reading = true;
    try {
      show(await wire.run(id));
      said.textContent = "";
    } catch (e) {
      said.textContent = fault(e);
    }
    reading = false;
    if (again && !until.aborted) {
      again = false;
      void read();
    }
  }

  function show(s: RunStatus): void {
    const { kind } = s.summary.state;
    over = kind !== "starting" && kind !== "running";
    timeline.setClosed(over);
    facts.replaceChildren(
      el("dt", "", "State"), el("dd", `state ${kind}`, state(s.summary.state)),
      el("dt", "", "Started by"), el("dd", "", plain(s.summary.started_by)));
    if (s.summary.plan !== null) {
      facts.append(el("dt", "", "Plan"), el("dd", "", digest(s.summary.plan)));
    }
    if (s.summary.state.kind === "closed") {
      facts.append(el("dt", "", "Head"), el("dd", "", el("code", "", s.summary.state.head)));
    }
    agents.replaceChildren(...s.agents.map(agentRow));
    if (s.agents.length === 0) {
      agents.append(el("li", "note", over ? "None is on record." : "None has started yet."));
    }
    seat.show(s, over);
    if (s.summary.state.kind === "closed" && replays.childElementCount === 0) {
      replays.append(replayPart(id));
    }
  }

  async function followAll(): Promise<void> {
    for (;;) {
      try {
        timeline.setStreamState("live");
        await wire.follow(id, until, (e) => {
          timeline.add(e);
          if (e.body.kind === "end") {
            timeline.setStreamState("closed");
          }
          soon();
        }, (why) => {
          timeline.setStreamState(why === null ? "live" : "reconnecting");
          timeline.say(why === null ? "" : `${why} Trying again.`);
        });
        break;
      } catch (e) {
        timeline.setStreamState("closed");
        timeline.say(fault(e));
        // Refused while it is under way: it is asked again once it is over.
        if (over || until.aborted) {
          break;
        }
        while (!over && !until.aborted) {
          await new Promise((done) => setTimeout(done, 1000));
        }
        timeline.clear();
      }
    }
    if (!until.aborted) {
      void read();
    }
  }

  // The status is read after the last of a burst of events, not for each.
  let timer = 0;
  function soon(): void {
    if (timer === 0) {
      timer = window.setTimeout(() => {
        timer = 0;
        void read();
      }, 300);
    }
  }

  const tick = window.setInterval(() => {
    if (!over) {
      void read();
    }
  }, 3000);
  until.addEventListener("abort", () => {
    clearInterval(tick);
    clearTimeout(timer);
  });
  void read().then(followAll);
}

const agentRow = (a: AgentStatus): HTMLElement =>
  el("li", "agent-card card",
    el("strong", "agent-name", plain(a.name)),
    badge("neutral", `${a.entries} entries`),
    el("span", "agent-head", "head ", digest(a.chain_head)));

function replayPart(id: RunId): HTMLElement {
  const out = el("div", "legs");
  const press = button("", "Replay from the record", () => {
    press.disabled = true;
    out.replaceChildren(el("p", "note", "Replaying. No model is asked and no tool runs."));
    wire.replay(id).then((v) => {
      const rows = v.legs.map((l) => el("li", `leg-row ${l.verdict}`,
        el("strong", "", spaced(l.name)),
        " ",
        badge(l.verdict === "pass" ? "ok" : l.verdict === "fail" ? "bad" : "neutral",
          spaced(l.verdict)),
        l.first_fault === null ? "" : el("span", "leg-fault", `: ${plain(l.first_fault)}`)));
      const head = el("div", "verdict-bar",
        el("p", `verdict ${v.verdict}`, `Verdict: ${spaced(v.verdict)}`),
        badge("neutral", `edge #${v.edge_seq}`));
      out.replaceChildren(head, el("ul", "", ...rows));
    }, (e: unknown) => out.replaceChildren(el("p", "fault", fault(e))))
      .finally(() => {
        press.disabled = false;
      });
  });
  return el("div", "card replay-card",
    el("div", "section-head", el("h2", "", "Replay"), press),
    out);
}

/** What a person can do in a run that has a seat. */
class Seat {
  private readonly asks = el("div", "asks");
  private readonly sent = el("div", "sent");
  private readonly done = el("ul", "done");
  private readonly write = el("div", "write");

  constructor(private readonly id: RunId, private readonly at: HTMLElement,
    private readonly changed: () => void) {
    this.done.setAttribute("role", "status");
  }

  show(s: RunStatus, over: boolean): void {
    const on = s.seat && !over && s.summary.state.kind === "running";
    if (!on) {
      // What was done stays readable; what can no longer be done goes.
      this.at.replaceChildren(...(this.done.childElementCount > 0
        ? [el("h2", "", "What you did"), this.done] : []));
      return;
    }
    if (!this.at.contains(this.asks)) {
      this.at.replaceChildren(el("h2", "", "Your part"), this.asks, this.write, this.sent,
        this.done);
    }
    keep(this.asks, s.proposals, (p) => p.entry, (p) => this.question(p));
    keep(this.sent, s.nudges, (n) => n.entry, (n) => this.nudge(n));
    keep(this.write, s.agents, (a) => a.name, (a) => this.agent(a.name));
  }

  /** Sends one act once and says what came of it. */
  private async send(what: SeatAct, by: HTMLButtonElement): Promise<boolean> {
    by.disabled = true;
    const line = el("li", "", `You ${actWords(what)}. `);
    this.done.prepend(line);
    try {
      const r = await wire.act(this.id, what);
      line.append("Taken in: ", receiptLink(r.coord_entry));
      return true;
    } catch (e) {
      line.append(el("span", "fault", fault(e)));
      return false;
    } finally {
      by.disabled = false;
      this.changed();
    }
  }

  private question(p: OpenProposal): HTMLElement {
    const text = el("textarea", "");
    text.rows = 3;
    const words = field("Your words", text);
    words.hidden = true;
    const send = button("act", "Send the answer", () => {
      const verdict = picked();
      if (verdict !== null) {
        void this.send({ kind: "answer", agent: p.agent, proposal: p.proposal, verdict }, send);
      }
    });
    let pick = "";
    const picked = (): SeatVerdict | null => {
      const t = text.value.trim();
      switch (pick) {
        case "approve": return { kind: "approve" };
        case "amend": return t === "" ? null : { kind: "amend", text: t };
        case "stop": return t === "" ? null : { kind: "stop", text: t };
        default: return null;
      }
    };
    const ready = (): void => {
      words.hidden = pick === "" || pick === "approve";
      send.disabled = picked() === null;
    };
    const choice = (value: string, label: string): HTMLElement => {
      const r = el("input", "");
      r.type = "radio";
      r.name = `answer-${p.entry}`;
      r.value = value;
      r.addEventListener("change", () => {
        pick = value;
        ready();
      });
      return el("label", "choice", r, label);
    };
    text.addEventListener("input", ready);
    ready();
    return el("article", "ask",
      el("h3", "", `${plain(p.agent)} asks before it goes on `, receiptLink(p.entry)),
      quote("What it wants to do", p.approach), quote("Why", p.why),
      ...(p.ask === null ? [] : [quote("What it asks", p.ask)]),
      el("fieldset", "", el("legend", "", "Your answer"),
        choice("approve", "Go ahead"), choice("amend", "Go ahead, but change this"),
        choice("stop", "Stop")),
      words, send);
  }

  private agent(name: string): HTMLElement {
    const text = el("textarea", "");
    text.rows = 2;
    const send = button("act", "Send the nudge", () => {
      void this.send({ kind: "nudge", agent: name, text: text.value.trim() }, send)
        .then((taken) => {
          if (taken) {
            text.value = "";
          }
          send.disabled = text.value.trim() === "";
        });
    });
    send.disabled = true;
    text.addEventListener("input", () => {
      send.disabled = text.value.trim() === "";
    });
    // Two presses: the second button stands in another place than the first.
    const sure = button("danger", `Yes, cancel ${name}`, () => {
      void this.send({ kind: "cancel", agent: name }, sure).then(() => {
        sure.hidden = true;
      });
    });
    sure.hidden = true;
    const first = button("", `Cancel ${name}`, () => {
      sure.hidden = !sure.hidden;
    });
    return el("div", "to", field(`Nudge ${name}`, text), el("div", "row", send, first, sure));
  }

  private nudge(n: SentNudge): HTMLElement {
    const order = button("act", "Order it to think again on this", () => {
      void this.send({ kind: "order", agent: n.agent, nudge: n.nudge }, order);
    });
    return el("article", "nudge",
      el("h3", "", `Nudge to ${plain(n.agent)} `, receiptLink(n.entry)),
      quote("It was told", n.text), order);
  }
}

/** A lane's colour: people's is its own, the others take turns. */
const hue = (name: string, i: number): string => name === "people" ? "person" : `l${i % 6}`;

type StreamState = "live" | "reconnecting" | "closed";

/** The events, one row each, with a rail for every log, live controls, and kind filter. */
class Timeline {
  readonly root = el("section", "timeline card");
  private readonly toolbar = el("div", "timeline-bar");
  private readonly statusChip = badge("live-badge", "Live");
  private readonly countEl = el("span", "timeline-count", "0 events");
  private readonly pauseBtn: HTMLButtonElement;
  private readonly followBtn: HTMLButtonElement;
  private readonly filterBar = el("div", "filter-bar timeline-filters");
  private readonly head = el("div", "lanes");
  private readonly rows = el("ol", "events");
  private readonly note = el("p", "note");
  private readonly earlier = button("", "Show earlier events", () => {
    this.shown += WINDOW;
    this.draw();
  });
  private all: RunEvent[] = [];
  private pending: RunEvent[] = [];
  private lanes: string[] = [];
  private shown = WINDOW;
  private paused = false;
  private autoFollow = true;
  private filter: KindFilter = "all";
  private streamState: StreamState = "live";
  private runClosed = false;

  constructor() {
    this.note.setAttribute("role", "status");
    this.pauseBtn = button("pill", "Pause stream", () => this.togglePause());
    this.followBtn = button("pill active", "Auto-follow: On", () => this.toggleFollow());
    this.followBtn.setAttribute("aria-pressed", "true");
    this.pauseBtn.setAttribute("aria-pressed", "false");
    this.toolbar.append(
      el("div", "timeline-meta", this.statusChip, this.countEl),
      el("div", "timeline-actions", this.followBtn, this.pauseBtn));
    this.root.append(this.toolbar, this.filterBar, this.note, this.head, this.earlier, this.rows);
    this.renderControls();
    this.draw();
  }

  setStreamState(s: StreamState): void {
    this.streamState = s;
    this.renderControls();
  }

  setClosed(closed: boolean): void {
    this.runClosed = closed;
    if (closed) {
      this.streamState = "closed";
    }
    this.renderControls();
  }

  say(text: string): void {
    this.note.textContent = text;
  }

  clear(): void {
    this.all = [];
    this.pending = [];
    this.lanes = [];
    this.say("");
    this.renderControls();
    this.draw();
  }

  private togglePause(): void {
    this.paused = !this.paused;
    if (!this.paused && this.pending.length > 0) {
      const queued = this.pending;
      this.pending = [];
      for (const e of queued) {
        this.pushVisible(e);
      }
    }
    this.renderControls();
  }

  private toggleFollow(): void {
    this.autoFollow = !this.autoFollow;
    this.renderControls();
  }

  add(e: RunEvent): void {
    if (this.paused) {
      this.pending.push(e);
      this.renderControls();
      return;
    }
    this.pushVisible(e);
  }

  private pushVisible(e: RunEvent): void {
    this.all.push(e);
    const name = lane(e.source);
    if (!this.lanes.includes(name)) {
      this.lanes.push(name);
      this.renderControls();
      this.draw();
      return;
    }
    if (this.matchesFilter(e)) {
      const row = this.row(e);
      this.rows.append(row);
      if (this.rows.childElementCount > this.shown) {
        this.rows.firstElementChild?.remove();
        this.earlier.hidden = false;
      }
      if (this.autoFollow && !this.runClosed) {
        this.rows.scrollTop = this.rows.scrollHeight;
      }
    }
    this.renderControls();
  }

  private matchesFilter(e: RunEvent): boolean {
    return this.filter === "all" || e.body.kind === this.filter;
  }

  private renderControls(): void {
    if (this.paused) {
      this.statusChip.className = "badge warn-badge";
      this.statusChip.textContent = "Paused";
    } else if (this.streamState === "reconnecting") {
      this.statusChip.className = "badge warn-badge";
      this.statusChip.textContent = "Reconnecting";
    } else if (this.streamState === "closed" || this.runClosed) {
      this.statusChip.className = "badge neutral";
      this.statusChip.textContent = "Closed";
    } else {
      this.statusChip.className = "badge live-badge";
      this.statusChip.textContent = "Live";
    }

    const filtered = this.filter === "all"
      ? this.all.length
      : this.all.filter((e) => this.matchesFilter(e)).length;
    this.countEl.textContent = this.filter === "all"
      ? `${this.all.length} events`
      : `${filtered} of ${this.all.length} events`;

    this.pauseBtn.textContent = this.paused
      ? (this.pending.length > 0 ? `Resume (${this.pending.length} queued)` : "Resume stream")
      : "Pause stream";
    this.pauseBtn.className = this.paused ? "pill active" : "pill";
    this.pauseBtn.setAttribute("aria-pressed", String(this.paused));

    this.followBtn.textContent = this.autoFollow ? "Auto-follow: On" : "Auto-follow: Off";
    this.followBtn.className = this.autoFollow ? "pill active" : "pill";
    this.followBtn.setAttribute("aria-pressed", String(this.autoFollow));

    this.filterBar.replaceChildren(...KIND_FILTERS.map((f) => {
      const b = button(this.filter === f.key ? "pill active" : "pill", f.label, () => {
        this.filter = f.key;
        this.renderControls();
        this.draw();
      });
      b.setAttribute("aria-pressed", String(this.filter === f.key));
      return b;
    }));
  }

  private draw(): void {
    this.head.replaceChildren(...this.lanes.map((name, i) =>
      el("span", `lane ${hue(name, i)}`, name)));
    const visible = this.filter === "all"
      ? this.all
      : this.all.filter((e) => this.matchesFilter(e));
    this.earlier.hidden = visible.length <= this.shown;
    this.rows.replaceChildren(...visible.slice(-this.shown).map((e) => this.row(e)));
  }

  private row(e: RunEvent): HTMLElement {
    const name = lane(e.source);
    const rails = el("span", "rails", ...this.lanes.map((l, i) =>
      el("span", l === name ? `rail on ${hue(l, i)}` : "rail")));
    rails.setAttribute("aria-hidden", "true");
    const kindChip = el("span", `kind-chip kind-${e.body.kind}`, eventKindLabel(e.body.kind));
    const what = el("span", "what",
      kindChip, " ", el("strong", "", name), ` ${eventWords(e.body)}`);
    const row = el("li", `event ${e.body.kind}`, el("span", "seq", e.seq), rails, what,
      receiptLink(e.receipt));
    if (e.body.kind === "seat_act") {
      const a = e.body.act;
      const words = a.kind === "nudge" ? a.text
        : a.kind === "answer" && a.verdict.kind !== "approve" ? a.verdict.text : null;
      if (words !== null) {
        what.append(quote("In their words", words));
      }
    }
    return row;
  }
}
