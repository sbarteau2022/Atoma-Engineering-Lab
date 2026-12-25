// One run: its state, its agents, every event as it comes in the lane of
// the log it stands in, what its agents ask, and what a person can do.
//
// Provenance: written in this repository (packet EDGE-7, 2026-12-25). No
// source file is carried.

import { button, digest, el, field, keep, quote } from "./dom.js";
import { receiptLink } from "./receipt.js";
import type {
  AgentStatus, OpenProposal, RunEvent, RunId, RunStatus, SeatAct, SeatVerdict, SentNudge,
} from "./view.js";
import * as wire from "./wire.js";
import { act as actWords, event as eventWords, fault, lane, spaced, state } from "./words.js";

/** The most events on the screen; earlier ones are kept and shown on asking. */
const WINDOW = 500;

/** Shows the run until `until` says so. */
export function showRun(at: HTMLElement, id: RunId, until: AbortSignal): void {
  const title = el("h1", "", "Run ", digest(id));
  const facts = el("dl", "facts");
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
    facts.replaceChildren(
      el("dt", "", "State"), el("dd", `state ${kind}`, state(s.summary.state)),
      el("dt", "", "Started by"), el("dd", "", s.summary.started_by));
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
        await wire.follow(id, until, (e) => {
          timeline.add(e);
          soon();
        }, (why) => timeline.say(why === null ? "" : `${why} Trying again.`));
        break;
      } catch (e) {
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
    void read();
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
  el("li", "", el("strong", "", a.name), ` ${a.entries} entries, head `, digest(a.chain_head));

function replayPart(id: RunId): HTMLElement {
  const out = el("div", "legs");
  const press = button("", "Replay from the record", () => {
    press.disabled = true;
    out.replaceChildren(el("p", "note", "Replaying. No model is asked and no tool runs."));
    wire.replay(id).then((v) => {
      const rows = v.legs.map((l) => el("li", l.verdict,
        el("strong", "", spaced(l.name)), ` ${spaced(l.verdict)}`,
        l.first_fault === null ? "" : `: ${l.first_fault}`));
      out.replaceChildren(
        el("p", v.verdict, `Verdict: ${spaced(v.verdict)}`), el("ul", "", ...rows));
    }, (e: unknown) => out.replaceChildren(el("p", "fault", fault(e))))
      .finally(() => {
        press.disabled = false;
      });
  });
  return el("div", "", el("h2", "", "Replay"), press, out);
}

/** What a person can do in a run that has a seat. */
class Seat {
  private readonly asks = el("div", "asks");
  private readonly sent = el("div", "sent");
  private readonly done = el("ul", "done");
  private readonly write = el("div", "write");
  private agents = "";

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
    const names = s.agents.map((a) => a.name);
    if (names.join("\n") !== this.agents) {
      this.agents = names.join("\n");
      this.write.replaceChildren(...names.map((n) => this.agent(n)));
    }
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
      el("h3", "", `${p.agent} asks before it goes on `, receiptLink(p.entry)),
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
      el("h3", "", `Nudge to ${n.agent} `, receiptLink(n.entry)), quote("It was told", n.text),
      order);
  }
}

/** A lane's colour: people's is its own, the others take turns. */
const hue = (name: string, i: number): string => name === "people" ? "person" : `l${i % 6}`;

/** The events, one row each, with a rail for every log. */
class Timeline {
  readonly root = el("section", "timeline");
  private readonly head = el("div", "lanes");
  private readonly rows = el("ol", "events");
  private readonly note = el("p", "note");
  private readonly earlier = button("", "Show earlier events", () => {
    this.shown += WINDOW;
    this.draw();
  });
  private all: RunEvent[] = [];
  private lanes: string[] = [];
  private shown = WINDOW;

  constructor() {
    this.note.setAttribute("role", "status");
    this.root.append(this.note, this.head, this.earlier, this.rows);
    this.draw();
  }

  say(text: string): void {
    this.note.textContent = text;
  }

  clear(): void {
    this.all = [];
    this.lanes = [];
    this.say("");
    this.draw();
  }

  add(e: RunEvent): void {
    this.all.push(e);
    const name = lane(e.source);
    if (!this.lanes.includes(name)) {
      this.lanes.push(name);
      this.draw();
      return;
    }
    this.rows.append(this.row(e));
    if (this.rows.childElementCount > this.shown) {
      this.rows.firstElementChild?.remove();
      this.earlier.hidden = false;
    }
  }

  private draw(): void {
    this.head.replaceChildren(...this.lanes.map((name, i) =>
      el("span", `lane ${hue(name, i)}`, name)));
    this.earlier.hidden = this.all.length <= this.shown;
    this.rows.replaceChildren(...this.all.slice(-this.shown).map((e) => this.row(e)));
  }

  private row(e: RunEvent): HTMLElement {
    const name = lane(e.source);
    const rails = el("span", "rails", ...this.lanes.map((l, i) =>
      el("span", l === name ? `rail on ${hue(l, i)}` : "rail")));
    rails.setAttribute("aria-hidden", "true");
    const what = el("span", "what",
      el("strong", "", name), ` ${eventWords(e.body)}`);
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
