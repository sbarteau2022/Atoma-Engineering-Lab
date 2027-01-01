// The page: signing in, the list of runs, starting one, and the way to the
// rest. The address after `#` says what is shown.
//
// Provenance: written in this repository (packet EDGE-7, 2026-12-25). No
// source file is carried.

import { badge, button, digest, el, field, link, plain } from "./dom.js";
import { showReceipt } from "./receipt.js";
import { showRun } from "./run.js";
import type { EdgeInfo, RunId, RunState, RunSummary } from "./view.js";
import * as wire from "./wire.js";
import { fault, state } from "./words.js";

const nav = el("header", "");
const main = el("main", "");
document.body.replaceChildren(nav, main);

let about: EdgeInfo | null = null;
let showing = new AbortController();

/** Empties the page and ends what fed it. */
function fresh(): AbortSignal {
  showing.abort();
  showing = new AbortController();
  main.replaceChildren();
  return showing.signal;
}

function signIn(why: string): void {
  about = null;
  wire.useToken("");
  fresh();
  nav.replaceChildren(el("span", "brand", "Ares"));
  const token = el("input", "");
  token.type = "password";
  token.autocomplete = "off";
  token.spellcheck = false;
  const said = el("p", "fault", why);
  said.setAttribute("role", "alert");
  const enter = async (): Promise<void> => {
    const given = token.value.trim();
    if (!/^[!-~]+$/.test(given)) {
      said.textContent = "This is no token: a token is letters, digits and plain signs, with no "
        + "space and no curly quote in it.";
      return;
    }
    go.disabled = true;
    wire.useToken(given);
    try {
      await wire.runs(null);
      about = await wire.edge();
      token.value = "";
      show();
    } catch (e) {
      wire.useToken("");
      said.textContent = fault(e);
      go.disabled = false;
    }
  };
  const go = button("act", "Sign in", () => void enter());
  token.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !go.disabled) {
      void enter();
    }
  });
  main.append(el("section", "signin card",
    el("h1", "", "Sign in to this machine's runs"),
    field("Your token", token), go, said,
    el("p", "note", "This page keeps the token in this tab alone, and closing or reloading "
      + "the tab forgets it. If your browser offers to save it, say no.")));
  token.focus();
}

function show(): void {
  if (about === null) {
    signIn("");
    return;
  }
  const until = fresh();
  const [, kind, of = ""] = location.hash.split("/");
  const runsLink = link(kind === undefined || kind === "" ? "active" : "", "Runs", "#/");
  const factsLink = link(kind === "facts" ? "active" : "", "Measured facts", "#/facts");
  nav.replaceChildren(
    el("span", "brand", "Ares", el("span", "brand-ver", `v${about.version}`)),
    el("nav", "", runsLink, factsLink),
    finder(),
    button("quiet", "Sign out", () => signIn("")));
  if ((kind === "run" || kind === "receipt") && !/^[0-9a-f]{64}$/.test(of)) {
    main.append(el("p", "fault", "This address names nothing: a run or a receipt has 64 digits, "
      + "0 to 9 and a to f."));
  } else if (kind === "run") {
    showRun(main, of, until);
  } else if (kind === "receipt") {
    void showReceipt(main, of, until);
  } else if (kind === "facts") {
    void showFacts(until);
  } else {
    showList(about, until);
  }
  window.scrollTo(0, 0);
}

function finder(): HTMLElement {
  const of = el("input", "find");
  of.placeholder = "Find a receipt by its digest";
  of.setAttribute("aria-label", "Find a receipt by its digest");
  of.spellcheck = false;
  of.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      location.hash = `#/receipt/${encodeURIComponent(of.value.trim())}`;
    }
  });
  return of;
}

type RunFilter = "all" | "active" | "closed" | "stopped" | "failed";

function matchesRunFilter(s: RunState, f: RunFilter): boolean {
  switch (f) {
    case "all": return true;
    case "active": return s.kind === "starting" || s.kind === "running";
    case "closed": return s.kind === "closed";
    case "stopped": return s.kind === "stopped";
    case "failed": return s.kind === "failed";
  }
}

function showList(edge: EdgeInfo, until: AbortSignal): void {
  const kpis = el("div", "kpi-strip");
  const filterBar = el("div", "filter-bar");
  const rows = el("ul", "runs");
  const said = el("p", "fault");
  said.setAttribute("role", "status");
  let pages = 1;
  let allRuns: RunSummary[] = [];
  let activeFilter: RunFilter = "all";

  const filterDefs: ReadonlyArray<{ key: RunFilter; label: string }> = [
    { key: "all", label: "All" },
    { key: "active", label: "Live" },
    { key: "closed", label: "Closed" },
    { key: "stopped", label: "Stopped" },
    { key: "failed", label: "Failed" },
  ];

  function renderFilterBar(): void {
    filterBar.replaceChildren(...filterDefs.map((f) => {
      const count = allRuns.filter((r) => matchesRunFilter(r.state, f.key)).length;
      const b = button(activeFilter === f.key ? "pill active" : "pill",
        `${f.label} (${count})`, () => {
          activeFilter = f.key;
          renderList();
        });
      b.setAttribute("aria-pressed", String(activeFilter === f.key));
      return b;
    }));
  }

  function renderKpis(): void {
    const live = allRuns.filter((r) => r.state.kind === "running" || r.state.kind === "starting").length;
    const closed = allRuns.filter((r) => r.state.kind === "closed").length;
    const issues = allRuns.filter((r) => r.state.kind === "failed" || r.state.kind === "stopped").length;
    const metric = (label: string, val: number, cls: string): HTMLElement =>
      el("div", `kpi ${cls}`, el("span", "kpi-val", String(val)), el("span", "kpi-lbl", label));
    kpis.replaceChildren(
      metric("Total runs", allRuns.length, ""),
      metric("Live", live, live > 0 ? "kpi-live" : ""),
      metric("Closed", closed, closed > 0 ? "kpi-ok" : ""),
      metric("Stopped / Failed", issues, issues > 0 ? "kpi-bad" : ""),
    );
  }

  function renderList(): void {
    renderKpis();
    renderFilterBar();
    const visible = allRuns.filter((r) => matchesRunFilter(r.state, activeFilter));
    rows.replaceChildren(...visible.map(runRow));
    if (allRuns.length === 0) {
      rows.append(el("li", "note empty-row", edge.plans.length > 0
        ? "No run yet. Start one above."
        : "No run yet. This edge starts none; add a finished one with om-ares runs add."));
    } else if (visible.length === 0) {
      rows.append(el("li", "note empty-row", "No runs match this filter."));
    }
  }

  const more = button("", "Show older runs", () => {
    pages += 1;
    void read();
  });
  more.hidden = true;

  async function read(): Promise<void> {
    const all: RunSummary[] = [];
    let after: RunId | null = null;
    try {
      for (let n = 0; n < pages && (n === 0 || after !== null); n += 1) {
        const page = await wire.runs(after);
        all.push(...page.runs);
        after = page.next;
      }
    } catch (e) {
      said.textContent = fault(e);
      return;
    }
    if (until.aborted) {
      return;
    }
    said.textContent = "";
    more.hidden = after === null;
    allRuns = all;
    renderList();
  }

  if (edge.plans.length > 0) {
    main.append(starter(edge));
  }
  const heading = el("div", "section-head",
    el("h1", "", "Runs"),
    button("quiet", "Refresh", () => void read()));
  main.append(heading, kpis, filterBar, said, rows, more);
  void read();
  const tick = window.setInterval(() => void read(), 10_000);
  until.addEventListener("abort", () => clearInterval(tick));
}

function runRow(r: RunSummary): HTMLElement {
  const a = link("run", "", `#/run/${r.id}`);
  const meta = el("span", "by", `started by ${plain(r.started_by)}`,
    el("span", "seq-tag", `#${r.started_seq}`));
  a.append(
    el("span", "run-id", digest(r.id)),
    el("span", `state ${r.state.kind}`, state(r.state)),
    meta);
  return el("li", "", a);
}

function starter(edge: EdgeInfo): HTMLElement {
  const plans = el("fieldset", "plan-grid", el("legend", "", "Plan"));
  let plan: EdgeInfo["plans"][number] | null = null;
  const task = el("textarea", "");
  task.rows = 4;
  task.placeholder = "Describe the task for this run...";
  const size = el("p", "note");
  const said = el("p", "fault");
  said.setAttribute("role", "alert");
  const bytes = (): number => new TextEncoder().encode(task.value).length;
  const ready = (): void => {
    const n = bytes();
    size.textContent = n > edge.limits.task_bytes
      ? `The task is ${n} bytes long; ${edge.limits.task_bytes} is the most.`
      : n > 0 ? `${n} / ${edge.limits.task_bytes} bytes` : "";
    go.disabled = plan === null || task.value.trim() === "" || n > edge.limits.task_bytes;
  };
  for (const p of edge.plans) {
    const r = el("input", "");
    r.type = "radio";
    r.name = "plan";
    r.addEventListener("change", () => {
      plan = p;
      ready();
    });
    plans.append(el("label", "choice plan-choice", r,
      el("span", "plan-name", plain(p.name)),
      badge(p.seat ? "person-badge" : "neutral",
        p.seat ? "you can steer it while it runs" : "runs on its own")));
  }
  const go = button("act", "Start the run", () => {
    if (plan === null) {
      return;
    }
    go.disabled = true;
    said.textContent = "";
    wire.start({ plan: plan.digest, task: task.value, seat: plan.seat }).then((s) => {
      location.hash = `#/run/${s.summary.id}`;
    }, (e: unknown) => {
      said.textContent = fault(e);
      ready();
    });
  });
  task.addEventListener("input", ready);
  ready();
  return el("details", "start card", el("summary", "", "Start a run"), plans,
    field("Task", task), el("div", "row action-row", go, size), said);
}

async function showFacts(until: AbortSignal): Promise<void> {
  main.append(el("h1", "", "Measured facts"));
  try {
    const f = await wire.facts();
    if (until.aborted) {
      return;
    }
    main.append(el("p", "note", `Generated from ${plain(f.generated_from)}, digest `,
      digest(f.digest)), el("pre", "sheet card", plain(f.body)));
  } catch (e) {
    if (!until.aborted) {
      main.append(el("p", "fault", fault(e)));
    }
  }
}

window.addEventListener("hashchange", show);
signIn("");
