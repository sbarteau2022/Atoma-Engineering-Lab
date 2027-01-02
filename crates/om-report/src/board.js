// Provenance: written in this repository (packet BOARD-1, 2027-01-02), for the board of a report (board.rs).
// What is shown at a moment is what the record held by then. Text goes in as text, never as markup.
"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const el = (tag, cls, ...kids) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  e.append(...kids);
  return e;
};
const svg = (tag, set, ...kids) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(set)) e.setAttribute(k, v);
  e.append(...kids);
  return e;
};
const put = (e, text) => { if (e.textContent !== text) e.textContent = text; };
const num = (n) => Math.round(n).toLocaleString("en-US");
const time = (ns) => ns >= 1e9 ? (ns / 1e9).toFixed(2) + " s" : ns >= 1e8 ? (ns / 1e6).toFixed(0) + " ms" : ns >= 1e6 ? (ns / 1e6).toFixed(1) + " ms" : (ns / 1e3).toFixed(0) + " µs";
const mib = (b) => b < 0 ? "not said" : num(b / 1048576) + " MiB";
// How many of a rising list are no later than t.
const upto = (list, t) => {
  let lo = 0, hi = list.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (list[m] <= t) lo = m + 1; else hi = m; }
  return lo;
};
// Nearest rank, as the report's own logs: a value that was measured.
const rank = (sorted, p) => sorted[Math.max(1, Math.ceil(sorted.length * p / 100)) - 1];
const spread = (all) => {
  if (!all.length) return null;
  const s = Float64Array.from(all).sort();
  return { n: s.length, mid: rank(s, 50), high: rank(s, 95), last: s[s.length - 1] };
};
const why = (v) => v && typeof v === "object" && !Array.isArray(v) ? v.absent ?? v.no_access ?? v.not_recorded : undefined;
const words = (w) => w.replaceAll("_", " ");

const main = el("main");
let side = null, t = 0, playing = false, speed = 1, moved = 0, updates = [];
const on = (f) => updates.push(f);

const panel = (title, tag, cls = "") => {
  const inside = el("div", "inside");
  const head = el("h2", "", title);
  if (tag) head.append(el("i", "", tag));
  main.append(el("section", "panel " + cls, head, inside));
  return inside;
};
const lacks = (title, kind, text, cls = "") => {
  const at = panel(title, kind === "no_access" ? "no access" : "not recorded", `none ${kind} ${cls}`);
  at.append(el("div", "big", kind === "no_access" ? "No access" : "Not recorded"), el("p", "", text.charAt(0).toUpperCase() + text.slice(1)));
};
const figure = (at, unit) => {
  const n = document.createTextNode("–"), u = el("small", "", unit);
  at.append(el("div", "big", n, u));
  return (v, said) => { put(n, v); if (said !== undefined) put(u, said); };
};
const facts = (at, names) => {
  const cells = names.map((n) => { const d = el("dd", "", "–"); return [el("dt", "", n), d]; });
  at.append(el("dl", "", ...cells.flat()));
  return (...vs) => vs.forEach((v, i) => put(cells[i][1], v));
};
// Points [[t, v], ...] in time order, drawn up to the moment shown.
const plot = (at, label, points, from, to) => {
  const top = points.reduce((m, p) => Math.max(m, p[1]), 0) || 1, span = to - from || 1;
  const cells = new Map();
  for (const [x, v] of points) {
    const c = Math.floor((x - from) / span * 300);
    if (!cells.has(c) || cells.get(c)[1] < v) cells.set(c, [x, v]);
  }
  const few = [...cells.values()];
  const line = svg("path", { class: "line" }), area = svg("path", { class: "area" });
  at.append(svg("svg", { class: "plot", viewBox: "0 0 300 84", preserveAspectRatio: "none", role: "img", "aria-label": label },
    svg("line", { class: "axis", x1: 0, x2: 300, y1: 83, y2: 83 }), area, line));
  on(() => {
    const all = few.filter((p) => p[0] <= t).map(([x, v]) => `${((x - from) / span * 300).toFixed(1)} ${(82 - v / top * 76).toFixed(1)}`);
    line.setAttribute("d", all.length ? "M" + all.join("L") : "M0 0");
    const x = (s) => s.split(" ")[0];
    area.setAttribute("d", all.length ? `M${x(all[0])} 83L${all.join("L")}L${x(all[all.length - 1])} 83Z` : "M0 0");
  });
};
const lane = (at, name) => {
  const track = el("div", "track"), count = el("span", "", "");
  at.append(el("div", "lane", el("span", "", name), track, count));
  return [track, count];
};
const block = (track, cls, from, to, span0, span) => {
  const i = el("i", cls);
  i.style.left = (from - span0) / span * 100 + "%";
  track.append(i);
  return (now) => {
    i.hidden = now < from;
    i.style.width = Math.max(0, Math.min(now, to) - from) / span * 100 + "%";
  };
};
const key = (at, ...items) => at.append(el("ul", "key", ...items.map(([c, n]) => el("li", "", el("i", c), n))));
const bars = (at, names) => {
  const rows = names.map((n) => {
    const [track, said] = lane(at, n), i = el("i", "hard");
    track.append(i);
    return [i, said];
  });
  return (vs) => {
    const top = Math.max(1, ...vs);
    vs.forEach((v, k) => { rows[k][0].style.width = v / top * 100 + "%"; put(rows[k][1], time(v)); });
  };
};
const say = (...kids) => { const p = el("p", "say", ...kids); main.append(p); return p; };

// ---- what our own server recorded, on its clock (ns)
const NEVER = [
  ["CPU and GPU use", "No run reads the GPU's own time or the cores in use. The engine's times are wall time, and the server works beside it, so they are not a split between the two."],
  ["Memory bus", "No run reads the bus counters. The bus-share benchmark does, on its own."],
  ["Kernel throughput", "The engine keeps no counter for each kernel. The share benchmark works it out on its own."],
  ["Pages on the SSD", "The server counts what it writes to and reads from the SSD in memory only, and no file of the run keeps it."],
  ["TLS and HTTP/2", "The server's log begins once a request is admitted. The handshake and the delay to the client are not in it."],
];
const ours = (s, calls) => {
  const reqs = s.requests, n = s.steps.length, own = new Map(calls);
  const at = [], sum = [], more = [], gapAt = [], gaps = [], eng = [], engAt = [];
  const each = reqs.map(() => ({ at: [], sum: [] }));
  let all = 0, extra = 0, drafted = 0;
  for (const [when, given, engine] of s.steps) {
    for (let i = 0; i < given.length; i += 2) {
      const r = each[given[i]], k = given[i + 1];
      if (r.at.length) { gapAt.push(when); gaps.push(when - r.at[r.at.length - 1]); }
      r.at.push(when);
      r.sum.push((r.sum[r.sum.length - 1] || 0) + k);
      all += k;
      if (k > 1) { extra += k - 1; drafted += 1; }
    }
    at.push(when); sum.push(all); more.push([extra, drafted]);
    if (engine.length) { engAt.push(when); eng.push(engine); }
  }
  const got = (x) => { const i = upto(at, x); return i ? sum[i - 1] : 0; };
  const rate = (x) => got(x) - got(x - 1e9);
  const done = s.held.map((h) => h[0]);
  const name = (i) => own.get(reqs[i][0]) ?? `Request ${i + 1}`;
  const top = say("");
  on(() => {
    const live = reqs.filter((r) => r[1] <= t && !(r[3] >= 0 && r[3] <= t)).length;
    top.replaceChildren(el("b", "", `${live} in flight, ${num(got(t))} tokens written. `),
      `${reqs.length} requests and ${num(n)} steps in the log${s.closed ? "" : ", which was not closed"}. Every time is the server's own clock.`);
  });

  const flight = panel("Requests in flight", "", "w8");
  const list = el("div", reqs.length > 10 ? "scroll" : "");
  flight.append(list);
  reqs.forEach((r, i) => {
    const [track, said] = lane(list, name(i)), end = r[3] < 0 ? s.span : r[3], first = r[2] < 0 ? end : r[2];
    const a = block(track, "wait", r[1], first, 0, s.span || 1), b = block(track, "", first, end, 0, s.span || 1);
    on(() => {
      a(t); b(r[2] < 0 ? -1 : t);
      const k = upto(each[i].at, t);
      put(said, `${num(k ? each[i].sum[k - 1] : 0)} tok`);
    });
  });
  key(flight, ["wait", "Waiting for its first token"], ["", "Writing"]);

  const fast = panel("Tokens a second", "", "w4"), fastest = figure(fast, "");
  const marks = [];
  for (let i = 1; i <= 300; i += 1) marks.push([s.span * i / 300, rate(s.span * i / 300)]);
  plot(fast, "Tokens written in the second before each moment", marks, 0, s.span);
  const best = at.map(rate), bestSo = [];
  best.forEach((v, i) => bestSo.push(Math.max(v, bestSo[i - 1] || 0)));
  const rest = facts(fast, ["In the last second"]);
  on(() => { const i = upto(at, t); fastest(i ? num(bestSo[i - 1]) : "–", i ? "in the best second so far" : "none yet"); rest(num(rate(t)) + " tokens"); });

  const ttft = panel("Time to first token", "on the server"), first = figure(ttft, "");
  const firstFacts = facts(ttft, ["Longest", "Requests"]);
  on(() => {
    const m = spread(reqs.filter((r) => r[2] >= 0 && r[2] <= t).map((r) => r[2] - r[1]));
    first(m ? time(m.mid) : "–", m ? "median, from admitted" : "none yet");
    firstFacts(m ? time(m.last) : "–", `${m ? m.n : 0} of ${reqs.length}`);
  });
  const itl = panel("Time between tokens", "on the server"), between = figure(itl, "");
  plot(itl, "Longest wait between a request's steps over time", gaps.map((g, i) => [gapAt[i], g]), 0, s.span);
  const itlFacts = facts(itl, ["95 of 100 within", "Longest"]);
  on(() => {
    const m = spread(gaps.slice(0, upto(gapAt, t)));
    between(m ? time(m.mid) : "–", m ? "median, step to step" : "none yet");
    itlFacts(m ? time(m.high) : "–", m ? time(m.last) : "–");
  });

  if (s.stages.length) {
    const st = panel("Where a step's time goes", "", "hard"), big = figure(st, "");
    const show = bars(st, ["Plan", "Hand over", "Wait", "Record", "Take result", "Journal"]), stAt = s.stages.map((r) => r[0]);
    st.append(el("p", "", "The server's own stages, medians. They can overlap the engine's work on the next step."));
    on(() => {
      const some = s.stages.slice(0, upto(stAt, t)), mids = [1, 2, 3, 4, 5, 6].map((k) => some.length ? spread(some.map((r) => r[k])).mid : 0);
      big(some.length ? time(mids[2]) : "–", some.length ? "waiting for the engine" : "none yet");
      show(mids);
    });
  } else lacks("Where a step's time goes", "not_recorded", "No step of this log has its stages: it is of the first version, or no step ran.");
  if (eng.length) {
    const en = panel("The engine's own time", "", "hard"), big = figure(en, "");
    const show = bars(en, ["Queue", "Running", "Collect"]);
    en.append(el("p", "", "Wall time on the engine's thread, medians. Not the time the GPU was busy."));
    on(() => {
      const some = eng.slice(0, upto(engAt, t)), mids = [0, 1, 2].map((k) => some.length ? spread(some.map((r) => r[k])).mid : 0);
      big(some.length ? time(mids[1]) : "–", some.length ? "running a step" : "none yet");
      show(mids);
    });
  } else lacks("The engine's own time", "not_recorded", "No step of the log carries the engine's stamps.");

  if (s.held.length) {
    const pg = panel("Cache pages in use", "", "hard"), big = figure(pg, "");
    plot(pg, "Pages in use over time", s.held.map((h) => [h[0], h[1]]), 0, s.span);
    const pf = facts(pg, ["In use now", "Saved states in use now"]);
    let most = 0; const mostSo = s.held.map((h) => (most = Math.max(most, h[1])));
    on(() => {
      const i = upto(done, t), h = s.held[i - 1];
      big(h ? num(mostSo[i - 1]) : "–", h ? `of ${num(h[2])}, the most so far` : "no step yet");
      pf(h ? num(h[1]) : "–", h ? `${h[3]} of ${h[4]}` : "–");
    });
    const mem = panel("Engine memory", "", "hard"), use = figure(mem, "");
    plot(mem, "Bytes in use over time", s.held.filter((h) => h[5] >= 0).map((h) => [h[0], h[5]]), 0, s.span);
    const mf = facts(mem, ["Kept by the allocator", "Peak so far"]);
    on(() => {
      const h = s.held[upto(done, t) - 1];
      use(h ? mib(h[5]) : "–", h ? "in use" : "no step yet");
      mf(h ? mib(h[6]) : "–", h ? mib(h[7]) : "–");
    });
  } else {
    lacks("Cache pages in use", "not_recorded", "This log says nothing of the pages: it is of the first version, or no step ran.");
    lacks("Engine memory", "not_recorded", "This log says nothing of the memory: it is of the first version, or no step ran.");
  }

  const dr = panel("Drafted tokens kept", ""), kept = figure(dr, "");
  const df = facts(dr, ["Steps that kept any", "Share of all tokens"]);
  dr.append(el("p", "", "Tokens a request got beyond one a step. How many drafts were offered is not in this log, so the share accepted is not known."));
  on(() => {
    const i = upto(at, t), [e, k] = i ? more[i - 1] : [0, 0], g = got(t);
    kept(num(e), "tokens"); df(num(k), g ? (100 * e / g).toFixed(1) + "%" : "–");
  });
  for (const [title, text] of NEVER) lacks(title, "not_recorded", text);

  const log = panel("Event log", "", "w12"), events = [];
  reqs.forEach((r, i) => {
    events.push([r[1], name(i), "admitted", ""]);
    if (r[2] >= 0) events.push([r[2], name(i), "first token", `${time(r[2] - r[1])} after it was admitted`]);
    if (r[3] >= 0) events.push([r[3], name(i), "ended", `${num(r[4])} tokens in ${time(r[3] - r[1])}`]);
  });
  events.sort((a, b) => a[0] - b[0]);
  rowsOf(log, ["At", "Request", "What", ""], () => events.slice(0, upto(events.map((e) => e[0]), t)).map((e) => [[time(e[0]), "m"], [e[1]], [e[2], "live"], [e[3]]]));
  log.append(el("p", "", "What the scheduler decided, step by step, is in the server record's decisions.log. This board does not read it."));
};

// A table, newest first, built again only when its rows change.
const MOST = 400;
function rowsOf(at, heads, rows) {
  const body = el("tbody"), left = el("p", ""), box = el("div", "scroll tall", el("table", "", el("thead", "", el("tr", "", ...heads.map((h) => el("th", "", h)))), body));
  box.tabIndex = 0;
  at.append(box, left);
  let had = "";
  on(() => {
    const all = rows(), now = JSON.stringify([all.length, all[0], all[all.length - 1], rows.version]);
    if (now === had) return;
    had = now;
    body.replaceChildren(...all.slice(-MOST).reverse().map((cells) => el("tr", "", ...cells.map(([text, cls, more, full]) => {
      const c = el("td", cls || "", text);
      if (full) c.title = full;
      for (const m of more || []) c.append(el("pre", "", m));
      return c;
    }))));
    left.hidden = all.length <= MOST && all.length > 0;
    put(left, all.length ? `The latest ${MOST} of ${num(all.length)}.${rows.version === undefined ? " An earlier moment shows the ones before." : " Search to see the others."}` : rows.version === undefined ? "Nothing yet." : "Nothing so far fits.");
  });
}

// ---- what the harness recorded of one agent, on the loop's clock (ms)
const HAPPENED = {
  passed: ["ran and passed", "good", "✓"], refused_for_form: ["refused: form", "bad", "×"], refused_for_right: ["refused: no right", "bad", "×"],
  refused_by_rule: ["refused: loop's rule", "bad", "×"], ran_and_failed: ["ran and failed", "bad", "×"], timed_out: ["timed out", "bad", "×"],
};
const agent = ({ log, clock, words: text }) => {
  const gone = why(log.record);
  if (gone !== undefined) { lacks(log.agent, "not_recorded", gone, "w12"); return; }
  const a0 = Math.max(0, clock.from), a1 = Math.max(a0, clock.to), span = a1 - a0 || 1;
  const notes = new Map();
  for (const n of text.notes || []) {
    const m = /^turn=(\d+) site=ToolCall \{ call: (\d+) \} text=(.*)$/.exec(n);
    if (m) notes.set(m[1] + "." + m[2], m[3]);
  }
  let w = 0;
  // Kind 3: the start was not read, so it stands where it was known and has no length.
  const place = ([from, to, kind]) => { const end = to < 0 ? a1 : to; return { from: from < 0 ? end : from, to: end, kind }; };
  const calls = log.model_calls.map((c, i) => ({ c, ...place(clock.calls[i]), wire: c.pieces === undefined ? null : clock.wire[w++], said: text.calls?.[i] }));
  const tools = log.tool_call_rows.map((c, i) => {
    // The report counts a call its executor could not make as failed; it did not run.
    const not = c.disposition === "executor_failed" || c.detail === "executor_failed";
    return { c, ...place(clock.tools[i]), said: text.tools?.[i], note: notes.get(c.turn + "." + c.index), what: not ? ["did not run", "bad", "×"] : HAPPENED[c.ending] };
  });
  const decided = log.decisions.map((d, i) => { const [low, high] = clock.decisions[i]; return { d, low: low < 0 ? a0 : low, at: high < 0 ? a1 : high }; });
  const known = (list) => list.filter((x) => x.to <= t);
  const ms = (v) => time(v * 1e6), most = (x) => (x.kind === 1 ? "at most " : "");
  const took = (x) => x.kind > 1 ? "not read" : most(x) + ms(x.to - x.from);

  const top = say("");
  on(() => {
    const o = log.record.outcome;
    top.replaceChildren(el("b", "", `${known(calls).length} of ${calls.length} model calls, ${known(tools).length} of ${tools.length} tool calls. `),
      t >= a1 ? `The run ended: ${why(o) ?? words(o)}. ` : "", "Every time is the loop's own clock.",
      calls.concat(tools).some((x) => x.kind === 1) ? " Hatched: the loop read its clock on one side only, so a length is the most it can have been." : "");
  });

  const who = panel("Who did what, when", "", "w12 tall");
  const asked = decided.filter((x) => x.d.kind === "user_turn");
  const [you, youN] = asked.length ? lane(who, "You") : [el("div"), el("span")], [model, modelN] = lane(who, "Model"), [cmd, cmdN] = lane(who, "Tools"), draw = [];
  // A person's turn opens the turn its request is in, so it was there when that turn began.
  for (const x of asked) draw.push(block(you, "you", x.low, Math.min(a1, x.low + span * .008), a0, span));
  for (const x of calls) {
    const most1 = x.kind === 1 ? "most" : "", bad = typeof x.c.output !== "number", on1 = block(model, most1, x.from, x.to, a0, span), off = bad && block(model, "bad " + most1, x.from, x.to, a0, span);
    draw.push((now) => { on1(bad && now >= x.to ? -1 : now); if (bad) off(now >= x.to ? now : -1); });
  }
  for (const x of tools) {
    const open = x.kind === 2;
    const wait = block(cmd, "wait", x.from, x.to, a0, span), end = block(cmd, `${open ? "open" : x.what[1]} ${x.kind === 1 ? "most" : ""}`, x.from, x.to, a0, span);
    draw.push((now) => { wait(now < x.to ? now : -1); end(now >= x.to ? now : -1); });
  }
  on(() => { for (const d of draw) d(t); put(youN, `${asked.filter((x) => x.low <= t).length} turns`); put(modelN, `${known(calls).length} calls`); put(cmdN, `${known(tools).length} calls`); });
  key(who, ...(asked.length ? [["you", "You"]] : []), ["", "Model"], ["good", "Ran and passed"], ["bad", "Failed or did not run"], ["open", "End not read"]);

  const fast = panel("Reply speed", ""), fastest = figure(fast, "");
  const speeds = calls.filter((x) => x.kind < 2 && x.to > x.from && typeof x.c.output === "number").map((x) => [x.to, x.c.output * 1000 / (x.to - x.from), x]);
  plot(fast, "Tokens a second of each reply", speeds.map((s) => [s[0], s[1]]), a0, a1);
  fast.append(el("p", "", "The reply's tokens over the whole call, the wait for the first one included."));
  on(() => { const s = speeds.filter((x) => x[0] <= t).pop(); fastest(s ? (s[2].kind ? "≥ " : "") + s[1].toFixed(1) : "–", s ? "tokens a second, last reply" : "no reply yet"); });

  const firsts = calls.filter((x) => typeof x.c.first_token_ns === "number").map((x) => [x.from + x.c.first_token_ns / 1e6, x.c.first_token_ns]);
  if (firsts.length) {
    const p = panel("Time to first token", "as the harness saw it"), big = figure(p, ""), f = facts(p, ["Longest", "Replies"]);
    on(() => { const m = spread(firsts.filter((x) => x[0] <= t).map((x) => x[1])); big(m ? time(m.mid) : "–", m ? "median, from the request" : "none yet"); f(m ? time(m.last) : "–", `${m ? m.n : 0} of ${calls.length}`); });
  } else lacks("Time to first token", "not_recorded", why(log.time_to_first_token_ns) ?? "No reply came in pieces.");
  const gaps = calls.flatMap((x) => (x.wire?.[1] || []).slice(1).map((p, i) => [x.from + p / 1e6, p - x.wire[1][i]])).sort((a, b) => a[0] - b[0]);
  if (gaps.length) {
    const p = panel("Time between pieces", "as the harness saw it"), big = figure(p, "");
    plot(p, "Wait before each piece", gaps, a0, a1);
    const f = facts(p, ["95 of 100 within", "Longest"]), ats = gaps.map((g) => g[0]);
    on(() => { const m = spread(gaps.slice(0, upto(ats, t)).map((x) => x[1])); big(m ? time(m.mid) : "–", m ? "median; a piece can hold several tokens" : "none yet"); f(m ? time(m.high) : "–", m ? time(m.last) : "–"); });
  } else lacks("Time between pieces", "not_recorded", why(log.gap_between_pieces_ns) ?? "No reply came in two pieces or more.");
  const answered = calls.filter((x) => x.wire && x.wire[0] >= 0).map((x) => [x.from + x.wire[0] / 1e6, x.wire[0]]);
  if (answered.length) {
    const p = panel("Connect and answer", ""), big = figure(p, ""), f = facts(p, ["Longest"]);
    p.append(el("p", "", "From before the connection to the answer's headers: TLS and the server's own wait are both in it."));
    on(() => { const m = spread(answered.filter((x) => x[0] <= t).map((x) => x[1])); big(m ? time(m.mid) : "–", m ? "median" : "none yet"); f(m ? time(m.last) : "–"); });
  } else lacks("Connect and answer", "not_recorded", calls.some((x) => x.wire) ? "No call of the times log says when its answer's headers came." : "The run was not timed (run om-loop with --tap).");

  const tk = panel("Tokens", ""), total = figure(tk, ""), tf = facts(tk, ["Sent", "Received", "Of them reasoning", "Read from its cache"]);
  on(() => {
    const k = known(calls).filter((x) => typeof x.c.output === "number"), sum = (f) => { const v = k.map((x) => x.c[f]); return v.length && v.every((n) => typeof n === "number") ? v.reduce((a, b) => a + b, 0) : null; };
    const said = (n, no) => n === null ? no : num(n), i = sum("input"), o = sum("output");
    total(i === null || o === null ? "–" : num(i + o), k.length ? "sent and received" : "no reply yet");
    tf(said(i, "–"), said(o, "–"), said(sum("thinking"), k.length ? "not recorded" : "–"), said(sum("cached"), k.length ? "not recorded" : "–"));
  });
  const cx = panel("Context", ""), size = figure(cx, "");
  plot(cx, "Tokens of each request", calls.filter((x) => typeof x.c.input === "number").map((x) => [x.to, x.c.input]), a0, a1);
  cx.append(el("p", "", "Shown when the reply came, which is when the endpoint said how many it read."));
  on(() => { const k = known(calls).filter((x) => typeof x.c.input === "number").pop(); size(k ? num(k.c.input) : "–", k ? "tokens in the last request" : "no reply yet"); });

  const tl = panel("Tool calls", "", "good"), well = figure(tl, ""), shown = el("div", "marks");
  tl.append(shown);
  const tlf = facts(tl, ["Ran and passed", "Ran and failed", "Did not run or refused"]);
  let hadTools = -1;
  on(() => {
    const k = known(tools), of = (f) => k.filter(f).length, passed = of((x) => x.what[1] === "good"), failed = of((x) => ["ran and failed", "timed out"].includes(x.what[0]));
    well(`${passed} of ${k.length}`, "ran and passed"); tlf(num(passed), num(failed), num(k.length - passed - failed));
    if (hadTools !== k.length) { hadTools = k.length; shown.replaceChildren(...k.slice(-60).map((x) => { const s = el("span", x.what[1], x.what[2]); s.title = `Turn ${x.c.turn}, ${x.c.tool}: ${x.what[0]}`; return s; })); }
  });
  tl.append(el("p", "", "Passed means it ended with code 0. What it printed can still say otherwise."));
  const ways = panel("Where the time went", ""), model1 = figure(ways, ""), wf = facts(ways, ["In tool calls", "Waiting, and the loop itself", "Calls with no length read"]);
  on(() => {
    const k = known(calls), c = known(tools), sum = (l) => l.filter((x) => x.kind < 2).reduce((n, x) => n + x.to - x.from, 0);
    const sure = (l) => l.some((x) => x.kind === 1) ? "at most " : "", whole = t >= a1 && !k.concat(c).some((x) => x.kind);
    model1(k.length ? ms(sum(k)) : "–", k.length ? sure(k) + "in model calls" : "no reply yet");
    wf(sure(c) + ms(sum(c)), whole ? ms(a1 - a0 - sum(k) - sum(c)) : "not known", num(k.concat(c).filter((x) => x.kind > 1).length));
  });
  const end = (title, v, said, text) => {
    if (why(v) !== undefined) return lacks(title, "not_recorded", why(v), "w6");
    const p = panel(title, "", "hard w6"), big = figure(p, "");
    p.append(el("p", "", text));
    on(() => t >= a1 ? big(said(v), "over the whole run") : big("–", "known when the run ends"));
  };
  end("Energy", why(log.energy) !== undefined ? log.energy : log.energy.microjoules, (v) => (v / 1e6).toFixed(1) + " J", "The whole machine's counters, whatever else it was doing. A provider's machines are not in it.");
  end("Cost", why(log.cost) !== undefined ? log.cost : log.cost.pico_usd, (v) => "$" + (v / 1e12).toFixed(4), "From the dated price list the report was made with.");

  const dl = panel("Decision log", `${decided.length} in the chain`, "w12"), dAt = decided.map((x) => x.at);
  rowsOf(dl, ["Between", "Turn", "Decision", "Choice", "Receipt"], () => decided.slice(0, upto(dAt, t)).map(({ d, low, at }) => [
    [ms(low - a0) === ms(at - a0) ? ms(at - a0) : `${ms(low - a0)} and ${ms(at - a0)}`, "m"], [why(d.turn) === undefined ? String(d.turn) : "–", "m"], [words(d.kind)], [words(d.choice) + (typeof d.number === "number" && d.number ? ` (${num(d.number)})` : ""), /fail|refus|gated|cancel|gave_up/.test(d.kind + d.choice) ? "bad" : "live"],
    [d.receipt.slice(0, 12), "m", null, d.receipt]]));

  const qa = panel("Question the run", D.text ? "with its text" : "", "w12"), bar = el("div", "ask"), find = el("input");
  find.type = "search"; find.placeholder = D.text ? "Search the words and the record" : "Search tools, endings and receipts"; find.setAttribute("aria-label", find.placeholder);
  let pick = "all";
  const told = (v) => v === undefined ? [] : why(v) === undefined ? (v ? [v] : []) : [];
  const facts1 = [
    ...calls.map((x) => ({ x, who: "Model", cls: "live", bad: typeof x.c.output !== "number", what: words(why(x.c.ended) ?? x.c.ended), more: [...told(x.said?.[1]).map((s) => "Reasoning: " + s), ...told(x.said?.[0])] })),
    ...tools.map((x) => ({ x, who: x.c.tool, cls: x.what[1], bad: x.what[1] === "bad", what: x.what[0] + (typeof x.c.detail_number === "number" && x.c.detail === "exited" ? `, code ${x.c.detail_number}` : ""), more: [...told(x.said?.[0]), ...told(x.said?.[1]), ...(x.note ? ["run.txt says: " + x.note] : [])] })),
  ].sort((a, b) => a.x.to - b.x.to || a.x.from - b.x.from);
  const QUESTIONS = { all: "Show everything", bad: "What failed?", long: "What took longest?", model: "What did the model say?", tool: "What did it run?" };
  const buttons = Object.entries(QUESTIONS).map(([k, n]) => {
    const b = el("button", "", n);
    b.type = "button"; b.setAttribute("aria-pressed", String(k === pick));
    b.addEventListener("click", () => { pick = k; buttons.forEach((o) => o.setAttribute("aria-pressed", String(o === b))); table.version = pick + find.value; draw1(); });
    return b;
  });
  find.addEventListener("input", () => { table.version = pick + find.value; draw1(); });
  bar.append(...buttons, find); qa.append(bar);
  const table = () => {
    const q = find.value.trim().toLowerCase();
    let all = facts1.filter((f) => f.x.to <= t && (pick !== "bad" || f.bad) && (pick !== "model" || f.who === "Model") && (pick !== "tool" || f.who !== "Model")
      && (!q || [f.who, f.what, f.x.c.receipt, "turn " + f.x.c.turn, ...f.more].join("\n").toLowerCase().includes(q)));
    if (pick === "long") all = all.filter((f) => f.x.kind < 2).sort((a, b) => (a.x.to - a.x.from) - (b.x.to - b.x.from));
    return all.map((f) => [[f.x.kind === 3 ? "–" : ms(f.x.from - a0), "m"], [String(f.x.c.turn), "m"], [f.who, f.cls], [f.what, f.bad ? "bad" : "", f.more], [took(f.x), "m"], [f.x.c.receipt.slice(0, 12), "m", null, f.x.c.receipt]]);
  };
  table.version = pick;
  rowsOf(qa, ["Began", "Turn", "Who", "What came of it", "Took", "Receipt"], table);
  qa.append(el("p", "", D.text ? "This page holds the run's own words: give it only to who may read the run. A line from run.txt is not in the chain, so no receipt shows it."
    : "What was said and run is not in this page. It stays in the run's folder, where each receipt leads; om-report board --text makes a page with it."));
};

// ---- the sides, and the replay
const sides = [], servers = Array.isArray(D.servers) ? D.servers : [D.servers];
const callsOf = D.agents.flatMap(({ log }) => (log.model_calls || []).filter((c) => c.server).map((c) => [c.server.ticket, `${D.agents.length > 1 ? log.agent + " " : ""}turn ${c.turn}`]));
const serverless = (lack, kind) => () => {
  say(el("b", "", kind === "no_access" ? "No access. " : "Not recorded. "), lack.charAt(0).toUpperCase() + lack.slice(1));
  for (const n of ["Requests in flight", "Tokens a second", "Time to first token", "Time between tokens", "Where a step's time goes", "The engine's own time", "Cache pages in use", "Engine memory", "Drafted tokens kept"])
    lacks(n, kind, kind === "no_access" ? "It is on the server that answered." : "This server's times cannot be shown.");
  for (const [n, text] of NEVER) lacks(n, kind, kind === "no_access" ? "It is on the server that answered. Our own server does not record it either." : text);
};
const ofServers = servers.map((s, i) => {
  const lack = why(s), name = servers.length > 1 ? `Our server ${i + 1}` : "Our server";
  return lack === undefined ? { name, unit: 1, from: 0, to: s.span, log: s.log, draw: () => ours(s, servers.length === 1 ? callsOf : []) }
    : { name, unit: 1, from: 0, to: 0, log: "", lack, draw: serverless(lack, s.no_access !== undefined ? "no_access" : "not_recorded") };
});
const ofAgents = D.agents.map((a) => ({ name: D.agents.length > 1 ? a.log.agent : "The agent", unit: 1e6, from: Math.max(0, a.clock.from ?? 0), to: Math.max(0, a.clock.to ?? 0), log: a.log.record.head ?? "", draw: () => agent(a) }));
// A side with something to show comes first.
sides.push(...ofServers.filter((s) => s.lack === undefined), ...ofAgents, ...ofServers.filter((s) => s.lack !== undefined));
const tabs = el("nav", "tabs"), go = el("button", "go", "Replay in real time"), clock = el("output"), slide = el("input"), left = el("span"), right = el("span", "", D.text ? "holds the run's text" : "holds no text of the run");
go.type = "button"; slide.type = "range"; slide.min = 0; slide.max = 1000; slide.setAttribute("aria-label", "Moment of the run");
const draw1 = () => { for (const f of updates) f(); };
const showClock = () => {
  const s = side, now = (t - s.from) * s.unit, all = (s.to - s.from) * s.unit;
  put(clock, `${(now / 1e9).toFixed(1)} s of ${(all / 1e9).toFixed(1)} s`);
  slide.value = s.to > s.from ? Math.round((t - s.from) / (s.to - s.from) * 1000) : 1000;
  slide.setAttribute("aria-valuetext", clock.textContent);
  put(go, playing ? "Pause" : t >= s.to || t <= s.from ? "Replay in real time" : "Go on");
};
const choose = (s) => {
  side = s; t = s.to; playing = false; updates = [];
  main.replaceChildren();
  tabs.querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-pressed", String(sides[i] === s)));
  s.draw();
  const still = s.to <= s.from;
  go.disabled = slide.disabled = still;
  put(left, `${s.name}${s.log ? " · record " + s.log.slice(0, 16) : ""}`);
  draw1(); showClock();
};
let before = 0;
const tick = (now) => {
  if (!playing) return;
  t = Math.min(side.to, t + (now - before) * 1e6 / side.unit * speed);
  before = now;
  if (t >= side.to) playing = false;
  // Ten times a second is as fast as a person reads, and the last moment is always drawn.
  if (now - moved > 100 || !playing) { moved = now; draw1(); }
  showClock();
  if (playing) requestAnimationFrame(tick);
};
go.addEventListener("click", () => {
  playing = !playing;
  if (playing) { if (t >= side.to) t = side.from; before = performance.now(); moved = 0; requestAnimationFrame(tick); }
  showClock();
});
slide.addEventListener("input", () => { playing = false; t = side.from + (side.to - side.from) * slide.value / 1000; draw1(); showClock(); });
const rates = [1, 4, 10].map((k) => {
  const b = el("button", "", k + "×");
  b.type = "button"; b.setAttribute("aria-pressed", String(k === 1)); b.setAttribute("aria-label", k === 1 ? "Real time" : `${k} times as fast`);
  b.addEventListener("click", () => { speed = k; rates.forEach((o) => o.setAttribute("aria-pressed", String(o === b))); });
  return b;
});
for (const s of sides) { const b = el("button", "", s.name); b.type = "button"; b.addEventListener("click", () => choose(s)); tabs.append(b); }
document.body.append(
  el("header", "", el("div", "brand", svg("svg", { width: 22, height: 22, viewBox: "0 0 24 24", "aria-hidden": "true" }, svg("path", { d: "M12 3 3 21h4.5L12 11l4.5 10H21z" })), "ARES", el("span", "", "TELEMETRY")), tabs),
  main, el("footer", "", el("div", "replay", go, ...rates, clock, slide), el("div", "bar", left, right)));
// board.html#1/9.5 opens the second side at 9.5 seconds, so that a moment can be pointed at.
const asked = /^#(\d+)\/(\d+(?:\.\d+)?)$/.exec(location.hash);
choose(sides[asked ? asked[1] : 0] ?? sides[0]);
if (asked) { t = Math.min(side.to, side.from + asked[2] * 1e9 / side.unit); draw1(); showClock(); }
