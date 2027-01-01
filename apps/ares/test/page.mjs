// Works the page in a real browser as a person does, and fails on the first
// thing that is not as it should be:
//
//     node page.mjs URL TOKEN-FILE-OF-AN-OPERATOR TOKEN-FILE-OF-A-VIEWER
//
// It drives Chrome over its DevTools protocol with what Node has built in.
// The test that starts it (crates/om-harness-model/tests/suite/app_page.rs)
// reads `run ID`, `restart` and `done` from it and answers `back` once the
// edge is up again. BROWSER names another Chrome; SHOTS a folder for pictures.
//
// Provenance: written in this repository (packet EDGE-7, 2026-12-25).

import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";

const [url, operatorFile, viewerFile] = process.argv.slice(2);
const operator = readFileSync(operatorFile, "utf8").trim();
const viewer = readFileSync(viewerFile, "utf8").trim();
const answers = createInterface({ input: process.stdin })[Symbol.asyncIterator]();

const browser = [process.env.BROWSER, "/usr/bin/google-chrome", "/usr/bin/chromium",
  "/opt/pw-browsers/chromium", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
  .find((b) => b && existsSync(b));
if (!browser) {
  throw new Error("no Chrome here; name one in BROWSER");
}
const profile = mkdtempSync(join(tmpdir(), "ares-page-"));
const chrome = spawn(browser, ["--headless=new", "--remote-debugging-port=0", "--no-first-run",
  "--no-default-browser-check", "--disable-background-networking", "--disable-component-update",
  "--no-proxy-server", "--disable-gpu", `--user-data-dir=${profile}`,
  // Chrome refuses its own sandbox to root, and says so.
  ...(process.getuid() === 0 ? ["--no-sandbox"] : []), "about:blank"],
{ stdio: ["ignore", "ignore", "pipe"] });
const gone = new Promise((done) => chrome.on("exit", done));

const deadline = (ms, what) => new Promise((_, no) => {
  setTimeout(() => no(new Error(`${what}: not after ${ms} ms`)), ms).unref();
});
const chromeErr = [];
const devtools = await Promise.race([deadline(30_000, "Chrome"), new Promise((found) => {
  createInterface({ input: chrome.stderr }).on("line", (l) => {
    chromeErr.push(l);
    if (chromeErr.length > 20) chromeErr.shift();
    const at = /DevTools listening on (ws:\S+)/.exec(l);
    if (at) {
      found(at[1]);
    }
  });
})]);

const socket = new WebSocket(devtools);
await new Promise((ok, no) => {
  socket.onopen = ok;
  socket.onerror = no;
});
let last = 0;
let session;
const waiting = new Map();
const bad = [];
const asked = [];
socket.onmessage = ({ data }) => {
  const m = JSON.parse(data);
  if (m.id !== undefined) {
    const { ok, no } = waiting.get(m.id);
    waiting.delete(m.id);
    m.error ? no(new Error(JSON.stringify(m.error))) : ok(m.result);
  } else if (m.method === "Runtime.exceptionThrown") {
    bad.push(`exception: ${JSON.stringify(m.params.exceptionDetails)}`);
  } else if (m.method === "Runtime.consoleAPICalled") {
    bad.push(`console: ${JSON.stringify(m.params.args)}`);
  } else if (m.method === "Log.entryAdded" && m.params.entry.source !== "network"
      && m.params.entry.level !== "verbose") {
    // A refused request is a line of source `network`; a policy that was
    // broken is one of source `security`. Advice comes as `verbose`.
    bad.push(`log: ${JSON.stringify(m.params.entry)}`);
  } else if (m.method === "Network.requestWillBeSent") {
    asked.push(m.params.request);
  } else if (m.method === "Page.javascriptDialogOpening") {
    bad.push("a dialog opened");
  }
};
socket.onclose = () => {
  for (const { no } of waiting.values()) {
    no(new Error("Chrome DevTools socket closed"));
  }
  waiting.clear();
};
const cdp = (method, params = {}) => new Promise((ok, no) => {
  if (socket.readyState !== 1) {
    no(new Error(`CDP ${method} (${params.expression ?? ""}): socket closed (ws=${socket.readyState}, chromeExit=${chrome.exitCode})\n${chromeErr.join("\n")}`));
    return;
  }
  last += 1;
  const id = last;
  const t = setTimeout(() => {
    waiting.delete(id);
    no(new Error(`CDP ${method} (${params.expression ?? ""}) timed out after 15s (ws=${socket.readyState}, chromeExit=${chrome.exitCode}, bad=${bad.length})\n${chromeErr.join("\n")}`));
  }, 15_000);
  t.unref();
  waiting.set(id, {
    ok: (r) => { clearTimeout(t); ok(r); },
    no: (e) => { clearTimeout(t); no(e); },
  });
  socket.send(JSON.stringify({ id, method, params, sessionId: session }));
});
const js = async (expression) => {
  const r = await cdp("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) {
    throw new Error(JSON.stringify(r.exceptionDetails));
  }
  return r.result.value;
};
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
/** Waits until the expression is true of the page, and gives its value. */
async function until(what, expression, ms = 30_000) {
  for (const since = Date.now(); ;) {
    const v = await js(expression);
    if (v) {
      return v;
    }
    if (Date.now() - since > ms) {
      throw new Error(`${what}: not after ${ms} ms. The page says:\n${await js("document.body.innerText")}`);
    }
    await sleep(50);
  }
}
const check = (what, is, more = "") => {
  if (!is) {
    throw new Error(`${what} ${more}`);
  }
  console.log(`ok ${what}`);
};
/** The visible element of `css` whose own words begin with `text`. */
const find = (css, text) => `[...document.querySelectorAll(${JSON.stringify(css)})].find((e) =>
  e.checkVisibility() && e.textContent.trim().startsWith(${JSON.stringify(text)}))`;
/** Presses it with the mouse, where it stands on the screen. */
async function press(css, text) {
  await until(`"${text}" to press`, `(() => { const e = ${find(css, text)}; return !!e && !e.disabled; })()`);
  const [x, y] = await js(`(() => { const e = ${find(css, text)};
    e.scrollIntoView({ block: "center" }); const r = e.getBoundingClientRect();
    return [r.x + Math.min(r.width / 2, 40), r.y + r.height / 2]; })()`);
  for (const type of ["mousePressed", "mouseReleased"]) {
    await cdp("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount: 1 });
  }
}
async function type(label, text) {
  await until(`the field "${label}"`, `!!${find("label.field", label)}`);
  await js(`${find("label.field", label)}.querySelector("input, textarea").focus()`);
  await cdp("Input.insertText", { text });
}
const text = () => js("document.querySelector('main').innerText");
async function shot(name) {
  if (process.env.SHOTS) {
    const { data } = await cdp("Page.captureScreenshot", { captureBeyondViewport: true });
    writeFileSync(join(process.env.SHOTS, `${name}.png`), Buffer.from(data, "base64"));
  }
}
async function signIn(token) {
  await type("Your token", token);
  await press("button", "Sign in");
  await until("signed in", `!!${find("button", "Sign out")}`);
}
async function startRun(plan, task) {
  if (!await js(`!!${find("summary", "Start a run")}`)) {
    await press("nav a", "Runs");
  }
  await press("summary", "Start a run");
  await press("label.choice", plan);
  await type("Task", task);
  await press("button", "Start the run");
  return until("the run's page", "location.hash.startsWith('#/run/') && location.hash.slice(6)");
}
/** The numbers of the events on the screen: each once, from 0, in order. */
async function wholeTimeline(what) {
  const seqs = await js("[...document.querySelectorAll('.event .seq')].map((e) => e.textContent)");
  check(what, seqs.length > 3 && seqs.every((s, i) => s === String(i)), seqs.join(" "));
  return seqs.length;
}

async function work() {
  const { targetInfos } = await cdp("Target.getTargets");
  const tab = targetInfos.find((t) => t.type === "page").targetId;
  session = (await cdp("Target.attachToTarget", { targetId: tab, flatten: true })).sessionId;
  for (const d of ["Page", "Runtime", "Log", "Network"]) {
    await cdp(`${d}.enable`);
  }
  await cdp("Emulation.setDeviceMetricsOverride",
    { width: 1200, height: 900, deviceScaleFactor: 1, mobile: false });
  await cdp("Page.navigate", { url });

  // Signing in.
  await until("the page", `!!${find("button", "Sign in")}`);
  check("the page asks nothing with a token before it has one",
    asked.every((r) => !Object.keys(r.headers).some((h) => h.toLowerCase() === "authorization")
      && !new URL(r.url).pathname.startsWith("/v1/")));
  await shot("signin");
  await type("Your token", "a-token-nobody-was-ever-given-0123456789");
  await press("button", "Sign in");
  await until("a refused token", "document.body.innerText.includes('The edge does not know this token.')");
  await js("document.querySelector('input').value = ''");
  await type("Your token", "\u201ccurly\u201d");
  await press("button", "Sign in");
  await until("a token with curly quotes", "document.body.innerText.includes('This is no token')");
  await js("document.querySelector('input').value = ''");
  await signIn(operator);

  // A run is started, followed and steered.
  const id = await startRun("pair", "raise it to ten, no more");
  console.log(`run ${id}`);
  await type("Nudge packet-a", "check the empty input\u2028first,\u2029then\ufe0f the rest");
  await press("button", "Send the nudge");
  await until("the nudge's receipt",
    "document.querySelector('.done')?.innerText.includes('You nudged packet-a. Taken in: ')");
  await press(".nudge button", "Order it to think again");
  await until("the order's receipt",
    "document.querySelector('.done').innerText.includes('You ordered packet-a to think again. Taken in: ')");
  await until("the agent's question", "document.querySelector('.ask')", 60_000);
  const said = await js("document.querySelector('.ask .words').textContent");
  check("an agent's markup is shown as the characters it is",
    said.startsWith("<img src=x onerror=") && said.includes("</script>"), said);
  check("a character that turns the text around is shown by its number",
    said.includes("⟨U+202E⟩a()⟨U+2066⟩") && !/[\u202e\u2066]/u.test(said), said);
  check("nothing was made of an agent's words",
    await js("document.querySelectorAll('img, main script, iframe').length === 0 && document.title === 'Ares runs'"));

  // The page reads the run again and again meanwhile: what is typed stays.
  check("no answer can be sent before one is picked",
    await js(`${find(".ask button", "Send the answer")}.disabled`));
  await press(".ask label.choice", "Go ahead, but change this");
  await type("Your words", "keep the old name, ");
  await sleep(3500);
  await cdp("Input.insertText", { text: "and say so" });
  await shot("question");
  check("what is typed stays while the page is read again",
    await js("document.querySelector('.ask textarea').value") === "keep the old name, and say so");
  await press(".ask button", "Send the answer");
  await until("the answer's receipt",
    "document.querySelector('.done').innerText.includes('You changed what packet-a proposed. Taken in: ')");
  await until("the run to close", "document.querySelector('.facts .closed')", 90_000);
  await until("the last event", "document.querySelector('.event.end')");
  await wholeTimeline("every event stands there once and in order");
  check("a closed run cannot be acted on", await js("document.querySelectorAll('.to, .ask, .nudge').length") === 0);
  await shot("closed");

  await press("button", "Replay from the record");
  const legs = await until("the replay", "document.querySelector('.legs ul')?.innerText", 60_000);
  check("the replay finds no fault", !legs.includes("fail"), legs);

  // Timeline event-kind filters and pause/auto-follow toggles work cleanly.
  const totalBeforeFilter = await js("document.querySelectorAll('.event').length");
  await press(".timeline-filters button", "Seat");
  const seatOnly = await js("[...document.querySelectorAll('.event')].every((e) => e.classList.contains('seat_act'))");
  const seatCount = await js("document.querySelectorAll('.event').length");
  check("event kind filter shows only seat acts", seatOnly && seatCount === 3, `count=${seatCount}`);
  await press(".timeline-filters button", "All");
  check("clearing event kind filter restores all events",
    await js("document.querySelectorAll('.event').length") === totalBeforeFilter);
  await press(".timeline-actions button", "Auto-follow: On");
  check("auto-follow toggles off", await js(`!!${find(".timeline-actions button", "Auto-follow: Off")}`));
  await press(".timeline-actions button", "Auto-follow: Off");
  await press(".timeline-actions button", "Pause stream");
  check("pause stream toggles to resume", await js(`!!${find(".timeline-actions button", "Resume")}`));
  await press(".timeline-actions button", "Resume");

  // JSON may hold these two as they are, and `.` of a pattern stops at them.
  check("words with every kind of line end are an event like any other",
    (await js("document.querySelector('.event.seat_act .words').textContent"))
      === "check the empty input⟨U+2028⟩first,⟨U+2029⟩then⟨U+FE0F⟩ the rest");

  // What each act gave is found, and leads to the log's head.
  const receipts = await js("[...document.querySelectorAll('.done .receipt')].map((a) => a.hash)");
  check("each act has its receipt", new Set(receipts).size === 3, receipts.join(" "));
  const head = await js("document.querySelector('.facts dd:last-child').textContent");
  for (const r of receipts) {
    await js(`location.hash = ${JSON.stringify(r)}`);
    await until("a receipt", `document.querySelector('main .whole')?.textContent === ${JSON.stringify(r.slice(10))}
      && document.querySelector('main .path li:last-child')?.textContent === ${JSON.stringify(head)}`);
  }
  check("each receipt leads to the head the run closed on",
    (await text()).includes("of the coordinator's record"));
  await shot("receipt");

  // What comes late for a receipt no longer shown is dropped.
  await js(`(() => { const ask = window.fetch; window.late = 0;
    window.fetch = async (...a) => { const got = await ask(...a);
      if (String(a[0]).includes("/receipts/")) {
        await new Promise((d) => setTimeout(d, 800)); setTimeout(() => { window.late += 1; }, 100); }
      return got; }; window.fetchAsItWas = ask; })()`);
  await press("nav a", "Runs");
  await until("the list", "!document.querySelector('main .path') && document.querySelector('.runs')");
  await js(`location.hash = ${JSON.stringify(receipts[1])}`);
  await until("the first receipt asked for", `document.querySelector('main .whole')?.textContent
    === ${JSON.stringify(receipts[1].slice(10))}`);
  await js(`location.hash = ${JSON.stringify(receipts[2])}`);
  await until("both answers", "window.late === 2");
  check("a receipt shows its own entry alone",
    await js("document.querySelectorAll('main .path').length") === 1);
  await js(`location.hash = ${JSON.stringify(receipts[1])}`);
  await until("it asked for", `document.querySelector('main .whole')?.textContent
    === ${JSON.stringify(receipts[1].slice(10))}`);
  await press("button", "Sign out");
  await until("the late answer", "window.late === 3");
  check("nothing is shown after signing out", !await js("document.querySelector('main .path')"));

  // A stream that broke is let go before the next is asked for.
  check("no broken stream stays open", await js(`(async () => {
    const { follow } = await import("/app/wire.js"); const signals = []; const open = [];
    window.fetch = async (_, how) => {
      open.push(signals.filter((s) => !s.aborted).length); signals.push(how.signal);
      return new Response(new ReadableStream({ start(c) {
        c.enqueue(new TextEncoder().encode("this is no event\\n\\n")); } })); };
    const end = new AbortController();
    const over = follow("0".repeat(64), end.signal, () => {}, () => { if (signals.length > 1) end.abort(); });
    await over; window.fetch = window.fetchAsItWas;
    return signals.length === 2 && open.every((n) => n === 0); })()`));
  await signIn(operator);

  // A plain om-loop run without a coordinator now streams live events via LOOP-WAL.
  const small = await startRun("small", "say hello");
  await until("live loop events on an uncoordinated run",
    "document.querySelectorAll('.event.loop_entry').length >= 1", 60_000);
  check("uncoordinated run streams live loop_entry events",
    await js("document.querySelectorAll('.event.loop_entry').length >= 1"));
  check("a run without a seat offers no act", await js("!document.querySelector('.to')"));

  const long = await startRun("long", "take your time");
  await until("its agent", "document.querySelector('.to')");

  // A reload forgets the token. A viewer sees everything and does nothing.
  await cdp("Page.reload");
  await until("signed out", `!!${find("button", "Sign in")}`);
  check("the token is kept nowhere", await js("localStorage.length + sessionStorage.length + document.cookie.length") === 0);
  await signIn(viewer);
  await press("nav a", "Runs");
  await until("the runs", "document.querySelectorAll('.run').length === 3");
  check("run list shows KPI strip", await js("document.querySelectorAll('.kpi').length === 4"));
  await press(".filter-bar button", "Closed");
  check("run status filter narrows to closed runs",
    await js("document.querySelectorAll('.run').length === 1"));
  await press(".filter-bar button", "All");
  await until("all runs restored", "document.querySelectorAll('.run').length === 3");
  await shot("runs");
  await press("summary", "Start a run");
  await press("label.choice", "small");
  await type("Task", "not mine to start");
  await press("button", "Start the run");
  await until("a viewer's start refused", "document.querySelector('.start').innerText.includes('Your token does not allow this')");
  await press(`a.run[href="#/run/${long}"]`, "");
  await type("Nudge packet-a", "not mine to say");
  await press("button", "Send the nudge");
  await until("a viewer's act refused", "document.querySelector('.done')?.innerText.includes('Your token does not allow this')");

  // The edge goes and comes back: the page takes the events up where it was.
  await until("its events", "document.querySelectorAll('.event').length > 3");
  await js("document.querySelector('.event').dataset.stood = 'yes'");
  const before = asked.length;
  console.log("restart");
  await until("the page to say so", "document.body.innerText.includes('Trying again.')", 60_000);
  check("the edge is back", (await answers.next()).value === "back");
  await until("the run's end", "!!document.querySelector('.event.end')", 60_000);
  await wholeTimeline("no event is missing or doubled after the edge was gone");
  check("the events that stood there were not asked for again",
    await js("document.querySelector('.event').dataset.stood === 'yes'")
    && asked.slice(before).some((r) => r.headers["last-event-id"] !== undefined));
  await js(`location.hash = "#/run/${small}"`);
  await until("why the other run has no events", "document.querySelector('.facts .stopped')"
    + " && document.body.innerText.includes('ended without a closed record')");
  check("a run without a record offers no replay", !await js(`!!${find("button", "Replay")}`));

  // On a phone.
  await cdp("Emulation.setDeviceMetricsOverride",
    { width: 390, height: 800, deviceScaleFactor: 1, mobile: true });
  check("nothing runs off a narrow screen",
    await js("document.documentElement.scrollWidth <= document.documentElement.clientWidth"));
  await shot("phone");

  check("the page asked this edge alone",
    asked.every((r) => r.url.startsWith(url) || r.url.startsWith("data:,")),
    asked.map((r) => r.url).join(" "));
  check("the browser had nothing to say", bad.length === 0, bad.join("\n"));

  // Last, because the browser says something now: were there a hole in the
  // page after all, the policy would still stand before it.
  check("the browser itself makes no markup of a string", await js(`(() => {
    try { document.createElement("p").innerHTML = "<b>x</b>"; return false; }
    catch (e) { return e instanceof TypeError; } })()`));
  check("and runs no script written into the page", await js(`(async () => {
    const s = document.createElement("script"); s.append("window.taken = 1");
    document.body.append(s); await new Promise((d) => setTimeout(d, 200));
    return window.taken === undefined; })().catch(() => true)`));
  check("and asks no other address", await js(`fetch("http://127.0.0.1:9/").then(() => false,
    () => new Promise((d) => setTimeout(() => d(true), 50)))`)
    && bad.some((b) => b.includes("connect-src")), bad.join("\n"));
}

let failed = 0;
try {
  await Promise.race([work(), deadline(300_000, "the whole of it")]);
  console.log("done");
} catch (e) {
  console.error(e.stack ?? e);
  if (bad.length > 0) {
    console.error(bad.join("\n"));
  }
  failed = 1;
}
chrome.kill();
await gone;
rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
process.exit(failed);
