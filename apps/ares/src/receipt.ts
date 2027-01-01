// One entry of a closed run's logs, by its digest: where it stands and how
// it is bound to its log's head.
//
// Provenance: written in this repository (packet EDGE-7, 2026-12-25). No
// source file is carried.

import { badge, copyButton, digest, el, link } from "./dom.js";
import type { Digest } from "./view.js";
import * as wire from "./wire.js";
import { fault, log } from "./words.js";

/** A receipt, short, leading to where it stands. */
export function receiptLink(of: Digest): HTMLElement {
  const a = link("receipt", "", `#/receipt/${of}`);
  a.append(digest(of));
  a.setAttribute("aria-label", `Receipt ${of.slice(0, 12)}`);
  return a;
}

/** `until` says that something else is shown: what comes later is dropped. */
export async function showReceipt(
  at: HTMLElement, of: Digest, until: AbortSignal,
): Promise<void> {
  const digestRow = el("div", "digest-bar", el("p", "whole", el("code", "", of)),
    copyButton(of, "Copy digest"));
  at.append(el("h1", "", "Receipt"), digestRow);
  try {
    const r = await wire.receipt(of);
    if (until.aborted) {
      return;
    }
    const steps = r.path.length === 1 ? "1 entry" : `${r.path.length} entries`;
    const summaryCard = el("section", "card receipt-card",
      el("div", "card-head",
        badge("ok", "Chain verified"),
        badge("neutral", `Entry ${r.place}`),
        badge("neutral", steps)),
      el("p", "", `Entry ${r.place} of ${log(r.log)}. The edge read that log again and it holds `
        + `together: ${steps} lead from this one to the log's head.`),
      el("dl", "facts",
        el("dt", "", "Run"), el("dd", "", link("mono-link", r.run.slice(0, 12), `#/run/${r.run}`)),
        el("dt", "", "Log"), el("dd", "", log(r.log)),
        el("dt", "", "Place"), el("dd", "", `#${r.place}`),
        el("dt", "", "Head of the log"), el("dd", "", el("code", "", r.head))));

    const pathList = el("ol", "path", ...r.path.map((d, idx) => {
      const cls = idx === 0 && idx === r.path.length - 1 ? "path-entry path-head"
        : idx === 0 ? "path-entry"
        : idx === r.path.length - 1 ? "path-head"
        : "";
      return el("li", cls, el("code", "", d));
    }));

    at.append(
      summaryCard,
      el("details", "card chain-details",
        el("summary", "", `The entries up to the head (${r.path.length})`),
        pathList),
      el("p", "note", "This shows a changed or missing entry only against a head you kept "
        + "somewhere else."));
  } catch (e) {
    if (!until.aborted) {
      at.append(el("p", "fault", fault(e)));
    }
  }
}
