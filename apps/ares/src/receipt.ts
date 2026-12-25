// One entry of a closed run's logs, by its digest: where it stands and how
// it is bound to its log's head.
//
// Provenance: written in this repository (packet EDGE-7, 2026-12-25). No
// source file is carried.

import { digest, el, link } from "./dom.js";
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
  at.append(el("h1", "", "Receipt"), el("p", "whole", el("code", "", of)));
  try {
    const r = await wire.receipt(of);
    if (until.aborted) {
      return;
    }
    const steps = r.path.length === 1 ? "1 entry" : `${r.path.length} entries`;
    at.append(
      el("p", "", `Entry ${r.place} of ${log(r.log)}. The edge read that log again and it holds `
        + `together: ${steps} lead from this one to the log's head.`),
      el("dl", "facts",
        el("dt", "", "Run"), el("dd", "", link("", r.run.slice(0, 12), `#/run/${r.run}`)),
        el("dt", "", "Head of the log"), el("dd", "", el("code", "", r.head))),
      el("details", "", el("summary", "", "The entries up to the head"),
        el("ol", "path", ...r.path.map((d) => el("li", "", el("code", "", d))))),
      el("p", "note", "This shows a changed or missing entry only against a head you kept "
        + "somewhere else."));
  } catch (e) {
    if (!until.aborted) {
      at.append(el("p", "fault", fault(e)));
    }
  }
}
