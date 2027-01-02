// How the page puts things on the screen: elements made one by one, and text.
// Nothing here or elsewhere makes markup of a string.
//
// Provenance: written in this repository (packet EDGE-7, 2026-12-25). No
// source file is carried.

export type Child = Node | string;

/** An element of a class (or none) with these children. */
export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K, name: string, ...children: Child[]
): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (name !== "") {
    e.className = name;
  }
  e.append(...children);
  return e;
}

export function button(name: string, text: string, press: () => void): HTMLButtonElement {
  const b = el("button", name, text);
  b.type = "button";
  b.addEventListener("click", press);
  return b;
}

/** A link to a place in this page. */
export function link(name: string, text: string, hash: string): HTMLAnchorElement {
  const a = el("a", name, text);
  a.href = hash;
  return a;
}

/** What a character looks like that shows nothing, or changes how others are
 * shown: its number. Line breaks and tabs stay. */
const HIDDEN = /[\p{Cc}\p{Cf}\p{Co}\p{Cn}\p{Zl}\p{Zp}\p{Default_Ignorable_Code_Point}]/gu;

export function plain(text: string): string {
  return text.replace(HIDDEN, (c) =>
    c === "\n" || c === "\t" ? c
      : `⟨U+${(c.codePointAt(0) ?? 0).toString(16).toUpperCase().padStart(4, "0")}⟩`);
}

/** Somebody else's words, set apart from the page's own. */
export function quote(whose: string, text: string): HTMLElement {
  const words = el("blockquote", "words", plain(text));
  words.dir = "ltr";
  return el("figure", "said", el("figcaption", "", plain(whose)), words);
}

/** The first digits of a digest, with all of it on asking. */
export function digest(of: string): HTMLElement {
  const code = el("code", "digest", of.slice(0, 12));
  code.title = of;
  return code;
}

/** A compact status badge pill. */
export function badge(kind: string, text: string): HTMLElement {
  return el("span", `badge ${kind}`, text);
}

/** Copies `value` to the clipboard when available, showing brief confirmation. */
export function copyButton(value: string, label = "Copy"): HTMLButtonElement {
  let reset = 0;
  const b = button("copy quiet", label, () => {
    const clip = navigator.clipboard;
    if (clip === undefined) {
      return;
    }
    void clip.writeText(value).then(() => {
      b.textContent = "Copied";
      clearTimeout(reset);
      reset = window.setTimeout(() => {
        b.textContent = label;
      }, 1500);
    }, () => {
      b.textContent = "Copy failed";
      clearTimeout(reset);
      reset = window.setTimeout(() => {
        b.textContent = label;
      }, 1500);
    });
  });
  b.setAttribute("aria-label", `${label} ${value.slice(0, 12)}`);
  return b;
}

/** A labelled field; the label is the field's name for a screen reader too. */
export function field(text: string, input: HTMLInputElement | HTMLTextAreaElement): HTMLElement {
  return el("label", "field", el("span", "", text), input);
}

/** Makes `at` hold one node for each item, in order. A node stays while its
 * key does, so what is being typed in it is not lost. */
export function keep<T>(at: HTMLElement, items: readonly T[], key: (t: T) => string,
  make: (t: T) => HTMLElement): void {
  const old = new Map<string, HTMLElement>();
  for (const n of at.children) {
    if (n instanceof HTMLElement) {
      old.set(n.dataset["key"] ?? "", n);
    }
  }
  const now = items.map((t) => {
    const k = key(t);
    const n = old.get(k) ?? make(t);
    n.dataset["key"] = k;
    return n;
  });
  const same = now.length === at.children.length && now.every((n, i) => at.children[i] === n);
  if (!same) {
    // Moving a node takes the focus from what is in it.
    const held = document.activeElement;
    at.replaceChildren(...now);
    if (held instanceof HTMLElement && at.contains(held)) {
      held.focus();
    }
  }
}
