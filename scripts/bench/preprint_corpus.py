"""Builds the pinned paper library of packet CITE-1 (ONE_MIND.md §8.4.87) from the arXiv papers FRONTIER.md cites.
Provenance: written in this repository, 2026-12-29. Standard library only. No source file is carried.

What it writes into --out: `manifest.txt` and `texts/<sha256>.txt` in the form `om-loop --papers` opens
(crates/om-cite/src/papers.rs), `BUILD.txt` (every count and every refusal with its reason), and `raw/`
(each response as arXiv sent it; a second run reads `raw/` and asks arXiv nothing for what is there).

Rules, each one counted in BUILD.txt:
- An id is a token of FRONTIER.md of the form YYMM.NNNN or YYMM.NNNNN (month 01 to 12, an optional vN, no digit or dot
  touching it). An id arXiv does not know is refused by name.
- One request per paper to arXiv's OAI-PMH interface (metadataPrefix arXivRaw): versions, title, licence, abstract.
  The paper's id in the library carries its latest version, `arxiv:YYMM.NNNNNvN`.
- The abstract of every paper is a text, one line. arXiv states its metadata, abstracts included, to be CC0, so an
  abstract's licence is CC0-1.0 whatever the paper's own licence is.
- The full text is a text only when the paper's own licence is CC BY or CC0 and arXiv serves an HTML rendition of
  that version. It is taken from the rendition's <article>: paragraphs, headings and captions, one a line, inline
  mathematics as its TeX between dollar signs. Tables, displayed equations, footnotes, the author block and the
  bibliography are left out. A line over 8000 bytes is split at a sentence end.
- White space is one space; control characters are dropped (counted); a text with no line is refused.
- A paper is held out when the first 4 bytes of SHA-256("om-papers-held-out-1" 0x00 paper id), as a number, leave
  remainder 0 on division by 10. A held-out paper's texts are pinned in the manifest and no run may read them.
- At most one request every three seconds, one connection at a time (arXiv's terms of use for its interfaces).
  A request that fails three times ends the build with status 1; what was fetched stays in `raw/`.
- With --pins MANIFEST the build must reproduce that manifest byte for byte, else it ends with status 1 and names
  the first line that differs.

Usage: python3 -I scripts/bench/preprint_corpus.py --frontier FRONTIER.md --out DIR [--abstracts-only]
       [--offline] [--pins MANIFEST] [--limit N]
"""
import argparse
import hashlib
import html.parser
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

OAI = "https://oaipmh.arxiv.org/oai?verb=GetRecord&identifier=oai:arXiv.org:{id}&metadataPrefix=arXivRaw"
HTML = "https://arxiv.org/html/{id}v{version}"
ABS = "https://arxiv.org/abs/{id}v{version}"
AGENT = "om-preprint-corpus/1 (research script)"
SPACING = 3.0
MAX_LINE_BYTES = 8000
ID = re.compile(r"(?<![\d.])(\d{2})(\d{2})\.(\d{4,5})(?:v\d+)?(?![\d])")
LICENCES = {
    "creativecommons.org/licenses/by/4.0": "CC-BY-4.0",
    "creativecommons.org/licenses/by/3.0": "CC-BY-3.0",
    "creativecommons.org/publicdomain/zero/1.0": "CC0-1.0",
    "creativecommons.org/licenses/by-sa/4.0": "CC-BY-SA-4.0",
    "creativecommons.org/licenses/by-nc-sa/4.0": "CC-BY-NC-SA-4.0",
    "creativecommons.org/licenses/by-nc-sa/3.0": "CC-BY-NC-SA-3.0",
    "creativecommons.org/licenses/by-nc-nd/4.0": "CC-BY-NC-ND-4.0",
    "creativecommons.org/licenses/by-nc/4.0": "CC-BY-NC-4.0",
    "creativecommons.org/licenses/by-nd/4.0": "CC-BY-ND-4.0",
    "arxiv.org/licenses/nonexclusive-distrib/1.0": "arXiv-nonexclusive-1.0",
    "arxiv.org/licenses/assumed-1991-2003": "arXiv-assumed-1991-2003",
}
FULL_OK = re.compile(r"^(CC0|CC-BY)-\d+\.\d+$")

_last = [0.0]


def fail(why):
    print(f"preprint_corpus: {why}", file=sys.stderr)
    sys.exit(1)


def ids_of(frontier):
    """The arXiv ids FRONTIER.md writes, ascending."""
    text = open(frontier, encoding="utf-8").read()
    found = {f"{m[1]}{m[2]}.{m[3]}" for m in ID.finditer(text) if 1 <= int(m[2]) <= 12}
    return sorted(found)


def fetch(url, path, offline):
    """The bytes at `url` and its HTTP status, from `path` when it is there. One request every three seconds."""
    if os.path.exists(path):
        return open(path, "rb").read(), 200, False
    if os.path.exists(path + ".404"):
        return b"", 404, False
    if offline:
        fail(f"--offline, and {path} is not there")
    for attempt in (1, 2, 3):
        wait = SPACING * attempt - (time.monotonic() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.monotonic()
        try:
            request = urllib.request.Request(url, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(request, timeout=60) as reply:
                body = reply.read()
            tmp = path + ".part"
            with open(tmp, "wb") as f:
                f.write(body)
            os.replace(tmp, path)
            return body, 200, True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                open(path + ".404", "wb").close()
                return b"", 404, True
            last = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = str(e)
    fail(f"{url}: three requests failed, the last with {last}")


def clean(text, dropped):
    """`text` with white space as one space and no control character; `dropped[0]` counts the controls."""
    out = []
    for ch in unicodedata.normalize("NFC", text):
        if ch.isspace():
            out.append(" ")
        elif unicodedata.category(ch) in ("Cc", "Cf", "Co", "Cs", "Cn"):
            dropped[0] += 1
        else:
            out.append(ch)
    return " ".join("".join(out).split())


def split_long(line):
    """`line` as lines of at most MAX_LINE_BYTES bytes, cut after a sentence end where there is one."""
    lines = []
    while len(line.encode()) > MAX_LINE_BYTES:
        head = line.encode()[:MAX_LINE_BYTES].decode("utf-8", "ignore")
        cut = max(head.rfind(". "), head.rfind("? "), head.rfind("! "))
        cut = cut + 1 if cut > 0 else head.rfind(" ")
        if cut <= 0:
            cut = len(head)
        lines.append(line[:cut].strip())
        line = line[cut:].strip()
    return [l for l in lines + [line] if l]


class Article(html.parser.HTMLParser):
    """The lines of an arXiv HTML rendition: paragraphs, headings and captions of its <article>."""

    BLOCKS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "figcaption"}
    SKIP_TAGS = {"table", "nav", "footer", "script", "style", "button", "svg", "cite"}
    SKIP_CLASSES = {"ltx_bibliography", "ltx_authors", "ltx_note", "ltx_dates", "ltx_page_footer", "ltx_role_footnote",
                    "ltx_tag_bibitem", "ltx_ERROR"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.lines, self.buf = [], None
        self.article = 0
        self.skip_tag, self.skip_depth = None, 0
        self.block = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if self.skip_tag:
            if tag == self.skip_tag:
                self.skip_depth += 1
            return
        if tag == "article":
            self.article += 1
            return
        if not self.article:
            return
        classes = set((a.get("class") or "").split())
        if tag == "math":
            if self.buf is not None and a.get("alttext"):
                self.buf.append(f" ${a['alttext']}$ ")
            self.skip_tag, self.skip_depth = tag, 1
        elif tag in self.SKIP_TAGS or classes & self.SKIP_CLASSES:
            if tag in ("br", "img", "hr", "meta", "link", "input"):
                return
            self.skip_tag, self.skip_depth = tag, 1
        elif tag in self.BLOCKS and self.block is None:
            self.block, self.buf = tag, []
        elif tag == "br" and self.buf is not None:
            self.buf.append(" ")

    def handle_endtag(self, tag):
        if self.skip_tag:
            if tag == self.skip_tag:
                self.skip_depth -= 1
                if self.skip_depth == 0:
                    self.skip_tag = None
            return
        if tag == "article" and self.article:
            self.article -= 1
        elif tag == self.block:
            self.lines.append("".join(self.buf))
            self.block, self.buf = None, None

    def handle_data(self, data):
        if self.buf is not None and not self.skip_tag:
            self.buf.append(data)


def article_lines(body, dropped):
    parser = Article()
    parser.feed(body.decode("utf-8", "replace"))
    parser.close()
    lines = []
    for raw in parser.lines:
        line = clean(raw, dropped)
        # Space the extractor put round inline mathematics, before punctuation.
        line = re.sub(r" ([,.;:)])", r"\1", line)
        if line:
            lines.extend(split_long(line))
    return lines


def record(body):
    """(versions, title, licence URL or None, abstract), or the OAI error code, of one arXivRaw reply."""
    # A reply that declares a document type or an entity is refused before it is parsed: OAI-PMH replies declare
    # neither, and both of the known attacks on an XML parser (entity expansion, external entities) need one.
    if b"<!DOCTYPE" in body or b"<!ENTITY" in body:
        return "a-reply-that-declares-entities"
    root = ET.fromstring(body)
    oai = "{http://www.openarchives.org/OAI/2.0/}"
    raw = "{http://arxiv.org/OAI/arXivRaw/}"
    error = root.find(f"{oai}error")
    if error is not None:
        return error.get("code") or "error"
    r = root.find(f".//{raw}arXivRaw")
    if r is None:
        return "no-record"
    versions = [v.get("version") for v in r.findall(f"{raw}version")]
    get = lambda name: (r.findtext(f"{raw}{name}") or "")
    return versions, get("title"), (r.findtext(f"{raw}license") or None), get("abstract")


def held_out(paper):
    digest = hashlib.sha256(b"om-papers-held-out-1\x00" + paper.encode()).digest()
    return int.from_bytes(digest[:4], "big") % 10 == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frontier", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--abstracts-only", action="store_true", help="fetch no HTML rendition")
    ap.add_argument("--offline", action="store_true", help="read raw/ only; a missing response ends the build")
    ap.add_argument("--pins", help="a manifest this build must reproduce byte for byte")
    ap.add_argument("--limit", type=int, help="take only the first N ids (for a trial of the script)")
    args = ap.parse_args()

    ids = ids_of(args.frontier)
    cited = len(ids)
    if args.limit:
        ids = ids[: args.limit]
    raw_dir, text_dir = os.path.join(args.out, "raw"), os.path.join(args.out, "texts")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(text_dir, exist_ok=True)

    texts, titles, held = [], {}, []
    refused, paper_licences, full_state = [], {}, {}
    dropped, requests = [0], 0

    def add_text(text_id, lines, licence, url):
        body = ("\n".join(lines) + "\n").encode()
        digest = hashlib.sha256(body).hexdigest()
        with open(os.path.join(text_dir, f"{digest}.txt"), "wb") as f:
            f.write(body)
        texts.append((text_id, digest, len(body), len(lines), licence, url))

    for n, aid in enumerate(ids, 1):
        body, _, asked = fetch(OAI.format(id=aid), os.path.join(raw_dir, f"oai-{aid}.xml"), args.offline)
        requests += asked
        got = record(body)
        if isinstance(got, str):
            refused.append((aid, f"arXiv answers {got}"))
            continue
        versions, title, licence_url, abstract = got
        if not versions or not re.fullmatch(r"v\d+", versions[-1]):
            refused.append((aid, "the record names no version"))
            continue
        version = int(versions[-1][1:])
        paper = f"arxiv:{aid}v{version}"
        line = clean(abstract, dropped)
        title = clean(title, dropped)[:300]
        if not line or not title:
            refused.append((aid, "the record has no abstract or no title"))
            continue
        key = re.sub(r"^https?://", "", licence_url or "").rstrip("/")
        licence = LICENCES.get(key, "none-stated" if not licence_url else "other")
        paper_licences[paper] = licence if licence != "other" else f"other:{licence_url}"
        add_text(f"{paper}/abstract", split_long(line), "CC0-1.0", ABS.format(id=aid, version=version))
        titles[paper] = title
        if held_out(paper):
            held.append(paper)
        if not FULL_OK.match(licence):
            full_state[paper] = f"not taken: the paper's licence is {paper_licences[paper]}"
        elif args.abstracts_only:
            full_state[paper] = "not asked for (--abstracts-only)"
        else:
            url = HTML.format(id=aid, version=version)
            page, status, asked = fetch(url, os.path.join(raw_dir, f"html-{aid}v{version}.html"), args.offline)
            requests += asked
            lines = article_lines(page, dropped) if status == 200 else []
            if status == 404:
                full_state[paper] = "not taken: arXiv serves no HTML rendition of this version"
            elif len(lines) < 5:
                full_state[paper] = f"not taken: the rendition gives {len(lines)} lines"
            else:
                add_text(f"{paper}/full", lines, licence, url)
                full_state[paper] = f"taken: {len(lines)} lines under {licence}"
        if n % 25 == 0:
            print(f"{n} of {len(ids)} papers, {requests} requests", file=sys.stderr, flush=True)

    texts.sort()
    manifest = ["om-papers 1"]
    manifest += [f"text {i} {d} {b} {l} {lic} {u}" for i, d, b, l, lic, u in texts]
    manifest += [f"title {p} {titles[p]}" for p in sorted(titles)]
    manifest += [f"held-out {p}" for p in sorted(held)]
    manifest_bytes = ("\n".join(manifest) + "\n").encode()
    with open(os.path.join(args.out, "manifest.txt"), "wb") as f:
        f.write(manifest_bytes)

    tally = {}
    for lic in paper_licences.values():
        tally[lic.split(":")[0]] = tally.get(lic.split(":")[0], 0) + 1
    full = sum(1 for i, *_ in texts if i.endswith("/full"))
    report = [
        "om-papers-build 1",
        f"frontier sha256 {hashlib.sha256(open(args.frontier, 'rb').read()).hexdigest()}",
        f"ids cited {cited}",
        f"ids taken {len(ids)}" + (f" (--limit {args.limit})" if args.limit else ""),
        f"papers {len(titles)}",
        f"refused {len(refused)}",
        f"abstracts {len(titles)}",
        f"full texts {full}",
        f"held out {len(held)}",
        f"control characters dropped {dropped[0]}",
        f"requests sent in this run {requests}",
        f"manifest sha256 {hashlib.sha256(manifest_bytes).hexdigest()}",
    ]
    report += [f"licence {k} {v}" for k, v in sorted(tally.items())]
    states = {}
    for s in full_state.values():
        key = "taken" if s.startswith("taken") else "not taken: the paper's licence" if "licence is" in s else s
        states[key] = states.get(key, 0) + 1
    report += [f"full-text {k}: {v}" for k, v in sorted(states.items())]
    report += [f"refused {aid}: {why}" for aid, why in refused]
    report += [f"paper {p} licence {paper_licences[p]} full {full_state[p]}" for p in sorted(paper_licences)]
    with open(os.path.join(args.out, "BUILD.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print("\n".join(report[:12 + len(tally) + len(states)]))

    if args.pins:
        want = open(args.pins, "rb").read()
        if want != manifest_bytes:
            a, b = want.decode().split("\n"), manifest_bytes.decode().split("\n")
            n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            fail(f"the build is not the pinned manifest: line {n + 1} differs\n  pinned: {a[n] if n < len(a) else '(end)'}\n"
                 f"  built:  {b[n] if n < len(b) else '(end)'}")
        print("the build is the pinned manifest")


if __name__ == "__main__":
    main()
