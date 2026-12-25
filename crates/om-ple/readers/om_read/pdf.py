"""PDF reader: text layer by line with page and box; pages without a text
layer are reported, rendered to PNG for reading as images, never returned as
empty. Uses PyMuPDF.

Provenance: written in this repository (PLE readers, 2026-12-25).
"""

from __future__ import annotations

from pathlib import Path

import pymupdf

from .facts import Fact, Reading, Unread, revision_hints

# A page whose text layer holds fewer characters than this, while it carries
# images, is treated as a scan.
MIN_TEXT_CHARS = 20
RENDER_DPI = 150


def read(path: Path, reading: Reading, render_dir: Path | None) -> None:
    doc = pymupdf.open(path)
    if doc.needs_pass:
        reading.unread.append(Unread({"document": True}, "encrypted: needs a password"))
        return
    meta = doc.metadata or {}
    for key in ("title", "subject", "keywords"):
        if meta.get(key):
            reading.add(Fact("header", meta[key], None, {"metadata": key}, meta[key]))
            revision_hints(reading, meta[key], f"metadata {key}")
    revision_hints(reading, path.name, "file name")
    for pno in range(doc.page_count):
        page = doc[pno]
        page_no = pno + 1
        text = page.get_text("text")
        images = page.get_images(full=False)
        if len(text.strip()) < MIN_TEXT_CHARS:
            reason = "no text layer (scanned or drawn page)" if images or page.get_drawings() else "blank page"
            rendered = None
            if render_dir is not None and reason != "blank page":
                render_dir.mkdir(parents=True, exist_ok=True)
                out = render_dir / f"{path.stem}.p{page_no:04d}.png"
                page.get_pixmap(dpi=RENDER_DPI).save(out)
                rendered = str(out)
            reading.unread.append(Unread({"page": page_no}, reason, rendered))
            continue
        if page_no <= 2:
            revision_hints(reading, text, f"page {page_no}")
        data = page.get_text("dict")
        line_no = 0
        for block in data["blocks"]:
            if block.get("type") != 0:
                continue
            for line in block["lines"]:
                line_text = "".join(span["text"] for span in line["spans"])
                if not line_text.strip():
                    continue
                line_no += 1
                place = {"page": page_no, "line": line_no, "bbox": [round(v, 1) for v in line["bbox"]]}
                reading.line(line_text, place)
        # Mixed pages: text present but images that may carry more (a scanned
        # table pasted into a typed page). Reported so the image is read too.
        if images and render_dir is not None:
            for i, img in enumerate(images, 1):
                reading.unread.append(Unread({"page": page_no, "image": i},
                                             "embedded image on a page with text: content not read as text"))
