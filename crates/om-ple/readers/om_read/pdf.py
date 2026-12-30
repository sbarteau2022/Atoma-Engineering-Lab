"""PDF reader: text layer by line with page and box; pages without a text
layer are reported, rendered to PNG for reading as images, never returned as
empty. Uses PDFium through pypdfium2 (BSD-3-Clause / Apache-2.0), so nothing
the entry ships is under the AGPL.

Provenance: written in this repository (PLE readers, 2026-12-25).
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import pypdfium2
import pypdfium2.raw as pdfium

from .facts import Fact, Reading, Unread, revision_hints

# A page whose text layer holds fewer characters than this, while something is
# drawn on it, is treated as a scan: shown as a picture, its few words read.
MIN_TEXT_CHARS = 20
RENDER_DPI = 150


# PDFium gives places on a page in whole device units: this many to a point.
UNITS = 100


def lines_of(page) -> list[tuple[str, list[float]]]:
    """The page's lines in PDFium's reading order, each with its box in points
    from the top left corner of the page as it is shown."""
    textpage = page.get_textpage()
    width, height = page.get_size()
    size = (round(width * UNITS), round(height * UNITS))
    x, y = ctypes.c_int(), ctypes.c_int()
    lines, codes, corners = [], [], []

    def end() -> None:
        # Two halves of a UTF-16 pair stand in two places.
        text = "".join(map(chr, codes)).encode("utf-16", "surrogatepass").decode("utf-16", "replace")
        if text.strip():
            xs, ys = [c[0] for c in corners], [c[1] for c in corners]
            box = [min(xs), min(ys), max(xs), max(ys)] if corners else [0, 0, 0, 0]
            lines.append((text.rstrip(), [round(v / UNITS, 1) for v in box]))
        codes.clear()
        corners.clear()

    for i in range(textpage.count_chars()):
        code = pdfium.FPDFText_GetUnicode(textpage, i)
        if code in (0x0A, 0x0D):
            end()
            continue
        # PDFium marks a hyphen at the end of a line with one of these.
        codes.append(0x2D if code in (0x02, 0xFFFE) else code)
        if chr(code).isspace():
            continue
        left, bottom, right, top = textpage.get_charbox(i)
        for px, py in ((left, bottom), (right, top)):
            pdfium.FPDF_PageToDevice(page, 0, 0, *size, 0, px, py, x, y)
            corners.append((x.value, y.value))
    end()
    return lines


def read(path: Path, reading: Reading, render_dir: Path | None) -> None:
    try:
        doc = pypdfium2.PdfDocument(path)
    except pypdfium2.PdfiumError as error:
        if error.err_code != pdfium.FPDF_ERR_PASSWORD:
            raise
        reading.unread.append(Unread({"document": True}, "encrypted: needs a password"))
        return
    try:
        _read_pages(path, reading, render_dir, doc)
    finally:
        doc.close()


def _read_pages(path, reading, render_dir, doc):
    # Without this the values of a filled form are missing from a picture.
    doc.init_forms()
    for key in ("title", "subject", "keywords"):
        value = doc.get_metadata_value(key.title())
        if value:
            reading.add(Fact("header", value, None, {"metadata": key}, value))
            revision_hints(reading, value, f"metadata {key}")
    revision_hints(reading, path.name, "file name")
    for page_no, page in enumerate(doc, 1):
        lines = lines_of(page)
        kinds = [o.type for o in page.get_objects()]
        images = kinds.count(pdfium.FPDF_PAGEOBJ_IMAGE)
        # What a form holds is counted by itself.
        drawn = set(kinds) - {pdfium.FPDF_PAGEOBJ_TEXT, pdfium.FPDF_PAGEOBJ_FORM}
        scan = bool(drawn) and sum(len(text) for text, _ in lines) < MIN_TEXT_CHARS
        if scan or not lines:
            reason = "no text layer (scanned or drawn page)" if scan else "blank page"
            rendered = None
            if render_dir is not None and scan:
                render_dir.mkdir(parents=True, exist_ok=True)
                out = render_dir / f"{path.stem}.p{page_no:04d}.png"
                page.render(scale=RENDER_DPI / 72).to_pil().save(out)
                rendered = str(out)
            reading.unread.append(Unread({"page": page_no}, reason, rendered))
        if page_no <= 2:
            revision_hints(reading, "\n".join(text for text, _ in lines), f"page {page_no}")
        for line_no, (text, box) in enumerate(lines, 1):
            reading.line(text, {"page": page_no, "line": line_no, "bbox": box})
        # Mixed pages: text present but images that may carry more (a scanned
        # table pasted into a typed page). Reported so the image is read too.
        if render_dir is not None and not scan:
            for i in range(1, images + 1):
                reading.unread.append(Unread({"page": page_no, "image": i},
                                             "embedded image on a page with text: content not read as text"))
        page.close()
