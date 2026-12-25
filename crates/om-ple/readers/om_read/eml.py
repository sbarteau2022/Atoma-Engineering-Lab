"""EML reader: sender, recipients, date and subject as facts; the plain-text
body line by line; attachments listed by name, type and size, and saved to
the render folder so their own reader can open them.

Provenance: written in this repository (PLE readers, 2026-12-25).
"""

from __future__ import annotations

import email
import email.policy
import re
from pathlib import Path

from .facts import Fact, Reading, Unread, revision_hints

_TAGS = re.compile(r"<[^>]+>")


def read(path: Path, reading: Reading, render_dir: Path | None) -> None:
    msg = email.message_from_bytes(path.read_bytes(), policy=email.policy.default)
    for h in ("From", "To", "Cc", "Date", "Subject", "Message-ID", "In-Reply-To"):
        v = msg.get(h)
        if v:
            reading.add(Fact("header", str(v), None, {"header": h}, f"{h}: {v}"))
    revision_hints(reading, str(msg.get("Subject", "")), "subject")
    body = msg.get_body(preferencelist=("plain", "html"))
    if body is None:
        reading.unread.append(Unread({"part": "body"}, "no text body"))
    else:
        text = body.get_content()
        if body.get_content_type() == "text/html":
            text = _TAGS.sub(" ", text)
            reading.unread.append(Unread({"part": "body"}, "HTML body: tags removed, layout lost"))
        for i, line in enumerate(text.splitlines(), 1):
            if line.strip() and not line.lstrip().startswith(">"):
                reading.line(line, {"body_line": i})
    n = 0
    for part in msg.iter_attachments():
        n += 1
        name = part.get_filename() or f"attachment-{n}"
        data = part.get_payload(decode=True) or b""
        place = {"attachment": n}
        extra = {"content_type": part.get_content_type(), "bytes": len(data)}
        if render_dir is not None:
            render_dir.mkdir(parents=True, exist_ok=True)
            out = render_dir / f"{path.stem}.att{n}.{Path(name).name}"
            out.write_bytes(data)
            extra["saved"] = str(out)
        reading.add(Fact("attachment", name, None, place, name, extra=extra))
        reading.unread.append(Unread(place, f"attachment {name}: read it with its own reader"))
