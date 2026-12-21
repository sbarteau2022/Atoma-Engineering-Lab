"""The adapter's own log: one line per event, written by one write(2) to a
file opened for appending, then fsync'd, so a reader never sees half an event.

Provenance: written in this repository (2026-12-20) for the shared PR-HAR-1
adapter. No source is carried.

Format (text, no JSON): the first line is `har1-adapter-log v1`. Every other
line is `<seq> <kind>` then fields `key=value`, separated by one space, ended
by a line feed. A value never holds a space: numbers in decimal, digests in
lowercase hex, names as they are (tool and entry names hold no space), and
payloads as `hex:` + lowercase hex of their bytes. Every payload field `p`
comes with `p_len` (bytes) and `p_sha256`. `seq` counts events from 1.

Standard library only.
"""
import hashlib
import os

MAGIC = b"har1-adapter-log v1\n"


def sha(b):
    return hashlib.sha256(b).hexdigest()


class LogError(Exception):
    pass


class Writer:
    def __init__(self, path):
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_EXCL
        self.fd = os.open(path, flags, 0o644)
        self.seq = 0
        os.write(self.fd, MAGIC)
        os.fsync(self.fd)

    def event(self, kind, fields=(), payloads=()):
        """fields: (key, value) with plain values; payloads: (key, bytes)."""
        self.seq += 1
        parts = [str(self.seq), kind]
        for k, v in fields:
            v = str(v)
            if not v or any(c.isspace() for c in v) or "=" in k:
                raise LogError(f"field {k}={v!r} cannot be written on one line")
            parts.append(f"{k}={v}")
        for k, b in payloads:
            parts.append(f"{k}_len={len(b)}")
            parts.append(f"{k}_sha256={sha(b)}")
            parts.append(f"{k}=hex:{b.hex()}")
        line = (" ".join(parts) + "\n").encode("ascii")
        n = os.write(self.fd, line)
        if n != len(line):
            raise LogError(f"short write of event {self.seq} ({n} of {len(line)} bytes)")
        os.fsync(self.fd)

    def close(self):
        os.close(self.fd)


def read(path):
    """Every event as a dict: seq, kind, fields (str), payloads decoded and
    checked against their stated length and digest. Refuses a log that is not
    whole, naming the line."""
    with open(path, "rb") as f:
        data = f.read()
    if not data.startswith(MAGIC):
        raise LogError(f"{path}: not an adapter log (first line)")
    body = data[len(MAGIC):]
    if body and not body.endswith(b"\n"):
        raise LogError(f"{path}: the last event has no line feed (byte {len(data)})")
    events = []
    for n, raw in enumerate(body.split(b"\n")[:-1] if body else [], start=2):
        parts = raw.decode("ascii").split(" ")
        if len(parts) < 2 or not parts[0].isdigit():
            raise LogError(f"{path}: line {n} has no sequence number and kind")
        ev = {"seq": int(parts[0]), "kind": parts[1], "line": n}
        for p in parts[2:]:
            k, sep, v = p.partition("=")
            if not sep:
                raise LogError(f"{path}: line {n}: field {p!r} has no '='")
            if v.startswith("hex:"):
                ev[k] = bytes.fromhex(v[4:])
            else:
                ev[k] = v
        for k in [k for k, v in ev.items() if isinstance(v, bytes)]:
            if int(ev.get(k + "_len", -1)) != len(ev[k]) or ev.get(k + "_sha256") != sha(ev[k]):
                raise LogError(f"{path}: line {n}: payload {k} does not match its length or digest")
        if ev["seq"] != len(events) + 1:
            raise LogError(f"{path}: line {n}: sequence {ev['seq']} after {len(events)}")
        events.append(ev)
    return events
