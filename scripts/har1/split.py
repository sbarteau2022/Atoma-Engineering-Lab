"""The task split of PR-HAR-1 Amendment 1 (revision 2), section "Split".

Provenance: written in this repository (2026-12-20) for the shared PR-HAR-1
adapter. No source is carried.

Bucket = the first 8 bytes of SHA-256("PR-HAR-1|" + task id), read big-endian,
mod 10. Bucket 0 is PILOT, 1 to 2 DEV, 3 to 9 HELD-OUT. The salt of a re-cut
HELD-OUT ("PR-HAR-1|v2|") is accepted only when named, never by default.

Standard library only.
"""
import hashlib

SALT = "PR-HAR-1|"
SALT_V2 = "PR-HAR-1|v2|"
SALTS = (SALT, SALT_V2)


def bucket(task_id: str, salt: str = SALT) -> int:
    if salt not in SALTS:
        raise ValueError(f"unknown split salt {salt!r}; the amendment names {SALTS!r}")
    if not isinstance(task_id, str) or not task_id:
        raise ValueError(f"a task id must be a non-empty string, not {task_id!r}")
    digest = hashlib.sha256((salt + task_id).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % 10


def pool(b: int) -> str:
    if b == 0:
        return "PILOT"
    if b in (1, 2):
        return "DEV"
    if 3 <= b <= 9:
        return "HELD-OUT"
    raise ValueError(f"bucket {b} is not 0 to 9")
