"""List a safetensors file's tensors from its header alone.

Provenance: ours (2026-12-16). Consumer: README.md beside this file.
Usage: python3 -I tensors.py <file.safetensors>
"""
import collections
import json
import struct
import sys

with open(sys.argv[1], "rb") as f:
    size = struct.unpack("<Q", f.read(8))[0]
    if size > 100 << 20:
        sys.exit(f"refused: a header of {size} bytes")
    header = json.loads(f.read(size))
header.pop("__metadata__", None)
groups = collections.defaultdict(list)
for name, t in header.items():
    top = name.split(".")[0]
    groups[top if top != "model" else ".".join(name.split(".")[:2])].append((name, t))
for group, items in sorted(groups.items()):
    size = sum(t["data_offsets"][1] - t["data_offsets"][0] for _, t in items)
    kinds = dict(collections.Counter(t["dtype"] for _, t in items))
    print(f"group {group} tensors {len(items)} bytes {size} dtypes {kinds}")
for name, t in sorted(groups.get("mtp", [])):
    print(name, t["dtype"], "x".join(map(str, t["shape"])))
print("mtp tensors", len(groups.get("mtp", [])), "of", len(header))
