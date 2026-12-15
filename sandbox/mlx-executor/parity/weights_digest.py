"""The weights digest of a checkpoint directory, scheme om-weights-digest-v1 (ONE_MIND.md R-012),
for the stand-in dry run of PR-MLX-2 (reference.py mlx2-standin).

Provenance: ours, written by the independent review of the PR-MLX-2 runner (part 6 of
evidence/review/mlx-executor-R15.txt). It follows crates/om-discover/src/digest.rs, the one
definition of the scheme, and is checked against that crate's known value
(test_mlx2_runner.py). Python is the reference only and is outside the model boundary.

Why the stand-in needs it: the verdict of scripts/verify/pr_mlx2.py refuses a judgement whose
weights digest is not the checkpoint's (WEIGHTS_DIGEST). The stand-in states the digest of the
directory it actually loaded, computed here, and never a digest it was told.

The scheme. Every integer is a u64, little-endian.
  SHA-256( "om-weights-digest-v1" 0x00  tensor_count
           for each tensor of all *.safetensors files together, in byte order of name:
             len(name) name  len(dtype) dtype  rank dim[0] .. dim[rank-1]  data_bytes data )
"""
import hashlib
import json
import os
import struct

SCHEME = b"om-weights-digest-v1"
CHUNK = 1 << 20


class Refused(Exception):
    pass


def _u64(n):
    return struct.pack("<Q", n)


def _text(s):
    b = s.encode("utf-8")
    return _u64(len(b)) + b


def weights_digest(directory):
    names = sorted(n for n in os.listdir(directory) if n.endswith(".safetensors"))
    if not names:
        raise Refused("the checkpoint has no weight file, so there are no weights to identify (dir=%s)" % directory)
    tensors = []
    for name in names:
        path = os.path.join(directory, name)
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            raw = f.read(8)
            if len(raw) != 8:
                raise Refused("%s holds no header length" % path)
            (hlen,) = struct.unpack("<Q", raw)
            if 8 + hlen > size:
                raise Refused("%s: the header runs past the file" % path)
            header = json.loads(f.read(hlen).decode("utf-8"))
        for key, t in header.items():
            if key == "__metadata__":
                continue
            begin, end = t["data_offsets"]
            if not (0 <= begin <= end and 8 + hlen + end <= size):
                raise Refused("%s: tensor %s lies outside the file" % (path, key))
            tensors.append((key.encode("utf-8"), key, t["dtype"], list(t["shape"]), path, 8 + hlen + begin, end - begin))
    tensors.sort(key=lambda t: t[0])
    if not tensors:
        raise Refused("the checkpoint's weight files hold no tensor (dir=%s)" % directory)
    for a, b in zip(tensors, tensors[1:]):
        if a[0] == b[0]:
            raise Refused("a tensor name occurs in two weight files (name=%r)" % a[1])
    h = hashlib.sha256()
    h.update(SCHEME + b"\x00")
    h.update(_u64(len(tensors)))
    for _, name, dtype, shape, path, start, nbytes in tensors:
        h.update(_text(name))
        h.update(_text(dtype))
        h.update(_u64(len(shape)))
        for dim in shape:
            h.update(_u64(dim))
        h.update(_u64(nbytes))
        with open(path, "rb") as f:
            f.seek(start)
            left = nbytes
            while left:
                block = f.read(min(left, CHUNK))
                if not block:
                    raise Refused("%s: tensor %s is cut short" % (path, name))
                h.update(block)
                left -= len(block)
    return h.hexdigest()
