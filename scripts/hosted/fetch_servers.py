#!/usr/bin/env python3
"""Fetch the two server binaries the om-hosted live tests run against.

Usage: python3 -I -B scripts/hosted/fetch_servers.py OUT_DIR

Pulls each image from the Docker Hub registry by its pinned linux/amd64
manifest digest (no tag is trusted), checks the manifest bytes and every layer
against their sha256 digests, reads one file out of the layers (members are
read by name, nothing is extracted), and checks that file against its pinned
SHA-256. Writes OUT_DIR/<name>/<binary> and prints the path. Any mismatch
stops with the expected and found digests; nothing is written for that server.

The binaries are not built here and nothing in the workspace links them: they
are peers the live tests start on loopback (crates/om-hosted/tests/live.rs).
GitHub release downloads were refused from the machine these pins were taken
on (2026-12-20), so the registry is the source. The Qdrant binary links
libunwind dynamically (libunwind8 on Debian/Ubuntu).

Provenance: written in this repository (2026-12-20) for the live proof of the
hosted library client and the telemetry export.
"""
import hashlib, json, os, sys, tarfile, tempfile, urllib.request

REGISTRY = "https://registry-1.docker.io/v2"
SERVERS = [
    {
        "name": "qdrant-v1.20.4",
        "repo": "qdrant/qdrant",
        "manifest": "sha256:4868e8a12c0bd99dff4bf3f532ae52b5137f9a905901f50b5de15b3b9c8cfa82",
        "member": "qdrant/qdrant",
        "binary": "qdrant",
        "sha256": "e25cd1b731aecff853b729abfc5e50041f6a39a7193a13dd6af4315a9278d64a",
    },
    {
        "name": "otelcol-v0.167.0",
        "repo": "otel/opentelemetry-collector",
        "manifest": "sha256:1f521278916286b9e59d77fcdee568f8b6496a2815cb91c59bebb3adea61d2f1",
        "member": "otelcol",
        "binary": "otelcol",
        "sha256": "dff957fc7b30ba9dbd778cb2703338c8fdf002b31b07d5b4b5fdc5b79f99d449",
    },
]
ACCEPT = ",".join([
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
])


def get(url, headers):
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=600)


def token(repo):
    url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"
    with get(url, {}) as r:
        return json.load(r)["token"]


def fetch(s, out):
    h = {"Authorization": "Bearer " + token(s["repo"]), "Accept": ACCEPT}
    with get(f"{REGISTRY}/{s['repo']}/manifests/{s['manifest']}", h) as r:
        raw = r.read()
    found = "sha256:" + hashlib.sha256(raw).hexdigest()
    if found != s["manifest"]:
        sys.exit(f"{s['name']}: manifest digest mismatch (expected={s['manifest']}, found={found})")
    layers = json.loads(raw)["layers"]
    with tempfile.TemporaryDirectory() as tmp:
        for i, layer in enumerate(layers):
            path = os.path.join(tmp, f"layer{i}")
            d = hashlib.sha256()
            with get(f"{REGISTRY}/{s['repo']}/blobs/{layer['digest']}", h) as r, open(path, "wb") as f:
                while chunk := r.read(1 << 20):
                    d.update(chunk)
                    f.write(chunk)
            if "sha256:" + d.hexdigest() != layer["digest"]:
                sys.exit(f"{s['name']}: layer {i} digest mismatch (expected={layer['digest']})")
        data = None
        for i in range(len(layers)):  # the last layer that holds the member wins
            with tarfile.open(os.path.join(tmp, f"layer{i}")) as t:
                for m in t.getmembers():
                    if m.isfile() and m.name.lstrip("./") == s["member"]:
                        data = t.extractfile(m).read()
        if data is None:
            sys.exit(f"{s['name']}: no file {s['member']} in the image's layers")
    found = hashlib.sha256(data).hexdigest()
    if found != s["sha256"]:
        sys.exit(f"{s['name']}: binary SHA-256 mismatch (expected={s['sha256']}, found={found})")
    dest_dir = os.path.join(out, s["name"])
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, s["binary"])
    with open(dest, "wb") as f:
        f.write(data)
    os.chmod(dest, 0o755)
    print(f"{s['name']}: {dest} sha256={found}")
    return dest


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__.splitlines()[2])
    out = os.path.abspath(sys.argv[1])
    for s in SERVERS:
        dest = os.path.join(out, s["name"], s["binary"])
        if os.path.isfile(dest):
            with open(dest, "rb") as f:
                if hashlib.sha256(f.read()).hexdigest() == s["sha256"]:
                    print(f"{s['name']}: {dest} sha256={s['sha256']} (already here)")
                    continue
        fetch(s, out)


if __name__ == "__main__":
    main()
