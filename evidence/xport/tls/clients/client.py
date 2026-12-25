"""One streamed request with Python's own http.client (packet XPORT-3, called
by ../interop.sh). Provenance: written in this repository (2026-12-25)."""
import http.client
import ssl
import sys
from urllib.parse import urlsplit

root, url, body = sys.argv[1:]
at = urlsplit(url)
conn = http.client.HTTPSConnection(at.hostname, at.port, context=ssl.create_default_context(cafile=root))
conn.request("POST", at.path, body, {"content-type": "application/json"})
speaks = conn.sock.version()
resp = conn.getresponse()
names = [line[7:].strip().decode() for line in resp if line.startswith(b"event: ")]
print(resp.status, f"HTTP/{resp.version / 10}", speaks, len(names), "events, last:", names[-1])
