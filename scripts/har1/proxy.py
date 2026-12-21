"""The counting relay between an arm and its endpoint: loopback in front,
the endpoint behind; it is outside every arm.

Provenance: written in this repository (2026-12-20) for the shared PR-HAR-1
adapter. No source is carried.

It forwards each HTTP request to the endpoint unchanged (body bytes, method,
path, with the endpoint URL's own path put in front, headers but the hop-by-hop ones) and the answer back unchanged, and
logs each exchange (adapter_log format, kind `exchange`): the request and
response bodies with their lengths and SHA-256, the status, the endpoint's
own token counts (`usage.prompt_tokens`, `usage.completion_tokens` of a JSON
answer; absent when the answer has none), whether the reply holds tool calls,
and the user turn the session was in (the number of turn ends in the tool
server's log when the request arrived, plus one). Headers are neither logged
nor changed: a credential the arm sends passes through and is never written.

The suite's per-turn step limit (bfcl_eval.constants.default_prompts
MAXIMUM_STEP_LIMIT, read at pin; base_handler.inference_multi_turn_FC
force-quits a turn once more than that many replies holding calls were made in
it, after executing the last one's calls) is enforced here: when a request
arrives in a turn that already had step_limit + 1 replies with calls, it is
not forwarded; it is answered 503 with a body naming the limit, and the
session is marked as ended on the step limit (`step_limit_hit`).

An arm that stops waiting (its own wall or call limit) closes its connection
while the endpoint is still answering. The answer then reaches this relay and
no one else. Each forwarded exchange therefore says whether its answer was
handed to the arm (`delivered` 1 or 0): 0 when the arm's side of the
connection was already closed when the answer arrived. Such an answer is
logged (the endpoint spent its tokens), is not written back, and does not
count as a reply of the turn for the step limit, since the arm never saw it.
The check sees a closed connection, not a client that stopped reading and
kept the socket open.

Standard library only.
"""
import http.client
import http.server
import json
import select
import socket
import threading
import urllib.parse

import adapter_log

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "host", "content-length"}


class Relay:
    def __init__(self, upstream, log_path, turn_log_path, step_limit, timeout=600.0):
        u = urllib.parse.urlsplit(upstream)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError(f"the endpoint {upstream!r} is not an http(s) URL")
        self.scheme, self.host, self.port = u.scheme, u.hostname, u.port
        self.base = u.path.rstrip("/")
        self.log = adapter_log.Writer(log_path)
        self.turn_log_path = turn_log_path
        self.step_limit = step_limit
        self.timeout = timeout
        self.lock = threading.Lock()
        self.steps = {}  # turn -> replies with calls
        self.step_limit_hit = False
        self.exchanges = 0
        relay = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _any(self):
                relay.handle(self)

            do_GET = do_POST = _any

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.log.close()

    def _turn(self):
        if not self.turn_log_path:
            return 1
        try:
            events = adapter_log.read(self.turn_log_path)
        except (OSError, adapter_log.LogError):
            return 1
        return 1 + sum(1 for e in events if e["kind"] == "turn_end")

    def handle(self, h):
        n = int(h.headers.get("Content-Length") or 0)
        body = h.rfile.read(n) if n else b""
        with self.lock:
            turn = self._turn()
            if self.steps.get(turn, 0) > self.step_limit:
                self.step_limit_hit = True
                msg = (f"the suite's step limit: turn {turn} already had {self.steps[turn]} replies "
                       f"with tool calls (limit {self.step_limit})").encode()
                self._answer(h, 503, "text/plain", msg)
                self.exchanges += 1
                self.log.event("exchange", [("turn", turn), ("method", h.command), ("status", 503),
                                            ("forwarded", 0), ("tool_calls", 0)],
                               [("request", body), ("response", msg)])
                return
        headers = {k: v for k, v in h.headers.items() if k.lower() not in HOP}
        cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        conn = cls(self.host, self.port, timeout=self.timeout)
        try:
            conn.request(h.command, self.base + h.path, body=body if h.command != "GET" else None,
                         headers=headers)
            r = conn.getresponse()
            data = r.read()
            status, ctype = r.status, r.getheader("Content-Type") or "application/octet-stream"
        except OSError as e:
            data = f"the relay could not reach the endpoint: {e}".encode()
            status, ctype = 502, "text/plain"
        finally:
            conn.close()
        usage, calls = _read_answer(data, ctype)
        delivered = not _client_gone(h.connection)
        with self.lock:
            if calls and delivered:
                self.steps[turn] = self.steps.get(turn, 0) + 1
            self.exchanges += 1
            fields = [("turn", turn), ("method", h.command), ("status", status), ("forwarded", 1),
                      ("delivered", int(delivered)), ("tool_calls", len(calls))]
            if usage is not None:
                fields += [("prompt_tokens", usage[0]), ("completion_tokens", usage[1])]
            finish = _finish_reason(data, ctype)
            if finish is not None:
                fields.append(("finish_reason", finish))
            payloads = [("request", body), ("response", data)]
            if calls:
                payloads.append(("calls", json.dumps(calls, sort_keys=True).encode()))
            self.log.event("exchange", fields, payloads)
        if delivered:
            self._answer(h, status, ctype, data)
        else:
            h.close_connection = True

    @staticmethod
    def _answer(h, status, ctype, data):
        h.send_response(status)
        h.send_header("Content-Type", ctype)
        h.send_header("Content-Length", str(len(data)))
        h.end_headers()
        h.wfile.write(data)


def _client_gone(conn):
    """True when the client's side of `conn` is closed: the socket is
    readable and a read gives end of stream (or a reset). A client that is
    waiting for its answer has sent nothing more, so its socket is not
    readable; one that sent a further request has bytes there, not the end."""
    try:
        readable, _, _ = select.select([conn], [], [], 0)
        if not readable:
            return False
        return conn.recv(1, socket.MSG_PEEK) == b""
    except (OSError, ValueError):
        return True


FINISH_REASONS = ("stop", "length", "tool_calls", "content_filter", "function_call")


def _finish_reason(data, ctype):
    """choices[0].finish_reason of a chat-completions answer when it is one
    of the protocol's own words (FINISH_REASONS), else None: the log line
    carries the endpoint's word, never free text. "length" is a reply cut at
    the output cap."""
    if "json" not in (ctype or ""):
        return None
    try:
        reason = json.loads(data)["choices"][0]["finish_reason"]
    except (ValueError, KeyError, IndexError, TypeError):
        return None
    return reason if isinstance(reason, str) and reason in FINISH_REASONS else None


def _read_answer(data, ctype):
    """(usage, calls) of a chat-completions answer: usage as (prompt,
    completion) integers when both are present, calls as [name, arguments
    text] of choices[0].message.tool_calls. A body that is not that shape
    gives (None, [])."""
    if "json" not in (ctype or ""):
        return None, []
    try:
        doc = json.loads(data)
    except ValueError:
        return None, []
    usage = None
    u = doc.get("usage") if isinstance(doc, dict) else None
    if isinstance(u, dict) and isinstance(u.get("prompt_tokens"), int) and isinstance(u.get("completion_tokens"), int):
        usage = (u["prompt_tokens"], u["completion_tokens"])
    calls = []
    try:
        tc = doc["choices"][0]["message"].get("tool_calls") or []
        for c in tc:
            calls.append([c["function"]["name"], c["function"]["arguments"]])
    except (KeyError, IndexError, TypeError, AttributeError):
        calls = []
    return usage, calls
