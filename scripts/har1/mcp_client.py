"""A scripted MCP stdio client that speaks exactly the subset of
`crates/om-harness-mcp` (stdio.rs, rpc.rs), for the adapter's gates and
tests, where no model is in the loop.

Provenance: written in this repository (2026-12-20) for the shared PR-HAR-1
adapter, after stdio.rs and rpc.rs; no code is carried. What it does as the
Rust client does:

- spawns the program with a cleared environment (only what it is given), in
  a given working directory, stdin/stdout/stderr piped;
- sends `initialize` with protocolVersion 2025-11-25, capabilities {},
  clientInfo {name, version}, built in the same member order as rpc.rs;
  accepts only 2025-11-25 or 2025-06-18 back, requires a `tools` capability
  object and a serverInfo with non-empty name and version of at most 256
  bytes; then sends `notifications/initialized`;
- `tools/list`, following nextCursor (at most 16 pages, a repeated cursor
  refused); every tool needs a name of 1 to 128 of A-Z a-z 0-9 _ - . and an
  inputSchema object, listed once;
- `tools/call` with arguments in canonical compact form (mcp_json.dumps),
  ids counting from 1; a result must be an object with a `content` array and
  an optional boolean `isError`;
- every line it reads must be one JSON-RPC 2.0 object with only the members
  jsonrpc, id, method, params, result, error, as rpc.rs classify() demands;
  a response to an id that is not outstanding, a second response, a request
  from the server, `notifications/tools/list_changed`, or more than 64
  notifications in one wait end the session with an error naming the line.

Standard library only.
"""
import os
import re
import subprocess
import threading

import mcp_json

PROTOCOL_REQUESTED = "2025-11-25"
PROTOCOL_ACCEPTED = ("2025-11-25", "2025-06-18")
CLIENT_NAME = "om-harness-mcp"
_NAME = re.compile(r"^[A-Za-z0-9_.\-]{1,128}$")
_MEMBERS = {"jsonrpc", "id", "method", "params", "result", "error"}


class McpError(Exception):
    pass


def _string(s):
    out = []
    mcp_json._string(s, out)
    return "".join(out).encode("utf-8")


class Client:
    def __init__(self, argv, env, cwd, timeout=60.0, client_version="0.0.0"):
        self.proc = subprocess.Popen(
            argv, env=dict(env), cwd=cwd, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self.timeout = timeout
        self.next_id = 1
        self.lines = 0
        self.sent = []      # bytes of every line sent
        self.received = []  # (line bytes, result-or-error value bytes)
        self._stderr = []
        t = threading.Thread(target=self._drain, daemon=True)
        t.start()
        self.tools = []
        self._handshake(client_version)

    def _drain(self):
        for chunk in iter(lambda: self.proc.stderr.read(4096), b""):
            self._stderr.append(chunk)

    def stderr(self):
        return b"".join(self._stderr)

    def _send(self, line):
        self.sent.append(line)
        try:
            self.proc.stdin.write(line)
            self.proc.stdin.flush()
        except BrokenPipeError:
            raise McpError(f"the server's input is closed (stderr={self.stderr()[-400:]!r})")

    def _request(self, method, params_bytes):
        rid = self.next_id
        self.next_id += 1
        line = b'{"jsonrpc":"2.0","id":' + str(rid).encode() + b',"method":' + _string(method)
        if params_bytes:
            line += b',"params":' + params_bytes
        line += b"}\n"
        self._send(line)
        return self._await(rid)

    def _await(self, rid):
        notes = 0
        while True:
            raw = self.proc.stdout.readline()
            if not raw:
                raise McpError(f"the server closed its output before it answered id {rid} "
                               f"(stderr={self.stderr()[-600:]!r})")
            if not raw.endswith(b"\n"):
                raise McpError("the server's last line has no line feed")
            self.lines += 1
            line = raw[:-1]
            try:
                msg = mcp_json.loads(line)
            except (ValueError, UnicodeDecodeError) as e:
                raise McpError(f"line {self.lines} is not JSON: {e}")
            if not isinstance(msg, dict):
                raise McpError(f"line {self.lines} is not a JSON object")
            for k in msg:
                if k not in _MEMBERS:
                    raise McpError(f"line {self.lines}: an unknown member {k!r}")
            if msg.get("jsonrpc") != "2.0":
                raise McpError(f"line {self.lines}: jsonrpc is not \"2.0\"")
            if "method" in msg:
                if "result" in msg or "error" in msg:
                    raise McpError(f"line {self.lines}: a message with a method also has a result or an error")
                if "id" in msg:
                    raise McpError(f"line {self.lines}: the server sent a request of its own")
                if msg["method"] == "notifications/tools/list_changed":
                    raise McpError(f"line {self.lines}: the server's tool list changed")
                notes += 1
                if notes > 64:
                    raise McpError(f"line {self.lines}: too many notifications")
                continue
            if "params" in msg:
                raise McpError(f"line {self.lines}: a response has params")
            got = msg.get("id")
            if not isinstance(got, mcp_json.Num) or not isinstance(got.value(), int):
                raise McpError(f"line {self.lines}: the id is not an integer")
            if ("result" in msg) == ("error" in msg):
                raise McpError(f"line {self.lines}: a response needs exactly one of result and error")
            if got.value() != rid:
                raise McpError(f"line {self.lines}: id {got.text} is not the outstanding request {rid}")
            if "error" in msg:
                err = msg["error"]
                if (not isinstance(err, dict) or set(err) - {"code", "message", "data"}
                        or not isinstance(err.get("code"), mcp_json.Num)
                        or not isinstance(err.get("message"), str)):
                    raise McpError(f"line {self.lines}: the error object is not acceptable")
                self.received.append((line, mcp_json.dumps(err)))
                return True, err
            self.received.append((line, mcp_json.dumps(msg["result"])))
            return False, msg["result"]

    def _handshake(self, client_version):
        params = (b'{"protocolVersion":' + _string(PROTOCOL_REQUESTED)
                  + b',"capabilities":{},"clientInfo":{"name":' + _string(CLIENT_NAME)
                  + b',"version":' + _string(client_version) + b"}}")
        is_err, result = self._request("initialize", params)
        if is_err:
            raise McpError(f"the server answered initialize with an error: {result!r}")
        if not isinstance(result, dict):
            raise McpError("the initialize result is not an object")
        pv = result.get("protocolVersion")
        if pv not in PROTOCOL_ACCEPTED:
            raise McpError(f"the server chose protocol version {pv!r}")
        caps = result.get("capabilities")
        if not isinstance(caps, dict) or not isinstance(caps.get("tools"), dict):
            raise McpError("the server does not declare the tools capability")
        info = result.get("serverInfo")
        for key in ("name", "version"):
            v = info.get(key) if isinstance(info, dict) else None
            if not isinstance(v, str) or not v or len(v.encode()) > 256:
                raise McpError(f"serverInfo.{key} is missing, empty, too long or not a string")
        self.protocol = pv
        self._send(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
        cursor, seen, pages = None, set(), 0
        while True:
            if pages >= 16:
                raise McpError("the server's tool list has too many pages")
            params = b"" if cursor is None else b'{"cursor":' + _string(cursor) + b"}"
            is_err, page = self._request("tools/list", params)
            pages += 1
            if is_err or not isinstance(page, dict) or not isinstance(page.get("tools"), list):
                raise McpError("the tools/list result has no tools array")
            for t in page["tools"]:
                name = t.get("name") if isinstance(t, dict) else None
                if not isinstance(name, str) or not _NAME.match(name):
                    raise McpError(f"a tool has no acceptable name: {name!r}")
                if not isinstance(t.get("inputSchema"), dict):
                    raise McpError(f"the tool {name!r} has no inputSchema object")
                if any(x["name"] == name for x in self.tools):
                    raise McpError(f"the tool {name!r} is listed twice")
                self.tools.append(t)
            if "nextCursor" not in page:
                break
            nc = page["nextCursor"]
            if not isinstance(nc, str) or not nc or nc in seen:
                raise McpError("nextCursor is empty, not a string, or repeats")
            seen.add(nc)
            cursor = nc

    def call(self, name, arguments):
        """Calls a listed tool. Returns (is_error, result_value, args_bytes,
        result_bytes): result_bytes are the exact bytes of the result (or
        error) value as the server wrote it, which is what the Rust client
        hands the harness."""
        if not any(t["name"] == name for t in self.tools):
            raise McpError(f"the tool {name!r} did not appear in tools/list")
        args = mcp_json.dumps(arguments)
        is_err, value = self._request("tools/call", b'{"name":' + _string(name) + b',"arguments":' + args + b"}")
        raw = self.received[-1][1]
        if not is_err:
            if not isinstance(value, dict) or not isinstance(value.get("content"), list):
                raise McpError(f"the result of {name!r} is not a tool result")
            if "isError" in value and not isinstance(value["isError"], bool):
                raise McpError(f"isError of {name!r} is not a boolean")
        return is_err, value, args, raw

    @staticmethod
    def text_of(value):
        parts = value.get("content", []) if isinstance(value, dict) else []
        return "".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("type") == "text")

    def close(self, grace=5.0):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            return self.proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            return None
        finally:
            self.proc.stdout.close()
