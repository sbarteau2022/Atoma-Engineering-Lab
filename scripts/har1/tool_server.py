"""A stdio MCP server for ONE entry of the pinned suite: the entry's simulated
backends, its functions as tools, and the turn source of the adapter.

Provenance: written in this repository (2026-12-20) for the shared PR-HAR-1
adapter (Amendment 1, revision 2, "The adapter"). No code of the suite is
carried; its backends, loader, decoder and executor are called in the suite.

Usage (under the suite's interpreter, see README.md):

    python -I -B tool_server.py --suite DIR --entry ID --log PATH --scratch DIR

What it speaks is exactly the MCP subset of `crates/om-harness-mcp`
(stdio.rs, rpc.rs): one JSON-RPC 2.0 object per line on stdin and stdout, no
batches; `initialize` (it answers protocol revision 2025-11-25, the one that
client asks for, with the `tools` capability and a serverInfo), the
`notifications/initialized` notification, `tools/list` (one page, no cursor)
and `tools/call`. Every tool result is `{"content":[{"type":"text","text":T}],
"isError":false}` or, for set S, `{"content":[],"isError":false}`. It sends no
notification and no request of its own. Nothing but protocol is written to
stdout: the real stdout is kept for the protocol and Python's sys.stdout is
pointed at stderr before the suite is imported (the suite's code prints).

Tools: every function of the entry (convert.declarations), plus the turns
tool `adapter_next_turn` (convert.TURNS_TOOL), which the harness calls at the
end of each turn with {"index": N, "reply": TEXT}, N from 2, and which answers
`om-loop turn v1\\n` + the text of user turn N, or `om-loop turns end v1\\n`
when no turn is left. An index other than the next one is a JSON-RPC error.

A call of a set M function is executed as the suite's function-calling runner
executes it: the arguments text is decoded by the suite
(convert_to_function_call) and run by execute_multi_turn_func_call against the
entry's backends, built from `initial_config` by the suite on first use; the
result string the suite returns is the text, byte for byte. Set S has no
backend in the suite (its runner never executes a call): a call is logged and
answered with no content.

The log (adapter_log.py) gets one event per call, result, turn end, state and
protocol error, each with byte lengths and SHA-256 of every payload.
"""
import argparse
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import adapter_log  # noqa: E402
import mcp_json  # noqa: E402

PROTOCOL = "2025-11-25"
SERVER_NAME = "har1-bfcl-adapter"
SERVER_VERSION = "1"
TURN_HEAD = "om-loop turn v1\n"
TURNS_END = "om-loop turns end v1\n"


class Server:
    def __init__(self, args, out):
        import convert
        import suite_env

        self.convert, self.suite = convert, suite_env
        self.out = out
        self.log = adapter_log.Writer(args.log)
        suite_env.load(args.suite, args.scratch)
        self.entry_id = args.entry
        self.category = suite_env.category_of(args.entry)
        # multi_turn_miss_func is served (its held-out functions are listed;
        # om-loop offers each from its turn by --mcp-tool-from-turn), but it
        # is out of set M: the manifest removes it and `run` refuses it.
        self.entry = suite_env.entry(args.entry)
        self.multi = self.category in suite_env.MULTI_TURN_SETS + suite_env.EXCLUDED_SETS
        self.turns = convert.turn_texts(self.entry)
        tools, refusals, notes = convert.declarations(self.entry)
        if refusals:
            raise suite_env.SuiteError(f"entry {args.entry!r}: " + "; ".join(refusals))
        self.functions = {t["name"]: t for t in tools}
        self.tools = tools + [convert.turns_tool_declaration()]
        self.turn = 1
        self.done = False
        self.instances = None
        if self.multi:
            # Build the backends now, from initial_config, as the runner does
            # before its first query (execute with no call).
            _, self.instances = suite_env.execute(self.entry_id, [])
        self.log.event(
            "open",
            [
                ("entry", self.entry_id),
                ("category", self.category),
                ("turns", len(self.turns)),
                ("tools", len(tools)),
                ("suite", suite_env.SUITE_VERSION),
                ("notes", ",".join(notes) or "none"),
            ],
            [("server", _file_bytes(__file__))],
        )
        if self.multi:
            self._state()

    # -- protocol ---------------------------------------------------------
    def send(self, obj):
        self.out.write(mcp_json.dumps(obj) + b"\n")
        self.out.flush()

    def reply(self, rid, result):
        self.send({"jsonrpc": "2.0", "id": rid, "result": result})

    def error(self, rid, code, message):
        self.log.event("rpc_error", [("id", rid if rid is not None else "none"), ("code", code)],
                       [("message", message.encode("utf-8"))])
        self.send({"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}})

    def handle(self, line):
        try:
            msg = mcp_json.loads(line)
        except (ValueError, UnicodeDecodeError) as e:
            self.error(None, -32700, f"not JSON: {e}")
            return
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            self.error(None, -32600, "not a JSON-RPC 2.0 object")
            return
        method = msg.get("method")
        rid = mcp_json.plain(msg.get("id")) if "id" in msg else None
        if "id" not in msg:
            if method == "notifications/initialized":
                self.log.event("initialized")
            else:
                self.log.event("notification", [("method", method or "none")])
            return
        if method == "initialize":
            self.log.event("initialize", [("id", rid)], [("params", mcp_json.dumps(msg.get("params")))])
            self.reply(rid, {
                "protocolVersion": PROTOCOL,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            })
        elif method == "tools/list":
            params = msg.get("params")
            if params not in (None, {}) and "cursor" in (params or {}):
                self.error(rid, -32602, "this server lists one page; there is no cursor")
                return
            result = {"tools": self.tools}
            self.log.event("tools_list", [("id", rid)], [("result", mcp_json.dumps(result))])
            self.reply(rid, result)
        elif method == "tools/call":
            self.call(rid, msg.get("params"))
        else:
            self.error(rid, -32601, f"method {method!r} is not served")

    def call(self, rid, params):
        if not isinstance(params, dict) or not isinstance(params.get("name"), str):
            self.error(rid, -32602, "tools/call needs params with a string name")
            return
        name = params["name"]
        args = params.get("arguments", {})
        if not isinstance(args, dict):
            self.error(rid, -32602, f"the arguments of {name!r} are not an object")
            return
        args_bytes = mcp_json.dumps(args)
        if name == self.convert.TURNS_TOOL:
            self.next_turn(rid, args, args_bytes)
            return
        if name not in self.functions:
            self.error(rid, -32602, f"no tool {name!r} in this entry")
            return
        if self.done:
            self.error(rid, -32600, "the session's turns have ended")
            return
        self.log.event("call", [("id", rid), ("turn", self.turn), ("tool", name)], [("args", args_bytes)])
        if self.multi:
            calls = self.suite.decode_call(name, args_bytes.decode("utf-8"))
            results, self.instances = self.suite.execute(self.entry_id, calls)
            if len(results) != 1:
                raise self.suite.SuiteError(
                    f"entry {self.entry_id!r}: one call decoded to {len(results)} results ({calls!r})")
            text = results[0]
            result = {"content": [{"type": "text", "text": text}], "isError": False}
            decoded = calls[0].encode("utf-8")
        else:
            result = {"content": [], "isError": False}
            decoded = b""
        raw = mcp_json.dumps(result)
        self.log.event("result", [("id", rid), ("turn", self.turn), ("tool", name)],
                       [("decoded", decoded), ("result", raw)])
        self.reply(rid, result)

    def next_turn(self, rid, args, args_bytes):
        index = mcp_json.plain(args.get("index"))
        reply = args.get("reply")
        if not isinstance(index, int) or isinstance(index, bool) or not isinstance(reply, str):
            self.error(rid, -32602, "the turns tool takes an integer index and a string reply")
            return
        if self.done or index != self.turn + 1:
            self.error(rid, -32602, f"turn index {index} is not the next one ({self.turn + 1}, done={self.done})")
            return
        ended = self.turn
        if index <= len(self.turns):
            text = TURN_HEAD + self.turns[index - 1]
            self.turn = index
        else:
            text = TURNS_END
            self.done = True
        result = {"content": [{"type": "text", "text": text}], "isError": False}
        raw = mcp_json.dumps(result)
        payloads = [("args", args_bytes), ("reply", reply.encode("utf-8")), ("result", raw)]
        if not self.done:
            payloads.append(("next_turn", self.turns[index - 1].encode("utf-8")))
        self.log.event("turn_end", [("id", rid), ("turn", ended), ("index", index),
                                    ("next", "end" if self.done else index)], payloads)
        if self.multi:
            self._state(ended)
        self.reply(rid, result)

    def _state(self, turn=0):
        _, self.instances = self.suite.execute(self.entry_id, [])
        self.log.event("state", [("turn", turn)], [("state", self.suite.state_of(self.instances).encode("utf-8"))])


def _file_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--suite", required=True)
    p.add_argument("--entry", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--scratch", required=True)
    args = p.parse_args()
    # The protocol owns the real stdout; everything else printed goes to stderr.
    out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    try:
        server = Server(args, out)
    except Exception as e:
        sys.stderr.write(f"tool_server: cannot open entry {args.entry!r}: {type(e).__name__}: {e}\n")
        traceback.print_exc(file=sys.stderr)
        return 2
    stdin = sys.stdin.buffer
    while True:
        line = stdin.readline()
        if not line:
            break
        if not line.endswith(b"\n"):
            server.error(None, -32700, "the last line has no line feed")
            break
        try:
            server.handle(line[:-1])
        except Exception as e:
            sys.stderr.write(f"tool_server: entry {args.entry!r}: {type(e).__name__}: {e}\n")
            traceback.print_exc(file=sys.stderr)
            server.log.event("fault", [], [("what", f"{type(e).__name__}: {e}".encode("utf-8"))])
            return 3
    server.log.event("close", [("turn", server.turn), ("done", int(server.done))])
    return 0


if __name__ == "__main__":
    sys.exit(main())
