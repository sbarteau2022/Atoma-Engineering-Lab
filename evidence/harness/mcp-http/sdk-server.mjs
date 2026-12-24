// The official MCP TypeScript SDK (1.32.3) Streamable HTTP server, stateful,
// for the MCP-HTTP conformance run. MODE=json answers with application/json,
// MODE=sse with text/event-stream. Tools: echo, add.
import { randomUUID } from "node:crypto";
import http from "node:http";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { z } from "zod";

const json = process.env.MODE === "json";
const port = Number(process.env.PORT || 8931);
const transports = {};
let deletes = 0;
function makeServer() {
  const s = new McpServer({ name: "sdk-conformance", version: "1.32.3" });
  s.tool("echo", "Echoes text back", { text: z.string() }, async ({ text }) => ({ content: [{ type: "text", text }] }));
  s.tool("add", "Adds two numbers", { a: z.number(), b: z.number() }, async ({ a, b }) => ({ content: [{ type: "text", text: String(a + b) }] }));
  return s;
}
http.createServer(async (req, res) => {
  const chunks = [];
  for await (const c of req) chunks.push(c);
  const body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString()) : undefined;
  const sid = req.headers["mcp-session-id"];
  console.error(`${req.method} sid=${sid ?? "-"} proto=${req.headers["mcp-protocol-version"] ?? "-"} accept=${req.headers["accept"]} ${body?.method ?? ""}`);
  if (req.method === "DELETE") deletes++, console.error(`deletes=${deletes}`);
  let t = sid && transports[sid];
  if (!t) {
    if (sid) { res.writeHead(404).end("unknown session"); return; }
    t = new StreamableHTTPServerTransport({ sessionIdGenerator: () => randomUUID(), enableJsonResponse: json,
      onsessioninitialized: (id) => { transports[id] = t; } });
    await makeServer().connect(t);
  }
  await t.handleRequest(req, res, body);
}).listen(port, "127.0.0.1", () => console.error(`listening ${port} mode=${json ? "json" : "sse"}`));
