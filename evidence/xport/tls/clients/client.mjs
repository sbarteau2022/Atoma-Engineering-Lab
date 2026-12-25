// One streamed request with node's own http2 and https (packet XPORT-3, called
// by ../interop.sh). Provenance: written in this repository (2026-12-25).
import { readFileSync } from 'node:fs';
import http2 from 'node:http2';
import https from 'node:https';

const [root, url, version, body] = process.argv.slice(2);
const ca = readFileSync(root);
const at = new URL(url);
const read = async (stream, status, proto, socket) => {
  let text = '';
  for await (const part of stream) text += part;
  const names = [...text.matchAll(/^event: (.*)$/gm)].map((m) => m[1]);
  console.log(status, proto, socket.getProtocol(), names.length, 'events, last:', names.at(-1));
};
if (version === '2') {
  const session = http2.connect(at.origin, { ca });
  const stream = session.request({ ':method': 'POST', ':path': at.pathname, 'content-type': 'application/json' });
  stream.end(body);
  const head = await new Promise((ok, no) => { stream.on('response', ok); session.on('error', no); });
  await read(stream, head[':status'], session.alpnProtocol, session.socket);
  session.close();
} else {
  const headers = { 'content-type': 'application/json' };
  await new Promise((ok, no) => {
    const req = https.request(url, { ca, method: 'POST', headers, agent: false }, (resp) => {
      const socket = resp.socket;
      read(resp, resp.statusCode, 'http/' + resp.httpVersion, socket).then(ok, no);
    });
    req.on('error', no);
    req.end(body);
  });
}
