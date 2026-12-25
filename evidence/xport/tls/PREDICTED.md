# When a streamed token arrives: what was predicted

Written 2026-12-25 before the first run of `stream_clock` (packet XPORT-3,
ONE_MIND.md §8.4.56). Setup: `run.sh`. One token every 10 ms per stream, 1, 8
and 32 streams, four ways in (HTTP/1.1 and HTTP/2, clear text and TLS 1.3),
server and client on one 4-core cloud machine.

- **P1.** The delay from the engine's side of the channel to the client's hands
  is under 1 ms at the median and under 5 ms at the 99th percentile in every
  cell, so a token is there before the next one is made.
- **P2.** TLS adds under 0.2 ms at the median.
- **P3.** Each token comes as an event of its own (1.00 tokens an event).
- **P4.** The answer's head comes within 5 ms at the median, without waiting
  for a token.
- **P5.** The median delay is no more than twice that of Go's `net/http`
  sending the same bytes to the same client.

**It would be wrong** to call a way "streamable" if its 99th percentile
reached 10 ms, or if more than one token in a hundred came gathered with
another.

## Changed after the first run

An independent review of the setup found four things, and the run in
`arrival.tsv` was made after they were changed. The predictions stand as they
were written.

- Our server's first token was made in the same moment as the answer's head,
  so P4's "without waiting for a token" could not have failed. It is now made
  one period later, as the peer's is.
- The first handshake of the measuring client was counted as the server's
  (about 60 ms, against both servers alike). One is now made first and left
  out.
- Over HTTP/1.1 each stream began as its connection opened, so the streams of
  a cell were not at the same spacing in clear text and over TLS. All
  connections are now open before the first request is sent.
- The table of the unpaced runs did not say that the two servers send
  different bytes there.
