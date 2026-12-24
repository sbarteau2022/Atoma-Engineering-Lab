# The Atlas paper's cryptography: grounding for the consideration

Packet HARDEN-1, ONE_MIND section 8.4.48.1, 2026-12-24. Documents and experiments only. Nothing here protects anything.

| File | What it is |
|---|---|
| `CARD.txt` | The results of four readers who worked apart, written out in full: the XPORT-0 bench run again and its card checked against the paper's source; the 25 places where the lab moves or keeps data; what the locked libraries offer; the standards and 15 frameworks, checked twice, each row with its state. |
| `second-reader/mine.py` | Section 5 of the paper written a second time from the LaTeX source, with counters of every primitive call. |
| `second-reader/check.py`, `check.out` | Component checks: HKDF against RFC 5869 test case A.1, the sizes, the padding rule over every length, the geodesic, the two implementations byte for byte, the cost of one open. |
| `second-reader/atrest.py`, `atrest.out` | Records at rest with the order known, in three forms: the envelope as written, the same without the whitening, and one AES-256-GCM key with a counter nonce. 1,000 records a cell at 1 KiB, 64 KiB and 1 MiB. |
| `second-reader/rerun.txt` | The XPORT-0 bench's output when run again. It differs from the recorded run only in eight timing figures. |

To run again: Python 3 with the `cryptography` package in a version that has ML-KEM (50.0.1 was used).

```text
cd second-reader && python3 -I atrest.py          # needs mine.py only
cd second-reader && python3 -I check.py           # needs proto.py of packet XPORT-0 beside it
```

`proto.py`, `run.py` and the recorded `run.txt` belong to packet XPORT-0 (pull request 214), where they are `evidence/xport/atlas/proto.py.txt`, `run.py.txt` and `run.txt`. `run.py` imports `mpmath` and never uses it; an empty module of that name is enough. Counts are what the code did. Timings are Python on a shared machine and rank nothing. The fork counts of the geodesic depend on the processor's math library: they were made on one x86-64 machine.
