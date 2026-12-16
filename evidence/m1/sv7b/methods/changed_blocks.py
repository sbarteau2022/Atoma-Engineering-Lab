# Provenance: written in this repository for packet SV-7b, 2026-12-15 (ONE_MIND.md §8.4.9). Run by run.sh beside it.
# How many blocks of the recurrent state (the last 20,201,472 bytes of each dump) one more token changes.
import sys
a, b = (open(p, 'rb').read() for p in sys.argv[1:3])
n = 5050368 * 4
for bs in (4096, 65536):
    x, y = a[-n:], b[-n:]
    c = sum(x[i:i + bs] != y[i:i + bs] for i in range(0, n, bs))
    print('state blocks of', bs, 'changed after one token:', c, 'of', -(-n // bs))
