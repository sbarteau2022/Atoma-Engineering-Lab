"""Letter a, part 5: records AT REST in a file. Order known, nothing lost or reordered, so the index
is known and there is no window. 1,000 records of 1 KiB, 64 KiB and 1 MiB, sealed and opened with
  (i)   the paper's envelope as written, index known: one ratchet step and one sub-key schedule per
        envelope, whitening on;
  (ii)  the same without the whitening (no k_w, no AES-CTR pass);
  (iii) AES-256-GCM under one key for the whole file, nonce = the record number as 96 bits, no padding.
Counts of primitive calls are what the code did. Timings are Python on a shared machine and rank nothing.

LE16(L) caps one envelope at 65,535 bytes of plaintext (paper line 1015), so (i) and (ii) must cut a
larger record into several envelopes. The paper does not say how. Cut used here: 65,278 bytes, the
largest piece for which L+2 is a multiple of 256 (no padding wasted). The overhead of the naive cut
at 65,535 is given beside it, by the length formula.
"""
import sys, os, random, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mine
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag

N = 1000
CUT = 65278
rnd = random.Random(20261224)
q = random.Random(5); v = [q.gauss(0, 1) for _ in range(8)]; m = math.sqrt(sum(a * a for a in v)); v = [a / m for a in v]
u = [q.gauss(0, 1) for _ in range(8)]; m = math.sqrt(sum(a * a for a in u)); u = [a / m * 0.3 for a in u]
geo = mine.Geodesic(u, v, 0.01)                      # n = 8, delta = 0.01: the paper gives neither


def wire_len(R, cut):
    out = 0
    for off in range(0, max(R, 1), cut):
        L = min(cut, R - off); out += 256 * -(-(L + 2) // 256) + 16
    return out


def run_env(size, whiten):
    K = rnd.randbytes(32); Ks, Kr = K, K; cs, co = mine.C(), mine.C(); j = 0; ok = 0; wire = 0; ts = to = 0.0; bad_rejected = None
    for rec in range(N):
        P = rnd.randbytes(size); parts = [P[o:o + CUT] for o in range(0, size, CUT)]
        t = time.perf_counter(); env = []
        for p in parts:
            j += 1; Ks, w = mine.seal_at(cs, Ks, geo.label, j, p, whiten=whiten); env.append((j, w))
        ts += time.perf_counter() - t; wire += sum(len(w) for _, w in env)
        if rec == 0:                                  # one bit turned in the first envelope must be refused
            jj, w = env[0]; f = bytearray(w); f[len(f) // 2] ^= 1
            bad_rejected = mine.open_at(mine.C(), K, geo.label, jj, bytes(f), whiten=whiten)[1] is None
        t = time.perf_counter(); got = []
        for jj, w in env:
            Kr, p = mine.open_at(co, Kr, geo.label, jj, w, whiten=whiten); got.append(p)
        to += time.perf_counter() - t
        ok += (None not in got) and b''.join(got) == P
    return cs.d(), co.d(), ok, wire, ts, to, bad_rejected


def run_one_key(size):
    K = rnd.randbytes(32); c_s, c_o = mine.C(), mine.C()
    ks = mine.hkdf_expand(c_s, K, b'file key', 32); ko = mine.hkdf_expand(c_o, K, b'file key', 32)
    S, O = AESGCM(ks), AESGCM(ko); c_s.aes_keysched += 1; c_o.aes_keysched += 1; c_s.aes_blocks += 1; c_o.aes_blocks += 1   # one schedule and one H per file
    ok = 0; wire = 0; ts = to = 0.0; bad_rejected = None
    for rec in range(1, N + 1):
        P = rnd.randbytes(size); n = rec.to_bytes(12, 'big')
        t = time.perf_counter(); w = S.encrypt(n, P, b''); ts += time.perf_counter() - t
        c_s.envelopes += 1; c_s.gcm_enc += 1; c_s.gcm_bytes += len(P); c_s.aes_blocks += -(-len(P) // 16) + 1
        wire += len(w)
        if rec == 1:
            f = bytearray(w); f[len(f) // 2] ^= 1
            try: O.decrypt(n, bytes(f), b''); bad_rejected = False
            except InvalidTag: bad_rejected = True
        t = time.perf_counter(); p = O.decrypt(n, w, b''); to += time.perf_counter() - t
        c_o.envelopes += 1; c_o.gcm_dec += 1; c_o.gcm_bytes += len(P); c_o.aes_blocks += -(-len(P) // 16) + 1
        ok += p == P
    return c_s.d(), c_o.d(), ok, wire, ts, to, bad_rejected


print(f'{N} records per cell. Per record, one side (seal; the open side printed only if it differs). "passes" = bytes through an AES-CTR keystream / record bytes; every GCM call adds one GHASH pass over the same bytes.')
for size, name in ((1024, '1 KiB'), (65536, '64 KiB'), (1048576, '1 MiB')):
    print(f'{name} ({size} B)')
    for label, fn in (('(i)   envelope as written, index known, whitening on ', lambda: run_env(size, True)),
                      ('(ii)  the same, no whitening                         ', lambda: run_env(size, False)),
                      ('(iii) one AES-256-GCM key, counter nonce, no padding ', lambda: run_one_key(size))):
        s, o, ok, wire, ts, to, bad = fn()
        per = lambda d, k: d[k] / N
        aes_pass = lambda d: (d['ctr_bytes'] + d['gcm_bytes']) / (N * size)
        ghash = lambda d: (d['gcm_enc'] + d['gcm_dec']) / N
        line = (f'  {label}: opened {ok}/{N}, a turned bit refused: {bad}; envelopes {per(s,"envelopes"):g}; HKDF-Expand {per(s,"expand"):g}; HMAC {per(s,"hmac"):g}; '
                f'SHA-256 compressions {per(s,"sha_blocks"):g}; AES key schedules {per(s,"aes_keysched"):g}; AES-CTR passes over the data {aes_pass(s):.3f} '
                f'(GCM calls {ghash(s):g}, whitening calls {per(s,"ctr_passes"):g}); AES blocks {per(s,"aes_blocks"):.1f}; geodesic points {per(s,"geo_evals"):g}; '
                f'bytes on disk {wire/N:.0f}; overhead {wire/N - size:.0f} B ({100*(wire/N - size)/size:.2f}%)')
        same = all(s[k] == o[k] for k in s if k not in ('gcm_enc', 'gcm_dec')) and s['gcm_enc'] == o['gcm_dec']
        print(line + f'; open side has the same counts: {same}; [seal {ts/N*1e6:.0f} us, open {to/N*1e6:.0f} us a record, ranks nothing]')
    print(f'  overhead of (i)/(ii) with the naive cut at 65,535: {wire_len(size, 65535) - size} B; with the cut at 65,278: {wire_len(size, CUT) - size} B; (iii): 16 B')
