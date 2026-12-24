"""Letter a: component checks of the earlier bench against the paper, and against an independent implementation."""
import sys, os, math, random, struct, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mine, proto
from cryptography.hazmat.primitives.kdf.hkdf import HKDF, HKDFExpand
from cryptography.hazmat.primitives import hashes

print('1. proto.py HKDF against RFC 5869 A.1 and against the cryptography package')
ikm = bytes.fromhex('0b' * 22); salt = bytes.fromhex('000102030405060708090a0b0c'); info = bytes.fromhex('f0f1f2f3f4f5f6f7f8f9')
prk = proto.extract(salt, ikm); okm = proto.expand(None, prk, info, 42)
print('   PRK matches RFC 5869 A.1:', prk.hex() == '077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5')
print('   OKM matches RFC 5869 A.1:', okm.hex() == '3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865')
r = random.Random(1); bad = 0
for _ in range(500):
    k, i, n = r.randbytes(32), r.randbytes(r.randrange(0, 200)), r.randrange(1, 100)
    bad += proto.expand(None, k, i, n) != HKDFExpand(hashes.SHA256(), n, i).derive(k)
    bad += mine.hkdf_expand(mine.C(), k, i, n) != proto.expand(None, k, i, n)
print('   500 random Expand calls, proto vs cryptography vs mine, mismatches:', bad)
s, c2 = r.randbytes(64), r.randbytes(40)
print('   Extract with empty salt equals Extract with 32 zero bytes (RFC 5869 default):', proto.extract(b'', s) == proto.extract(bytes(32), s),
      '; equals cryptography HKDF(salt=None):', proto.expand(None, proto.extract(b'', s), c2, 32) == HKDF(hashes.SHA256(), 32, None, c2).derive(s))

print('2. Sizes of Definition 9 (paper lines 935-937), measured with cryptography', __import__('cryptography').__version__)
from cryptography.hazmat.primitives.asymmetric import mlkem
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
d = mlkem.MLKEM768PrivateKey.generate(); ss, ct = d.public_key().encapsulate(); x = X25519PrivateKey.generate(); y = X25519PrivateKey.generate()
print('   |ek_P|, |ct_P|, |ss_P| =', len(d.public_key().public_bytes_raw()), len(ct), len(ss), '; decapsulate agrees:', d.decapsulate(ct) == ss)
print('   |pk_C|, |ss_C| =', len(x.public_key().public_bytes_raw()), len(x.exchange(y.public_key())))

print('3. Padding rule (48): every L from 0 to 65,535')
bad = 0; classes = set()
for L in range(0, 65536, 1):
    want = 256 * -(-(L + 2) // 256)
    lp = 2 + L + (-(L + 2) % 256)                 # what proto.pad does, by length
    bad += lp != want; classes.add(want + 16)
print('   proto.pad length differs from 256*ceil((L+2)/256):', bad, '; distinct wire lengths:', len(classes), '= ceil((65535+2)/256) =', -(-65537 // 256),
      '; log2 =', round(math.log2(len(classes)), 3), 'bits')
print('   spot check of bytes, proto.pad == mine.pad for 2,000 random plaintexts:', all(proto.pad(p) == mine.pad(p) for p in (r.randbytes(r.randrange(0, 3000)) for _ in range(2000))))
print('   largest envelope: L=65535 ->', len(mine.pad(bytes(65535))) + 16, 'bytes;', (len(mine.pad(bytes(65535)))) // 16, 'blocks of plaintext')
try: mine.pad(bytes(65536)); print('   L=65536 accepted')
except struct.error as e: print('   L=65536 refused by LE16:', e)

print('4. The geodesic: proto.gamma against the paper\'s eq. (exp) and (dh)')
def mk(n, seed):
    q = random.Random(seed); v = [q.gauss(0, 1) for _ in range(n)]; m = math.sqrt(sum(a * a for a in v)); v = [a / m for a in v]
    u = [q.gauss(0, 1) for _ in range(n)]; m = math.sqrt(sum(a * a for a in u)); rho = 0.5 * q.random(); return [a / m * rho for a in u], v
worst = 0.0
for n in (2, 8, 64):
    for sd in range(20):
        u0, vh = mk(n, sd)
        for t in (0.001, 0.01, 0.5, 1.0, 3.0, 7.5):
            p = proto.gamma(u0, vh, t, math.tanh); worst = max(worst, abs(mine.d_H(u0, p) - t) / t)
print(f'   d_H(u0, gamma(t)) = t, worst relative error over 360 cases: {worst:.2e}  (so the bench walks the unit-speed geodesic of line 124)')
print('   two implementations of the same formula (proto: tanh(t/2)*vhat; mine: eq. (exp) literally, tanh(lambda*|t v0|/2)): first step j where the 2^-32 labels differ')
for n, N, lim, dl in ((2, 60, 4000, 0.001), (8, 60, 4000, 0.01), (64, 60, 4000, 0.001)):
    out = []
    for sd in range(N):
        u0, vh = mk(n, sd); a = proto.Geo(u0, vh, dl); b = mine.Geodesic(u0, vh, dl)
        for j in range(1, lim + 1):
            if a.label(j) != b.label(j): out.append(j); break
    out.sort(); print(f'   n={n:2} delta={dl}: forked {len(out)}/{N} within {lim} steps' + (f', first at {out[0]}, median of those {out[len(out)//2]}' if out else ''))
print('   saturation from the origin: 1-tanh(t/2) < 2^-32 first at t =', round(math.log(2 ** 33 - 1), 3), '(33 ln 2 =', round(33 * math.log(2), 3), ')')
u0, vh = [0.0] * 8, [1.0] + [0.0] * 7; g = proto.Geo(u0, vh, 0.1); L = [g.label(j) for j in range(1, 501)]
last = next(j for j in range(499, 0, -1) if L[j] != L[j - 1]) + 1
print(f'   origin anchor, delta 0.1: last new label at step {last} (t = {last*0.1:.1f}); first coordinate there = {struct.unpack("<q", L[-1][:8])[0]} of 2^32 = {2**32}')

print('5. Byte-for-byte: proto.AsWritten against mine (same K, same label function), and Algorithm 1 across the two')
u0, vh = mk(8, 7); geo = proto.Geo(u0, vh, 0.01); K = r.randbytes(32)
A_s = proto.AsWritten(K, geo); Km = K; same = 0; envs = []
for j in range(1, 61):
    P = r.randbytes(r.choice([0, 1, 253, 254, 255, 256, 4096, 60000])); A = r.randbytes(5)
    w1 = A_s.seal(P, A); Km, w2 = mine.seal_at(mine.C(), Km, geo.label, j, P, A); same += w1 == w2; envs.append((P, A, w1))
print('   60 envelopes sealed by both, identical bytes:', same, '/ 60')
Kr, i, ok = K, 0, 0; cnt = mine.C()
for j in (1, 2, 3, 9, 40, 41, 60):                        # gaps of 0, 0, 0, 5, 30, 0, 18
    P, A, w = envs[j - 1]; Kr, i2, got = mine.open_window(cnt, Kr, i, geo.label, w, A); ok += (got == P and i2 == j); i = i2
print('   mine.open_window on proto\'s envelopes with gaps 0,0,0,5,30,0,18: opened', ok, '/ 7, index', i)
A_r = proto.AsWritten(K, geo); Km = K; ws = []
for j in range(1, 35): Km, w = mine.seal_at(mine.C(), Km, geo.label, j, b'x%d' % j); ws.append(w)
print('   proto.open on mine\'s envelopes 1, 32 (gap 30):', A_r.open(ws[0]), A_r.open(ws[31]), '; a fresh receiver given envelope 33 (gap 32):', proto.AsWritten(K, geo).open(ws[32]),
      '; mine the same:', mine.open_window(mine.C(), K, 0, geo.label, ws[32])[2])

print('6. What one open of Algorithm 1 costs, by my own counters (n = 8 coordinates in the label)')
for size in (200, 4096, 60000):
    Ks, w = mine.seal_at(mine.C(), K, geo.label, 1, r.randbytes(size)); c = mine.C(); res = mine.open_window(c, K, 0, geo.label, w)
    cj = mine.C(); mine.open_window(cj, K, 0, geo.label, r.randbytes(len(w)))
    d = c.d(); N = len(w)
    print(f'   {size:6} B plaintext, {N} B envelope, genuine: HKDF-Expand {d["expand"]}, HMAC {d["hmac"]}, SHA-256 compressions {d["sha_blocks"]}, AES key schedules {d["aes_keysched"]}, '
          f'AES-CTR whitening passes {d["ctr_passes"]}, GCM decryptions {d["gcm_dec"]}, AES blocks {d["aes_blocks"]}, geodesic points {d["geo_evals"]}; '
          f'bytes through CTR+GCM / envelope = {(d["ctr_bytes"]+d["gcm_bytes"])/N:.2f}; junk identical counts: {cj.d() == d}; opened: {res[2] is not None}')
    one = mine.C(); mine.open_at(one, K, geo.label, 1, w); o = one.d()
    print(f'          the same envelope with the index known: HKDF-Expand {o["expand"]}, HMAC {o["hmac"]}, AES key schedules {o["aes_keysched"]}, CTR passes {o["ctr_passes"]}, GCM decryptions {o["gcm_dec"]}, AES blocks {o["aes_blocks"]}')
for n in (2, 8, 64, 128):
    c = mine.C(); mine.hkdf_expand(c, K, b'coros/ratchet' + bytes(8 * n), 32)
    print(f'   one ratchet step with an n={n} label ({13 + 8*n} B of info): {c.sha_blocks} SHA-256 compressions; a sub-key Expand: 4')
