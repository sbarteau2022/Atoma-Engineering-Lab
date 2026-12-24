"""Letter a: an independent implementation of atlas.tex section 5 (lines 926-1188), written from the
paper's source and not from proto.py, with its own counters. An experiment; it protects nothing.

Choices the paper leaves open are taken the same way the earlier bench took them, so that the two
can be compared byte for byte: sub-keys from K_j (Algorithm 1 line 6), IV_j = LE128(j), quantiser =
nearest on the 2^-32 grid as int64 little-endian per coordinate, empty salt.
"""
import hashlib, hmac, math, struct
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag

OMEGA = 32


class C:
    """Counts of primitive calls. sha_blocks = SHA-256 compression calls, by the length of each HMAC input."""
    F = ('expand', 'hmac', 'sha_blocks', 'aes_keysched', 'ctr_passes', 'ctr_bytes', 'gcm_enc', 'gcm_dec',
         'gcm_bytes', 'aes_blocks', 'geo_evals', 'envelopes')

    def __init__(self):
        for f in self.F: setattr(self, f, 0)

    def d(self): return {f: getattr(self, f) for f in self.F}


def HMAC(c, key, msg):
    c.hmac += 1
    c.sha_blocks += -(-(64 + len(msg) + 9) // 64) + 2      # inner: ipad block + msg + padding; outer: 2 blocks
    return hmac.new(key, msg, hashlib.sha256).digest()


def hkdf_extract(c, salt, ikm): return HMAC(c, salt, ikm)


def hkdf_expand(c, prk, info, L):                          # RFC 5869 section 2.3
    c.expand += 1
    t, okm = b'', b''
    for i in range(1, -(-L // 32) + 1):
        t = HMAC(c, prk, t + info + bytes([i])); okm += t
    return okm[:L]


def xor(a, b): return bytes(x ^ y for x, y in zip(a, b))


# ---- paper eq. (mobius), (exp): lines 181-185, with lambda_u of line 125 ----------------------------
def dot(a, b): return sum(x * y for x, y in zip(a, b))


def mobius_add(u, v):
    uv, uu, vv = dot(u, v), dot(u, u), dot(v, v)
    den = 1 + 2 * uv + uu * vv
    return [((1 + 2 * uv + vv) * a + (1 - uu) * b) / den for a, b in zip(u, v)]


def exp_map(u, w):
    lam = 2 / (1 - dot(u, u)); nw = math.sqrt(dot(w, w))
    if nw == 0: return list(u)
    s = math.tanh(lam * nw / 2) / nw
    return mobius_add(u, [s * x for x in w])


def d_H(u, v):                                             # paper eq. (dh), lines 161-162
    diff = [a - b for a, b in zip(u, v)]
    return math.acosh(1 + 2 * dot(diff, diff) / ((1 - dot(u, u)) * (1 - dot(v, v))))


def Q(x): return b''.join(struct.pack('<q', int(math.floor(a * 2.0 ** 32 + 0.5))) for a in x)


class Geodesic:
    """gamma(t) = exp_u0(t v0), v0 a unit tangent at u0 in the metric of line 124: |v0|_E = 1/lambda_u0."""
    def __init__(self, u0, vhat, delta):
        lam = 2 / (1 - dot(u0, u0)); self.u0, self.v0, self.delta = u0, [x / lam for x in vhat], delta

    def point(self, t): return exp_map(self.u0, [t * x for x in self.v0])
    def label(self, j): return Q(self.point(j * self.delta))


# ---- Definition "COROS sealing" (lines 1004-1025) and the ratchet (1091-1107) ------------------------
def pad(P): return struct.pack('<H', len(P)) + P + bytes(256 * -(-(len(P) + 2) // 256) - (len(P) + 2))


def subkeys(c, Kj, whiten=True):
    ka = hkdf_expand(c, Kj, b'coros/aead', 32)
    kw = hkdf_expand(c, Kj, b'coros/whiten', 32) if whiten else None
    n0 = hkdf_expand(c, Kj, b'coros/nonce', 12)
    return ka, kw, n0


def ratchet(c, Kprev, label, j):
    c.geo_evals += 1
    return hkdf_expand(c, Kprev, b'coros/ratchet' + label(j), 32)


def whiten_pass(c, kw, j, data):
    c.aes_keysched += 1; c.ctr_passes += 1; c.ctr_bytes += len(data); c.aes_blocks += -(-len(data) // 16)
    e = Cipher(algorithms.AES(kw), modes.CTR(j.to_bytes(16, 'little'))).encryptor()
    return e.update(data) + e.finalize()


def gcm_seal(c, ka, nonce, A, Pp):
    c.aes_keysched += 1; c.gcm_enc += 1; c.gcm_bytes += len(Pp); c.aes_blocks += -(-len(Pp) // 16) + 2
    return AESGCM(ka).encrypt(nonce, Pp, A)


def gcm_open(c, ka, nonce, A, X):
    c.aes_keysched += 1; c.gcm_dec += 1; c.gcm_bytes += len(X) - 16; c.aes_blocks += -(-(len(X) - 16) // 16) + 2
    try: return AESGCM(ka).decrypt(nonce, X, A)
    except InvalidTag: return None


def seal_at(c, Kprev, label, j, P, A=b'', whiten=True):
    """One envelope at a known index j from K_{j-1}. Returns (K_j, wire)."""
    c.envelopes += 1
    Kj = ratchet(c, Kprev, label, j); ka, kw, n0 = subkeys(c, Kj, whiten)
    x = gcm_seal(c, ka, xor(n0, j.to_bytes(12, 'little')), A, pad(P))
    return Kj, (whiten_pass(c, kw, j, x) if whiten else x)


def open_at(c, Kprev, label, j, W, A=b'', whiten=True):
    """Open at a known index j (records at rest, order known). Returns (K_j, P or None)."""
    c.envelopes += 1
    Kj = ratchet(c, Kprev, label, j); ka, kw, n0 = subkeys(c, Kj, whiten)
    x = whiten_pass(c, kw, j, W) if whiten else W
    r = gcm_open(c, ka, xor(n0, j.to_bytes(12, 'little')), A, x)
    if r is None: return Kj, None
    L = struct.unpack('<H', r[:2])[0]
    return Kj, (r[2:2 + L] if L + 2 <= len(r) else None)


def open_window(c, Ki, i, label, W, A=b''):
    """Algorithm 1 (lines 1109-1133), loop run to the end. Returns (K_j*, j*, P) or (Ki, i, None)."""
    K, ok, Ps, js, Ks = Ki, 0, None, None, None
    for j in range(i + 1, i + OMEGA + 1):
        K = ratchet(c, K, label, j); ka, kw, n0 = subkeys(c, K)
        r = gcm_open(c, ka, xor(n0, j.to_bytes(12, 'little')), A, whiten_pass(c, kw, j, W))
        if r is not None: Ps, js, Ks, ok = r, j, K, 1          # not constant time; counts only
    if not ok: return Ki, i, None
    return Ks, js, Ps[2:2 + struct.unpack('<H', Ps[:2])[0]]
