// Provenance: packet T-K1, ONE_MIND.md §8.4.12.
//
// One compute kernel: RunningQ push (leak, then add a key) and readout.
// No float. Q32.31 products are kernel.rs mul (lines 288-293) and add
// (lines 283-285): overflow refuses, the state is not written.
// sin and cos inside phi are cordic.rs sin_cos_pi (lines 334-371), which
// saturate only at the end (sat_i64, lines 170-172). The readout quotient is
// cordic.rs div (lines 151-161), toward zero, saturating, not a refusal.
//
// Constants, cited from crates/om-fixed/src/cordic.rs, not a shorter table:
//   LIFT line 22, ONE_60 line 25, CIRCULAR_GAIN line 27, ATAN_PI lines 81-130.

#include <metal_stdlib>
using namespace metal;

constant uint kMaxDegree = 32;
constant uint kMaxWidth = 65; // 2 * 32 + 1
constant long kQOne = 1L << 31;
constant long kI64Max = 9223372036854775807L;
constant long kI64Min = -9223372036854775807L - 1L;
constant long kCircularGain = 700114967507363238L; // cordic.rs:27

constant long kAtanPi[48] = {
    288230376151711744L, 170152326516859148L, 89903816322610129L,  45636580940690243L,
    22906848936661853L,  11464591286504527L,  5733694560339141L,   2867022240843861L,
    1433532993509478L,   716769230984550L,    358384957273935L,    179192521359766L,
    89596266020236L,     44798133677662L,     22399066922274L,     11199533471567L,
    5599766737087L,      2799883368706L,      1399941684373L,      699970842189L,
    349985421095L,       174992710547L,       87496355273L,        43748177636L,
    21874088818L,        10937044409L,        5468522204L,         2734261102L,
    1367130551L,         683565275L,          341782637L,          170891318L,
    85445659L,           42722829L,           21361414L,           10680707L,
    5340353L,            2670176L,            1335088L,            667544L,
    333772L,             166886L,             83443L,              41721L,
    20860L,              10430L,              5215L,               2607L,
};

struct Params {
    long keep_or_eps;
    long pi;
    uint degree;
    uint width;
    uint mode; // 0 push, 1 readout
    uint batch;
};

// Two's-complement i128. m*theta shifted by the cordic lift does not fit in i64
// at degree 32 (kernel.rs phi_q calls cordic, which lifts by 2^29).
struct Wide {
    ulong lo;
    long hi;
};

Wide wide_from_i64(long x) {
    Wide r;
    r.lo = (ulong)x;
    r.hi = x < 0 ? -1 : 0;
    return r;
}

Wide wide_neg(Wide a) {
    ulong lo = ~a.lo + 1ul;
    ulong carry = lo == 0ul ? 1ul : 0ul;
    ulong hi = ~(ulong)a.hi + carry;
    Wide r;
    r.lo = lo;
    r.hi = (long)hi;
    return r;
}

Wide wide_add(Wide a, Wide b) {
    ulong lo = a.lo + b.lo;
    ulong carry = lo < a.lo ? 1ul : 0ul;
    ulong hi = (ulong)a.hi + (ulong)b.hi + carry;
    Wide r;
    r.lo = lo;
    r.hi = (long)hi;
    return r;
}

Wide wide_sub(Wide a, Wide b) { return wide_add(a, wide_neg(b)); }

int wide_cmp(Wide a, Wide b) {
    if (a.hi != b.hi) return a.hi < b.hi ? -1 : 1;
    if (a.lo != b.lo) return a.lo < b.lo ? -1 : 1;
    return 0;
}

Wide wide_shl(Wide a, uint k) {
    if (k == 0u) return a;
    if (k >= 128u) return wide_from_i64(0);
    Wide r;
    if (k >= 64u) {
        r.lo = 0;
        r.hi = (long)(a.lo << (k - 64u));
        return r;
    }
    r.lo = a.lo << k;
    r.hi = (long)(((ulong)a.hi << k) | (a.lo >> (64u - k)));
    return r;
}

Wide wide_asr(Wide a, uint k) {
    if (k == 0u) return a;
    if (k >= 128u) return a.hi < 0 ? wide_from_i64(-1) : wide_from_i64(0);
    Wide r;
    if (k >= 64u) {
        r.lo = (ulong)(a.hi >> (k - 64u));
        r.hi = a.hi < 0 ? -1 : 0;
        return r;
    }
    r.lo = (a.lo >> k) | ((ulong)a.hi << (64u - k));
    r.hi = a.hi >> k;
    return r;
}

Wide wide_mul_i64(long a, long b) {
    bool neg_sign = (a < 0) != (b < 0);
    ulong ua = a < 0 ? (a == kI64Min ? 0x8000000000000000ul : (ulong)(-a)) : (ulong)a;
    ulong ub = b < 0 ? (b == kI64Min ? 0x8000000000000000ul : (ulong)(-b)) : (ulong)b;
    ulong a0 = ua & 0xfffffffful;
    ulong a1 = ua >> 32;
    ulong b0 = ub & 0xfffffffful;
    ulong b1 = ub >> 32;
    ulong p0 = a0 * b0;
    ulong p1 = a0 * b1;
    ulong p2 = a1 * b0;
    ulong p3 = a1 * b1;
    ulong lo = p0;
    ulong hi = p3;
    ulong lo2 = lo + (p1 << 32);
    ulong c = lo2 < lo ? 1ul : 0ul;
    hi += (p1 >> 32) + c;
    lo = lo2;
    lo2 = lo + (p2 << 32);
    c = lo2 < lo ? 1ul : 0ul;
    hi += (p2 >> 32) + c;
    lo = lo2;
    Wide r;
    r.lo = lo;
    r.hi = (long)hi;
    if (neg_sign) r = wide_neg(r);
    return r;
}

// kernel.rs mul: arithmetic >> 31, refuse if the word does not fit in i64.
bool checked_mul(long a, long b, thread long* out) {
    Wide p = wide_asr(wide_mul_i64(a, b), 31u);
    long sign = (long)p.lo < 0 ? -1 : 0;
    if (p.hi != sign) return false;
    *out = (long)p.lo;
    return true;
}

// kernel.rs add: checked_add, no wrap and no clamp.
bool checked_add(long a, long b, thread long* out) {
    ulong sum = (ulong)a + (ulong)b;
    if (((a ^ b) >= 0) && ((a ^ (long)sum) < 0)) return false;
    *out = (long)sum;
    return true;
}

long sat_i64(Wide v) {
    if (wide_cmp(v, wide_from_i64(kI64Max)) > 0) return kI64Max;
    if (wide_cmp(v, wide_from_i64(kI64Min)) < 0) return kI64Min;
    return (long)v.lo;
}

// cordic.rs div. Unsigned long division of a non-negative 128-bit value.
Wide wide_udiv(Wide n, ulong d) {
    Wide q = wide_from_i64(0);
    Wide r = wide_from_i64(0);
#pragma clang loop unroll(disable)
    for (int i = 127; i >= 0; --i) {
        ulong new_hi = ((ulong)r.hi << 1) | (r.lo >> 63);
        r.lo <<= 1;
        r.hi = (long)new_hi;
        ulong bit = i >= 64 ? (((ulong)n.hi >> (uint)(i - 64)) & 1ul) : ((n.lo >> (uint)i) & 1ul);
        r.lo |= bit;
        if ((ulong)r.hi != 0ul || r.lo >= d) {
            if (r.lo < d) r.hi = (long)((ulong)r.hi - 1ul);
            r.lo -= d;
            if (i >= 64) q.hi = (long)((ulong)q.hi | (1ul << (uint)(i - 64)));
            else q.lo |= 1ul << (uint)i;
        }
    }
    return q;
}

long saturating_div(long a, long b) {
    if (b == 0) return a >= 0 ? kI64Max : kI64Min;
    Wide num = wide_shl(wide_from_i64(a), 31u);
    bool neg_sign = (a < 0) != (b < 0);
    if (a < 0) num = wide_neg(num);
    ulong ub = b == kI64Min ? 0x8000000000000000ul : (b < 0 ? (ulong)(-b) : (ulong)b);
    Wide q = wide_udiv(num, ub);
    if ((ulong)q.hi != 0ul || q.lo > (ulong)kI64Max) {
        if (neg_sign && (ulong)q.hi == 0ul && q.lo == 0x8000000000000000ul) return kI64Min;
        return neg_sign ? kI64Min : kI64Max;
    }
    long mag = (long)q.lo;
    return neg_sign ? -mag : mag;
}

// cordic.rs wrap_pi (lines 324-331): low 32 bits, then into [-1, 1) pi-units.
long wrap_pi(long angle) {
    long r = angle & 0xffffffffL;
    if (r >= (1L << 31)) r -= (1L << 32);
    return r;
}

// cordic.rs sin_cos_pi. Writes sin, then cos. Saturates only the outputs.
void sin_cos_pi(long angle, thread long* sin_out, thread long* cos_out) {
    long a = wrap_pi(angle);
    if (a == 0) {
        *sin_out = 0;
        *cos_out = kQOne;
        return;
    }
    if (a == -kQOne) {
        *sin_out = 0;
        *cos_out = -kQOne;
        return;
    }
    if (a == (1L << 30)) {
        *sin_out = kQOne;
        *cos_out = 0;
        return;
    }
    if (a == -(1L << 30)) {
        *sin_out = -kQOne;
        *cos_out = 0;
        return;
    }
    // LIFT = 1 << 29 (cordic.rs:22). ONE_60 = 1 << 60 (cordic.rs:25).
    Wide z = wide_shl(wide_from_i64(a), 29u);
    Wide half_turn = wide_from_i64(1L << 59);
    Wide one60 = wide_from_i64(1L << 60);
    int sgn = 1;
    if (wide_cmp(z, half_turn) > 0) {
        z = wide_sub(z, one60);
        sgn = -1;
    } else if (wide_cmp(z, wide_neg(half_turn)) < 0) {
        z = wide_add(z, one60);
        sgn = -1;
    }
    Wide x = wide_from_i64(kCircularGain);
    Wide y = wide_from_i64(0);
#pragma clang loop unroll(disable)
    for (uint i = 0; i < 48u; ++i) {
        Wide xs = wide_asr(x, i);
        Wide ys = wide_asr(y, i);
        if (wide_cmp(z, wide_from_i64(0)) >= 0) {
            x = wide_sub(x, ys);
            y = wide_add(y, xs);
            z = wide_sub(z, wide_from_i64(kAtanPi[i]));
        } else {
            x = wide_add(x, ys);
            y = wide_sub(y, xs);
            z = wide_add(z, wide_from_i64(kAtanPi[i]));
        }
    }
    Wide sy = sgn < 0 ? wide_neg(y) : y;
    Wide sx = sgn < 0 ? wide_neg(x) : x;
    *sin_out = sat_i64(wide_asr(sy, 29u));
    *cos_out = sat_i64(wide_asr(sx, 29u));
}

// kernel.rs phi_q (lines 336-348). coeff is q(sqrt(c_m)), m_q is q(1)..q(degree).
bool build_phi(uint degree, long phase, long pi, device const long* coeff, device const long* m_q,
               thread long* phi) {
    phi[0] = coeff[0];
#pragma clang loop unroll(disable)
    for (uint m = 1; m <= degree; ++m) {
        long ang = 0;
        if (!checked_mul(m_q[m - 1u], phase, &ang)) return false;
        long s = 0;
        long c = 0;
        sin_cos_pi(saturating_div(ang, pi), &s, &c);
        long fc = 0;
        long fs = 0;
        if (!checked_mul(coeff[m], c, &fc)) return false;
        if (!checked_mul(coeff[m], s, &fs)) return false;
        phi[2u * m - 1u] = fc;
        phi[2u * m] = fs;
    }
    return true;
}

kernel void torus_q(device long* state [[buffer(0)]], device const long* coeff [[buffer(1)]],
                    device const long* m_q [[buffer(2)]], device const long* inputs [[buffer(3)]],
                    device const int* enable [[buffer(4)]], device long* readout [[buffer(5)]],
                    device int* status [[buffer(6)]], constant Params* params [[buffer(7)]],
                    uint sid [[thread_position_in_grid]]) {
    if (sid >= params->batch) return;
    if (enable[sid] == 0) return;
    if (params->degree == 0u || params->degree > kMaxDegree || params->width != 2u * params->degree + 1u ||
        params->width > kMaxWidth) {
        status[sid] = 3;
        return;
    }
    uint width = params->width;
    uint base = sid * (2u * width + 2u);
    long z[65];
    long s[65];
    long phi[65];
    for (uint i = 0; i < width; ++i) {
        z[i] = state[base + i];
        s[i] = state[base + width + i];
    }
    long w = state[base + 2u * width];
    long wv = state[base + 2u * width + 1u];

    if (params->mode == 1u) {
        // kernel.rs readout_q: empty before phi, then checked products, then div.
        if (w <= 0) {
            status[sid] = 2;
            return;
        }
        if (!build_phi(params->degree, inputs[sid], params->pi, coeff, m_q, phi)) {
            status[sid] = 1;
            return;
        }
        long acc_z = 0;
        long acc_n = 0;
        if (!checked_mul(params->keep_or_eps, w, &acc_z) || !checked_mul(params->keep_or_eps, wv, &acc_n)) {
            status[sid] = 1;
            return;
        }
        for (uint i = 0; i < width; ++i) {
            long p = 0;
            if (!checked_mul(phi[i], z[i], &p) || !checked_add(acc_z, p, &acc_z)) {
                status[sid] = 1;
                return;
            }
            if (!checked_mul(phi[i], s[i], &p) || !checked_add(acc_n, p, &acc_n)) {
                status[sid] = 1;
                return;
            }
        }
        if (acc_z <= 0) {
            status[sid] = 2;
            return;
        }
        readout[sid] = saturating_div(acc_n, acc_z);
        status[sid] = 0;
        return;
    }

    long wq = inputs[sid * 3u];
    long phase = inputs[sid * 3u + 1u];
    long vq = inputs[sid * 3u + 2u];
    if (!build_phi(params->degree, phase, params->pi, coeff, m_q, phi)) {
        status[sid] = 1;
        return;
    }
    long nz[65];
    long ns[65];
    long keep = params->keep_or_eps;
    for (uint i = 0; i < width; ++i) {
        long kept = 0;
        long wf = 0;
        long wf_v = 0;
        if (!checked_mul(z[i], keep, &kept) || !checked_mul(wq, phi[i], &wf) || !checked_add(kept, wf, &nz[i])) {
            status[sid] = 1;
            return;
        }
        if (!checked_mul(s[i], keep, &kept) || !checked_mul(wf, vq, &wf_v) || !checked_add(kept, wf_v, &ns[i])) {
            status[sid] = 1;
            return;
        }
    }
    long new_w = 0;
    long new_wv = 0;
    long t = 0;
    long wv_add = 0;
    if (!checked_mul(w, keep, &t) || !checked_add(t, wq, &new_w)) {
        status[sid] = 1;
        return;
    }
    if (!checked_mul(wv, keep, &t) || !checked_mul(wq, vq, &wv_add) || !checked_add(t, wv_add, &new_wv)) {
        status[sid] = 1;
        return;
    }
    for (uint i = 0; i < width; ++i) {
        state[base + i] = nz[i];
        state[base + width + i] = ns[i];
    }
    state[base + 2u * width] = new_w;
    state[base + 2u * width + 1u] = new_wv;
    status[sid] = 0;
}
