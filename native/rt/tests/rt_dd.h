// A double-double reference number for the fixed-point tests (about 106 significant bits on every machine).
//
// The FX twins' tests compared against long double, which is 64 significant bits on x86-64 Linux but only 53 on
// Apple arm64 (long double == double there). Their bounds carry the reference's own rounding as 2^-62 / 2^-63 terms,
// so on the M1 the reference was coarser than the thing it checked and the bounds failed by 2^9 to 2^10 (night of
// 2026-12-22 at 17a321ae: test_fx exp2 2.2e-16 against 1.1e-16; test_fx_gdn head step 341x and 914x). The fix is a
// finer reference, not a looser bound: this type is exact to about 2^-104 relative per operation on both machines,
// so the stated bounds hold the same meaning everywhere.
//
// Only what the tests need: construction from a double or an int64 (exact), +, -, * (fma-based two-product),
// / by a double-double (one Newton step), fabs, ldexp, comparison, conversion to double, and exp2 on [0, 1) by
// Taylor series. Algorithms: Dekker 1971 / Knuth TAOCP 4.2.2 (two-sum, two-product), as in the QD library
// (Hida, Li, Bailey 2001).
//
// Provenance: written in this repository (engine thread, 2026-12-22).
#pragma once

#include <cmath>
#include <cstdint>

namespace rtdd {

struct dd {
    double hi = 0, lo = 0;
    dd() = default;
    dd(double h) : hi(h), lo(0) {}  // NOLINT: implicit from double, as long double was
    dd(double h, double l) : hi(h), lo(l) {}
    static dd from_i64(int64_t m) {  // exact: the top 53 bits, then the rest (fits in a double exactly)
        const int64_t top = int64_t(uint64_t(m) & ~uint64_t(0x7ff));
        return dd(double(top), double(m - top)).norm();
    }
    dd norm() const {
        const double s = hi + lo;
        return dd(s, lo - (s - hi));
    }
    explicit operator double() const { return hi + lo; }
};

inline dd two_sum(double a, double b) {
    const double s = a + b, bb = s - a;
    return dd(s, (a - (s - bb)) + (b - bb));
}
inline dd two_prod(double a, double b) {
    const double p = a * b;
    return dd(p, std::fma(a, b, -p));
}
inline dd operator+(dd a, dd b) {
    dd s = two_sum(a.hi, b.hi);
    const dd t = two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = s.norm();
    s.lo += t.lo;
    return s.norm();
}
inline dd operator-(dd a) { return dd(-a.hi, -a.lo); }
inline dd operator-(dd a, dd b) { return a + (-b); }
inline dd operator*(dd a, dd b) {
    dd p = two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return p.norm();
}
inline dd operator/(dd a, dd b) {
    const double q1 = a.hi / b.hi;
    const dd r = a - b * dd(q1);
    const double q2 = r.hi / b.hi;
    const dd r2 = r - b * dd(q2);
    return (dd(q1) + dd(q2)) + dd(r2.hi / b.hi);
}
inline dd& operator+=(dd& a, dd b) { return a = a + b; }
inline bool operator<(dd a, dd b) { return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo); }
inline bool operator>(dd a, dd b) { return b < a; }
inline bool operator<=(dd a, dd b) { return !(b < a); }
inline dd fabs(dd a) { return a.hi < 0 || (a.hi == 0 && a.lo < 0) ? -a : a; }
inline dd ldexp(dd a, int e) { return dd(std::ldexp(a.hi, e), std::ldexp(a.lo, e)); }
inline dd max(dd a, dd b) { return a < b ? b : a; }

// ln 2 to 107 bits: 0x1.62e42fefa39efp-1 + 0x1.abc9e3b39803fp-56 (QD's dd_real::_log2).
inline dd ln2() { return dd(0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56); }

// 2^x for x in [0, 1): e^(x ln 2) by Taylor series until the term falls below 2^-110 of the sum.
inline dd exp2_unit(dd x) {
    const dd y = x * ln2();
    dd sum(1.0), term(1.0);
    for (int n = 1; n < 60; ++n) {
        term = term * y / dd(double(n));
        sum += term;
        if (std::fabs(term.hi) < std::ldexp(sum.hi, -110)) break;
    }
    return sum;
}

}  // namespace rtdd
