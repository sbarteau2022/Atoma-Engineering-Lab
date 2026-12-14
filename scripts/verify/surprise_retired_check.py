"""Checks of ONE_MIND.md section 3.7.1, lemma L7a: the probability the regulator's own state
gives to a verify outcome, and the surprise one observation retires.

Provenance: written for this repository. The update rules are copied in arithmetic from
crates/om-regulator/src/observe.rs (observe_spec and observe_return_detail, Wilder window 22).
Consumer: the lemma cites this file's output, committed at
evidence/regulator/surprise-retired/linux-x86_64/check.txt. Run: python3 -B this_file.

Reference only, outside the model boundary. It uses + - * / and math.exp, math.log; every
claim below is a bounded claim, none is bit-exact. The fixed-point path is packet P7-01's.
"""
import math
import sys

WILDER = 22.0


def predictive(mu, b, drafted):
    """p(A | mu, b, D) for A = 0..D: proportional to exp(-|A/D - mu| / b)."""
    w = [math.exp(-abs(a / drafted - mu) / b) for a in range(drafted + 1)]
    z = math.fsum(w)
    return [x / z for x in w]


def step(mu, b, drafted, accepted):
    """One observation by the law as coded. Returns (mu', b')."""
    q = accepted / drafted
    e = q - mu
    return mu + e / WILDER, b + (abs(e) - b) / WILDER


def retired(mu, b, drafted, accepted):
    """Surprise of the outcome under the state before, minus under the state after, in nats."""
    before = -math.log(predictive(mu, b, drafted)[accepted])
    mu1, b1 = step(mu, b, drafted, accepted)
    after = -math.log(predictive(mu1, b1, drafted)[accepted])
    return before - after, mu1, b1


RESULTS = []


def check(name, ok, detail):
    RESULTS.append(ok)
    print("[%s] %s: %s" % ("PASS" if ok else "FAIL", name, detail))


def main():
    # S1 the predictive is a probability over the outcomes that can happen.
    worst = 0.0
    for drafted in (1, 2, 4, 8, 16, 32):
        for mu in (0.0, 0.13, 0.5, 0.9649, 1.0):
            for b in (1e-3, 0.02, 0.2, 1.0, 5.0):
                p = predictive(mu, b, drafted)
                worst = max(worst, abs(math.fsum(p) - 1.0))
                assert all(0.0 <= x <= 1.0 for x in p)
    check("S1 sums to one over A = 0..D", worst < 1e-12, "largest deviation %.3g" % worst)

    # S2 maximum entropy. Among distributions on the grid with the same mean absolute
    # deviation about mu, none has more entropy than the exponential family member.
    # Checked against 2,000 perturbations that keep both constraints.
    drafted, mu, b = 8, 0.6, 0.15
    p = predictive(mu, b, drafted)
    dev = [abs(a / drafted - mu) for a in range(drafted + 1)]
    h0 = -math.fsum(x * math.log(x) for x in p)
    state = 12345
    higher = 0
    tried = 0
    for _ in range(2000):
        v = []
        for _ in range(drafted + 1):
            state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
            v.append((state >> 11) / float(1 << 53) - 0.5)
        # project v onto the directions that change neither the total nor the mean deviation
        ones = [1.0] * (drafted + 1)
        n1 = math.fsum(x * x for x in ones)
        a1 = math.fsum(x * y for x, y in zip(v, ones)) / n1
        v = [x - a1 for x in v]
        d2 = [x - math.fsum(dev) / (drafted + 1) for x in dev]
        n2 = math.fsum(x * x for x in d2)
        a2 = math.fsum(x * y for x, y in zip(v, d2)) / n2
        v = [x - a2 * y for x, y in zip(v, d2)]
        scale = 0.2 * min(p) / max(abs(x) for x in v)
        r = [x + scale * y for x, y in zip(p, v)]
        assert abs(math.fsum(r) - 1.0) < 1e-12
        assert abs(math.fsum(x * y for x, y in zip(r, dev)) - math.fsum(x * y for x, y in zip(p, dev))) < 1e-12
        tried += 1
        if -math.fsum(x * math.log(x) for x in r) > h0 + 1e-13:
            higher += 1
    check("S2 no constrained perturbation has more entropy", higher == 0, "%d of %d higher" % (higher, tried))

    # S3 a repeating loop: the same outcome every step. What is retired falls to zero.
    mu, b = 0.5, 0.25
    series = []
    for _ in range(400):
        r, mu, b = retired(mu, b, 8, 6)
        series.append(r)
    check(
        "S3 a loop retires less and less, toward zero",
        series[0] > 0.01 and abs(series[-1]) < 1e-6 and sum(series[300:]) < 1e-4,
        "first %.6f, 100th %.3g, last %.3g nats" % (series[0], series[99], series[-1]),
    )

    # S4 after a settled run, a surprising outcome retires more than the expected one.
    mu, b = 0.5, 0.25
    for _ in range(60):
        _, mu, b = retired(mu, b, 8, 6)
    expected, _, _ = retired(mu, b, 8, 6)
    surprising, _, _ = retired(mu, b, 8, 1)
    check(
        "S4 a surprise retires more than the predicted outcome",
        surprising > 10.0 * max(expected, 1e-12) and surprising > 0.0,
        "predicted %.6f, surprising %.6f nats" % (expected, surprising),
    )

    # S5 sign. Retired surprise is not always positive: the scale moves toward |e| of the old
    # level while the error is taken against the new one. Counted over a grid, not hidden.
    neg = total = 0
    low = 0.0
    for drafted in (4, 8, 16):
        for accepted in range(drafted + 1):
            for mu_i in range(1, 20):
                for b_i in range(1, 30):
                    r, _, _ = retired(mu_i / 20.0, b_i / 40.0, drafted, accepted)
                    total += 1
                    if r < 0.0:
                        neg += 1
                        low = min(low, r)
    check(
        "S5 negative values exist and are small",
        0 < neg < total and low > -0.05,
        "%d of %d negative, least %.6f nats" % (neg, total, low),
    )

    # S6 the gain the ledger takes is a ratio of two probabilities, no logarithm needed.
    mu, b, drafted, accepted = 0.7, 0.1, 8, 3
    r, mu1, b1 = retired(mu, b, drafted, accepted)
    ratio = predictive(mu1, b1, drafted)[accepted] / predictive(mu, b, drafted)[accepted]
    check("S6 e^(retired) equals p_after / p_before", abs(math.exp(r) - ratio) < 1e-12 * ratio,
          "e^s %.12f, ratio %.12f" % (math.exp(r), ratio))

    print("%d checks, %d failed" % (len(RESULTS), RESULTS.count(False)))
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
