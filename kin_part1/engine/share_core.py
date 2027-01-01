#!/usr/bin/env python3
"""TOY share_core -- stdlib-only concentration/fit helpers
for the kin bridge. see engine/mathcore.py for usage.

All functions take plain dicts {key: count} and return
plain python values. Degenerate input returns None or a
safe zero rather than raising, matching the engine-room
convention that organs judge the numbers, not the crash.
"""

import math


def _counts(counts):
    return {str(k): float(v) for k, v in dict(counts).items()
            if float(v) > 0}


def gini(counts):
    """gini coefficient of a count distribution, [0,1)."""
    c = sorted(_counts(counts).values())
    n = len(c)
    if n == 0:
        return None
    total = sum(c)
    if total <= 0:
        return None
    # exact form on sorted ascending x:
    # G = sum((2i - n - 1) * x_i) / (n * sum(x)), i 1-based
    num = sum((2 * (i + 1) - n - 1) * v for i, v in
              enumerate(c))
    return num / (n * total)


def topk_share(counts, k):
    """fraction of total mass in the top-k categories."""
    c = sorted(_counts(counts).values(), reverse=True)
    k = max(0, int(k))
    total = sum(c)
    if total <= 0 or k == 0:
        return 0.0
    return sum(c[:k]) / total


def min_k_for_share(counts, frac=0.5):
    """smallest k such that top-k categories hold >= frac
    of total mass. returns 0 on empty/degenerate input."""
    c = sorted(_counts(counts).values(), reverse=True)
    frac = float(frac)
    total = sum(c)
    if total <= 0 or frac <= 0:
        return 0
    acc, k = 0.0, 0
    for v in c:
        acc += v
        k += 1
        if acc / total >= frac:
            return k
    return k


def _gammq(a, x):
    """regularized upper incomplete gamma Q(a,x)
    [Numerical Recipes gcf/gser]. stdlib-only."""
    if x <= 0:
        return 1.0
    if x < a + 1.0:
        # series for P, return 1-P
        ap, s, delta = a, 1.0 / a, 1.0 / a
        for _ in range(200):
            ap += 1
            delta *= x / ap
            s += delta
            if abs(delta) < abs(s) * 1e-14:
                break
        return max(0.0, min(1.0, 1.0 - s * math.exp(
            -x + a * math.log(x) - math.lgamma(a))))
    # continued fraction for Q
    b, c, d = x + 1 - a, 1e300, 1.0 / (x + 1 - a)
    h = d
    for i in range(1, 200):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return max(0.0, min(1.0,
                        math.exp(-x + a * math.log(x)
                                 - math.lgamma(a)) * h))


def chi2_uniform_pvalue(counts, expected=None):
    """chi-square statistic + p-value against `expected`
    proportions [default: uniform over observed keys].
    returns (chi2, p, dof). p via regularized gamma."""
    c = _counts(counts)
    if not c:
        return (0.0, 1.0, 0)
    ncat = len(c)
    total = sum(c.values())
    if expected:
        e = _counts(expected)
        etotal = sum(e.values())
        exp = {k: e.get(k, 0.0) / etotal * total
               for k in c}
    else:
        exp = {k: total / ncat for k in c}
    chi2, dof = 0.0, 0
    for k, o in c.items():
        e = exp.get(k, 0.0)
        if e <= 0:
            continue
        chi2 += (o - e) ** 2 / e
        dof += 1
    dof = max(0, dof - 1)
    p = _gammq(dof / 2.0, chi2 / 2.0) if dof > 0 else 1.0
    return (chi2, p, dof)
