#!/usr/bin/env python3
"""TOY mathcore -- stdlib-only reference engine for the kin bridge.

This is NOT the production engine. It exists so the kin skeleton
repo is runnable end-to-end: put this directory on PYTHONPATH
and every core_* builtin that routes through _core() resolves
against these implementations.

    import mathcore   # PYTHONPATH=engine
    mathcore.sharpe([0.01, -0.02, 0.03])
    [python oracle not shipped in this repo -- the toy
    engine remains for reference; kin_native implements
    the core_* surface natively]

Semantics are honest simple versions of the standard statistics
(sharpe, causal moving average/std, gini-style helpers live in
share_core.py). Estate-specific functions that have no generic
meaning [zeta_unfold] refuse loudly rather than fake a result.
"""

import json
import math


def sharpe(r, periods=252.0):
    """annualized-ish sharpe: mean/stdev * sqrt(periods).
    returns None on degenerate input [<2 obs or zero stdev] --
    kin maps non-finite/None honestly."""
    r = [float(x) for x in r]
    if len(r) < 2:
        return None
    m = sum(r) / len(r)
    var = sum((x - m) ** 2 for x in r) / (len(r) - 1)
    sd = math.sqrt(var)
    if sd == 0:
        return None
    out = m / sd * math.sqrt(float(periods))
    return out if math.isfinite(out) else None


def causal_ma(x, k):
    """trailing-k causal moving average [no lookahead]:
    out[i] = mean(x[max(0,i-k+1) .. i])."""
    x = [float(v) for v in x]
    k = max(1, int(k))
    out = []
    for i in range(len(x)):
        lo = max(0, i - k + 1)
        out.append(sum(x[lo:i + 1]) / (i + 1 - lo))
    return out


def causal_std(x, w=252, min_periods=20):
    """trailing-w causal sample stdev; None until min_periods
    observations are inside the window."""
    x = [float(v) for v in x]
    w = max(1, int(w))
    mp = max(1, int(min_periods))
    out = []
    for i in range(len(x)):
        lo = max(0, i - w + 1)
        seg = x[lo:i + 1]
        if len(seg) < mp:
            out.append(None)
            continue
        m = sum(seg) / len(seg)
        var = sum((v - m) ** 2 for v in seg) / (len(seg) - 1)
        out.append(math.sqrt(var))
    return out


def zeta_unfold(gammas):
    """estate-specific transform with no generic meaning.
    the toy engine refuses rather than emit a
    plausible-looking wrong answer."""
    raise ValueError('zeta_unfold: estate-specific, '
                     'not implemented in toy engine')


def emit_row(path, row):
    """append one JSONL ledger row. the production engine
    adds schema gates; the toy is a plain append so organs
    can ledger locally."""
    row = dict(row)
    row.setdefault('t', __import__('time').time())
    try:
        with open(path, 'a') as f:
            f.write(json.dumps(row) + '\n')
    except Exception as ex:
        raise ValueError('emit_row: %s' % ex)
    return True
