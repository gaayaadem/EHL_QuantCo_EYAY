"""Learn the correction that maximises income, directly from past brackets.

After each completed game the public oracle gives a bracket lo <= t < hi for most
line items. Pairing those with what we predicted for the same items lets us tune
two global scalars applied to every estimate:

    bias    additive shift of log(t_point)
    spread  multiplier on the model's stated sigma

Why empirical risk minimisation and not a moment match:

Measuring the median residual log(t_obs) - log(t_pred) says the model is almost
unbiased - it puts t_point within ~4% of the bracket centre. That is true and
useless. What we need is not the centre of t but a charge that lands UNDER t,
and the two are very different targets: charging at the centre fails half the
time. So we optimise the thing we actually care about, expected income, over the
historical brackets.

Inflating sigma is deliberately NOT the main lever. For a lognormal, argmax
a*S(a) solves Mills(z) = 1/sigma, so z* rises toward 0 as sigma grows - a wider
posterior pulls the charge back UP toward the median on the strength of the
right tail. That tail is a modelling artifact, so widening sigma backfires here.
A direct shift is the honest control.

t is modelled as log-uniform inside its bracket; one-sided [lo, inf) brackets get
a bounded upper end so an unknown ceiling cannot dominate the objective.
"""
from __future__ import annotations

import math
import sqlite3

from c2f import config

#: Used until we have enough paired observations. Derived on games 4-7
#: (40 line items): expected income 28.6k at (0, 1.0) vs 58.1k at (-0.4, 1.0).
#: We take a deliberately softer shift than the raw optimum to avoid overfitting
#: 40 points, and let ERM move it once real data accumulates.
DEFAULT_BIAS = -0.30
DEFAULT_SPREAD = 1.30

MIN_PAIRS_FOR_ERM = 25
ONE_SIDED_MULT = 1.6      # for [lo, inf), treat t as log-uniform on [lo, 1.6*lo]

_BIAS_GRID = [-0.8, -0.7, -0.6, -0.5, -0.45, -0.4, -0.35, -0.3, -0.25, -0.2, -0.1, 0.0]
_SPREAD_GRID = [1.0, 1.15, 1.3, 1.5, 1.8]


def pairs(conn: sqlite3.Connection) -> list[tuple[float, float, float, float | None]]:
    """(t_point, qty, bracket_lo, bracket_hi) for every item we priced and observed.

    t_point is recovered from the stored decision, which recorded t_hat = the
    posterior mean including the coverage probability.
    """
    # p_covered was added after games 7-8 were recorded; rows without it cannot
    # be reconstructed into a conditional median, and fitting on them silently
    # double-counts coverage doubt. Excluded rather than approximated.
    rows = conn.execute(
        """
        SELECT s.t_hat, s.sigma_log, s.p_covered, b.lo, b.hi
        FROM submissions s JOIN brackets b
          ON s.game_id = b.game_id AND s.idx = b.idx
        WHERE s.stage IN ('refined', 'fast') AND s.t_hat > 0
          AND s.p_covered IS NOT NULL
        GROUP BY s.game_id, s.idx
        """
    ).fetchall()
    out = []
    for r in rows:
        # t_hat is the coverage-weighted mean; the bias shifts the CONDITIONAL
        # median, so divide the coverage atom back out. Mixing the two
        # double-counts coverage doubt and makes the fit meaningless.
        p_cov = r["p_covered"] if r["p_covered"] else 1.0
        median = r["t_hat"] / max(p_cov, 1e-6)
        out.append((median, r["sigma_log"] or 0.55, r["lo"], r["hi"]))
    return out


def _p_fair(a: float, lo: float, hi: float | None) -> float:
    """P(t >= a) with t log-uniform inside the recovered bracket."""
    if hi is None:
        hi = max(lo * ONE_SIDED_MULT, lo + 1e-9)
    lo = max(lo, 1e-6)
    if a <= lo:
        return 1.0
    if a >= hi:
        return 0.0
    return (math.log(hi) - math.log(a)) / (math.log(hi) - math.log(lo))


def _income(rows, bias: float, spread: float, n_opp: int = 16) -> float:
    """Expected income over the historical items at this setting."""
    from c2f.decide import optimal_charge
    from c2f.models import Posterior

    total = 0.0
    for pred, sigma, lo, hi in rows:
        if pred <= 0:
            continue
        sig = min(max(sigma * spread, config.MIN_SIGMA_LOG), config.MAX_SIGMA_LOG)
        post = Posterior(index=1, mu_log=math.log(pred) + bias, sigma_log=sig)
        a, _ = optimal_charge(post, n_opp)
        total += n_opp * a * _p_fair(a, lo, hi)
    return total


def current(conn: sqlite3.Connection) -> tuple[float, float]:
    """(bias, spread) for valuate.to_posterior."""
    rows = pairs(conn)
    if len(rows) < MIN_PAIRS_FOR_ERM:
        return DEFAULT_BIAS, DEFAULT_SPREAD

    best = (DEFAULT_BIAS, DEFAULT_SPREAD)
    best_val = -1.0
    for bias in _BIAS_GRID:
        for spread in _SPREAD_GRID:
            val = _income(rows, bias, spread)
            if val > best_val:
                best_val, best = val, (bias, spread)

    # Shrink toward the default while the sample is still small, so one odd
    # round cannot swing the whole strategy.
    w = min(1.0, len(rows) / 120.0)
    bias = w * best[0] + (1 - w) * DEFAULT_BIAS
    spread = w * best[1] + (1 - w) * DEFAULT_SPREAD
    return round(bias, 3), round(spread, 3)


def report(conn: sqlite3.Connection) -> str:
    rows = pairs(conn)
    if not rows:
        return f"calibration: no paired rows yet; using defaults ({DEFAULT_BIAS}, {DEFAULT_SPREAD})"
    b, s = current(conn)
    base = _income(rows, 0.0, 1.0)
    tuned = _income(rows, b, s)
    mode = "ERM" if len(rows) >= MIN_PAIRS_FOR_ERM else "default (too few pairs)"
    return (
        f"calibration [{mode}]: n={len(rows)} bias={b:+.3f} spread={s:.2f} | "
        f"expected income {base:.0f} -> {tuned:.0f} "
        f"({(tuned / base - 1) * 100:+.0f}%)" if base > 0 else
        f"calibration [{mode}]: n={len(rows)} bias={b:+.3f} spread={s:.2f}"
    )
