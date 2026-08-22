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
BIAS_CAP = 0.25    # never trust the fit to charge >1.28x the model estimate
BIAS_FLOOR = -0.45

#: Hard cap on the sigma multiplier. THIS MATTERS MORE THAN IT LOOKS.
#: _income() below scores the CHARGE side only. A wide sigma is nearly free for
#: `a` (which is clamped at the conditional median anyway) but it pushes `b`
#: down hard, because b is the 33rd percentile and b = median*exp(-0.43*sigma).
#: With no cap the fit drifted to spread 2.24, which put our acceptance limit at
#: 0.37x the proven floor while the field charges ~0.65x - so we wrongly
#: rejected almost every fair claim and paid the 1.5x penalty on each. In game
#: 34 that made our cost (44,800) EXCEED our income (37,736).
#: Measured over 233 items: capping spread at 1.2 moves b from 0.37 to 0.67 of
#: the floor and RAISES charge income 6.6%, for +3pp fraud rate.
SPREAD_CAP = 1.25
ONE_SIDED_MULT = 1.35     # for [lo, inf): grounded in the observed two-sided
#: hi/lo median (1.34). At 1.6 the ERM objective chased phantom one-sided upside
#: and recommended charging ABOVE the proven-fair floor (a/t_floor ~ 1.28). 1.35
#: keeps it honest: it credits only the upside two-sided brackets actually show.

#: Increments applied ON TOP of the calibration already in force, not absolutes.
#: Extended to +0.6: with 70 paired rows the ERM optimum was pinned at the old
#: +0.4 ceiling, i.e. the grid was hiding how conservative we still are. The
#: live data (we charge 0.53x the t-floor vs the field's 0.67x) says the headroom
#: is real, and overcharging carries no penalty, so let ERM reach for it.
_BIAS_DELTA_GRID = [-0.4, -0.3, -0.2, -0.15, -0.1, -0.05, 0.0,
                    0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6]
#: Must reach far enough DOWN that SPREAD_CAP is inside the searched region.
#: With applied_spread ~2.1 a floor of 0.8 could only reach 1.69, so the fit
#: optimised bias for a spread the clamp then took away.
_SPREAD_DELTA_GRID = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4]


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
        WHERE s.stage IN ('refined', 'fast', 'ensemble') AND s.t_hat > 0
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


def applied(conn: sqlite3.Connection) -> tuple[float, float]:
    """The calibration that was actually in force when those rows were made.

    The stored median already has that bias baked in, so an ERM fit over these
    rows measures an INCREMENT on top of it, not an absolute correction.
    Returning the increment as if it were absolute silently double-applies it.
    """
    row = conn.execute(
        """
        SELECT AVG(calib_bias) b, AVG(calib_spread) s
        FROM (SELECT calib_bias, calib_spread FROM submissions s
              JOIN brackets br ON s.game_id = br.game_id AND s.idx = br.idx
              WHERE s.stage IN ('refined','fast','ensemble')
                AND s.p_covered IS NOT NULL AND s.calib_bias IS NOT NULL
              GROUP BY s.game_id, s.idx)
        """
    ).fetchone()
    if row is None or row["b"] is None:
        return DEFAULT_BIAS, DEFAULT_SPREAD
    return float(row["b"]), float(row["s"] or 1.0)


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

    ab_probe, asp_probe = applied(conn)
    # These grids are INCREMENTS on the calibration already baked into `rows`.
    best_d = (0.0, 1.0)
    best_val = -1.0
    for d_bias in _BIAS_DELTA_GRID:
        for d_spread in _SPREAD_DELTA_GRID:
            # Clamp inside the loop: the fit must see the spread that will
            # actually be applied, otherwise bias is tuned against a fiction.
            eff = min(max(asp_probe * d_spread, 1.0), SPREAD_CAP) / max(asp_probe, 1e-6)
            val = _income(rows, d_bias, eff)
            if val > best_val:
                best_val, best_d = val, (d_bias, eff)

    base_bias, base_spread = applied(conn)
    absolute = (base_bias + best_d[0], base_spread * best_d[1])

    # Shrink toward the default while the sample is still small, so one odd
    # round cannot swing the whole strategy.
    w = min(1.0, len(rows) / 90.0)
    bias = w * absolute[0] + (1 - w) * DEFAULT_BIAS
    spread = w * absolute[1] + (1 - w) * DEFAULT_SPREAD
    # Hard safety rail: never let the fit push us to charge materially ABOVE the
    # model's own estimate. +0.15 (=exp 1.16x) is the most aggression we trust
    # from a few dozen brackets; below, we allow full conservatism.
    bias = max(BIAS_FLOOR, min(BIAS_CAP, bias))
    spread = min(max(spread, 1.0), SPREAD_CAP)
    return round(bias, 3), round(spread, 3)


def report(conn: sqlite3.Connection) -> str:
    rows = pairs(conn)
    if not rows:
        return f"calibration: no paired rows yet; using defaults ({DEFAULT_BIAS}, {DEFAULT_SPREAD})"
    b, s = current(conn)
    ab, asp = applied(conn)
    # `rows` already carry (ab, asp), so the status quo is the zero increment.
    base = _income(rows, 0.0, 1.0)
    tuned = _income(rows, b - ab, (s / asp) if asp else 1.0)
    mode = "ERM" if len(rows) >= MIN_PAIRS_FOR_ERM else "default (too few pairs)"
    delta = f" | expected income {base:.0f} -> {tuned:.0f} ({(tuned / base - 1) * 100:+.0f}%)" if base > 0 else ""
    return (f"calibration [{mode}]: n={len(rows)} applied=({ab:+.2f},{asp:.2f}) "
            f"-> next=({b:+.3f},{s:.2f}){delta}")
