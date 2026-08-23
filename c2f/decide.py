"""Optimal charge price a and acceptance limit b.

Everything here is derived from the official payoff table in GAME_DESCRIPTION.md.
Pure functions, no I/O.

                        | a <= t (fair)          | a > t (fraud)
    ------------------- | ---------------------- | ----------------------
    a <= b  (accepted)  | I pays a, H gets a     | I pays min(a,c), H gets min(a,c)
    a >  b  (rejected)  | I pays 1.5a, H gets a  | I pays 0,  H gets 0

Two consequences drive the whole strategy:

1.  As issuer H, if a <= t you are paid a by EVERY opponent regardless of what
    they do - rejection does not stop you being paid. There is NO penalty for
    overcharging either; a > t merely forfeits the income. So the issuer problem
    is a clean one-dimensional maximisation with a hard cliff at t.

2.  As insurer I, wrongly rejecting costs only an extra 0.5a, whereas wrongly
    accepting costs the full a. Rejection is cheap, so b belongs BELOW the point
    estimate of t - at the 33rd percentile, not above it.
"""
from __future__ import annotations

import math

from c2f import config
from c2f.models import Decision, Posterior


# --------------------------------------------------------------------- b
def optimal_accept_limit(post: Posterior) -> float:
    """b* = the largest a we would still accept.

    Accept iff  E[cost | accept] < E[cost | reject]:
        E[cost | accept] = S(a)*a + (1 - S(a)) * min(a, c)  ~= a
        E[cost | reject] = S(a) * (1 + PENALTY) * a
    so accept iff  S(a) > 1 / (1 + PENALTY) = 2/3.

    S is decreasing, so the accept region is an interval [0, b*] and a threshold
    rule really is optimal. b* is therefore the quantile where S(b) = 2/3, i.e.
    the (1 - 2/3) = 33rd percentile of the posterior for t.

    Slight conservatism: we ignore the min(a, c) cap, which would make accepting
    marginally cheaper for very large a and thus push b* up a little. Ignoring it
    biases us toward rejecting, which is the cheaper error.
    """
    q = 1.0 - config.ACCEPT_PROB_THRESHOLD
    return max(0.0, post.quantile(q))


# --------------------------------------------------------------------- a
def expected_revenue(
    a: float,
    post: Posterior,
    n_opponents: int,
    accept_frac: float = 0.0,
    cap: float | None = None,
) -> float:
    """Expected income from charging a, summed over all opponents.

        R(a) = N * a * S(a)                      <- paid by everyone when fair
             + N * min(a,c) * (1 - S(a)) * f(a)  <- sloppy acceptors when fraud

    where f(a) is the fraction of opponents whose b >= a. The first term
    dominates; the second is a genuine bonus because several teams have accepted
    double-digit numbers of fraudulent charges.
    """
    if a <= 0.0:
        return 0.0
    s = post.survival(a)
    fair = n_opponents * a * s
    payout = a if cap is None else min(a, cap)
    fraud = n_opponents * payout * (1.0 - s) * accept_frac
    return fair + fraud


def optimal_charge(
    post: Posterior,
    n_opponents: int = config.N_OPPONENTS_DEFAULT,
    accept_curve=None,
) -> tuple[float, float]:
    """a* = argmax expected_revenue(a). Returns (a*, expected revenue at a*).

    Grid search in log space over the conditional posterior. Robust and fast -
    the objective is not concave once the fraud-acceptance term is included, so
    a solver would be fragile where a grid simply is not.

    `accept_curve` is an optional callable a -> fraction of opponents with
    b >= a, estimated from the public transaction history.
    """
    if post.p_covered <= 0.0:
        return 0.0, 0.0

    lo_z, hi_z = config.CHARGE_GRID_LO_Z, config.CHARGE_GRID_HI_Z
    best_a, best_r = 0.0, 0.0
    for i in range(config.CHARGE_GRID_N):
        z = lo_z + (hi_z - lo_z) * i / (config.CHARGE_GRID_N - 1)
        a = math.exp(post.mu_log + z * post.sigma_log)
        f = accept_curve(a) if accept_curve is not None else 0.0
        r = expected_revenue(a, post, n_opponents, accept_frac=f)
        if r > best_r:
            best_a, best_r = a, r
    # Walk the charge toward the proven-floor level the field supports, without
    # ever crossing the conditional median (the same rail the grid enforces).
    best_a = min(best_a * config.CHARGE_UPLIFT, math.exp(post.mu_log))
    return best_a, best_r


# ---------------------------------------------------------------- combined
def decide(
    post: Posterior,
    n_opponents: int = config.N_OPPONENTS_DEFAULT,
    accept_curve=None,
    stage: str = "fast",
    calib: tuple[float, float] = (0.0, 1.0),
) -> Decision:
    a, rev = optimal_charge(post, n_opponents, accept_curve)
    b = optimal_accept_limit(post)
    s_at_a = post.survival(a)
    return Decision(
        index=post.index,
        charge_price=a,
        acceptance_limit=b,
        t_hat=post.p_covered * post.median,
        sigma_log=post.sigma_log,
        p_covered=post.p_covered,
        stage=stage,  # type: ignore[arg-type]
        calib_bias=calib[0],
        calib_spread=calib[1],
        rationale=(
            f"cat={post.category} qty={post.qty:g} "
            f"P(t>=a)={s_at_a:.2f} E[rev]={rev:.0f} p_cov={post.p_covered:.2f}"
        ),
    )


# ------------------------------------------------------- evaluation helpers
def realised_payoff(a: float, b: float, t: float, opp_a: float, opp_b: float,
                    cap: float | None = None) -> tuple[float, float]:
    """Exact payoff of one bilateral matchup, straight from the rules table.

    Returns (income, cost) for US against one opponent, where we issue `a` into
    their limit `opp_b`, and review their `opp_a` with our `b`.
    """
    c = cap if cap is not None else config.CAP_MULTIPLE * t
    # We issue.
    if a <= t:
        income = a                                   # paid whether or not they accept
    else:
        income = min(a, c) if a <= opp_b else 0.0
    # We review.
    if opp_a <= t:
        cost = opp_a if opp_a <= b else opp_a * (1.0 + config.LAWYER_PENALTY_RATE)
    else:
        cost = min(opp_a, c) if opp_a <= b else 0.0
    return income, cost
