"""Decision-math tests, including brute-force optimality checks."""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c2f import config, decide  # noqa: E402
from c2f.models import Posterior  # noqa: E402


def mk(mu_eur: float, sigma_log: float, p_covered: float = 1.0) -> Posterior:
    return Posterior(index=1, mu_log=math.log(mu_eur), sigma_log=sigma_log,
                     p_covered=p_covered)


# ------------------------------------------------------------------------- b
def test_accept_limit_is_the_33rd_percentile():
    post = mk(100.0, 0.30)
    b = decide.optimal_accept_limit(post)
    # By construction S(b) must equal the 2/3 threshold.
    assert abs(post.survival(b) - config.ACCEPT_PROB_THRESHOLD) < 1e-6
    # And that lands BELOW the median - the counterintuitive part.
    assert b < post.median
    assert abs(b - 100.0 * math.exp(-0.4307 * 0.30)) < 0.5


def test_accept_limit_below_point_estimate_for_all_sigmas():
    for sigma in (0.05, 0.2, 0.5, 0.9, 1.2):
        post = mk(250.0, sigma)
        assert decide.optimal_accept_limit(post) < post.median


def test_accept_limit_collapses_when_probably_uncovered():
    # If the item is probably not covered, t is probably 0, so accept nothing.
    post = mk(100.0, 0.3, p_covered=0.2)
    assert decide.optimal_accept_limit(post) == 0.0


def test_accept_limit_is_brute_force_optimal():
    """No other b beats b* against a Monte-Carlo draw of t and incoming charges."""
    rng = random.Random(7)
    post = mk(200.0, 0.35)
    draws = []
    for _ in range(20000):
        t = math.exp(post.mu_log + post.sigma_log * rng.gauss(0, 1))
        # Opponents charge somewhere around the same posterior.
        opp_a = math.exp(post.mu_log + post.sigma_log * rng.gauss(0, 1))
        draws.append((t, opp_a))

    def cost_of(b: float) -> float:
        tot = 0.0
        for t, opp_a in draws:
            _, c = decide.realised_payoff(0.0, b, t, opp_a, 0.0)
            tot += c
        return tot

    b_star = decide.optimal_accept_limit(post)
    base = cost_of(b_star)
    for mult in (0.5, 0.7, 0.85, 1.15, 1.4, 2.0, 4.0):
        assert cost_of(b_star * mult) >= base * 0.999, f"b*{mult} beat b*"


# ------------------------------------------------------------------------- a
def test_charge_maximises_revenue_on_a_fine_grid():
    post = mk(300.0, 0.4)
    a_star, rev = decide.optimal_charge(post, n_opponents=16)
    for mult in (0.25, 0.5, 0.75, 0.9, 1.1, 1.25, 1.5, 2.0, 3.0):
        alt = decide.expected_revenue(a_star * mult, post, 16)
        assert alt <= rev * 1.0001, f"a*{mult} gave {alt:.1f} > {rev:.1f}"


def test_charge_never_exceeds_the_median():
    """Clamped at z = 0 - we never charge above our own best guess of t.

    Left unclamped, argmax a*S(a) for a lognormal solves Mills(z) = 1/sigma,
    which turns positive above sigma ~= 0.8 and would have us charging above the
    median on the strength of the right tail alone.
    """
    for sigma in (0.05, 0.2, 0.4, 0.8, 1.2):
        post = mk(300.0, sigma)
        a, _ = decide.optimal_charge(post, 16)
        assert a <= post.median * 1.0001, f"sigma={sigma} charged above median"


def test_success_probability_falls_as_uncertainty_rises():
    """The honest invariant: less certainty -> lower chance the charge is fair.

    Note a*/median is NOT monotonic in sigma, so do not assert on it.
    """
    # CHARGE_UPLIFT breaks strict monotonicity below sigma ~= 0.15: there the
    # posterior is tight enough that the uplifted charge runs up against the
    # median clamp (a/median = 0.95 at sigma 0.08 vs 0.89 at 0.15), so the
    # sharpest case lands fair slightly LESS often than the next one. That is
    # the intended trade - being confident is what earns the right to charge
    # near your own median - and it touches ~5% of live items. The safety
    # property that must not break is a <= median, which
    # test_charge_never_exceeds_median covers at every sigma.
    probs = []
    for sigma in (0.15, 0.2, 0.4, 0.8):
        post = mk(300.0, sigma)
        a, _ = decide.optimal_charge(post, 16)
        probs.append(post.survival(a))
    assert probs == sorted(probs, reverse=True), probs
    # CHARGE_UPLIFT deliberately trades fair-landing probability on sharp
    # posteriors for margin (the field sat at charge/floor ~1.00 with a similar
    # fraud rate while we sat at 0.75, and under-charging forfeits 591k across
    # the corpus against 315k forfeited to over-charging). This bound was 0.95
    # pre-uplift and 0.85 at uplift 1.05.
    assert probs[0] > 0.75
    assert probs[-1] <= 0.55  # a vague one is close to a coin flip


def test_charge_rises_when_opponents_accept_fraud():
    """The fraud-upside term should push a up, never down."""
    post = mk(300.0, 0.4)
    a_none, _ = decide.optimal_charge(post, 16, accept_curve=None)
    a_sloppy, _ = decide.optimal_charge(post, 16, accept_curve=lambda a: 0.35)
    assert a_sloppy >= a_none


def test_uncovered_item_charges_nothing_when_certain():
    post = mk(100.0, 0.3, p_covered=0.0)
    a, _ = decide.optimal_charge(post, 16)
    assert a == 0.0


# ------------------------------------------------------- payoff table itself
def test_payoff_table_matches_the_handout_worked_example():
    """The three-team example from GAME_DESCRIPTION.md, t = 100."""
    t = 100.0
    alpha = (100.0, 130.0)
    beta = (150.0, 90.0)
    delta = (100.0, 110.0)

    def net(me, others):
        inc = cost = 0.0
        for o in others:
            i, c = decide.realised_payoff(me[0], me[1], t, o[0], o[1])
            inc += i
            cost += c
        return inc, cost, inc - cost

    assert net(alpha, [beta, delta]) == (200.0, 100.0, 100.0)
    assert net(delta, [alpha, beta]) == (200.0, 100.0, 100.0)
    assert net(beta, [alpha, delta]) == (0.0, 300.0, -300.0)


def test_fair_charge_is_paid_even_when_rejected():
    """The key asymmetry: a <= t pays regardless of the opponent limit."""
    inc, _ = decide.realised_payoff(a=80.0, b=0.0, t=100.0, opp_a=0.0, opp_b=0.0)
    assert inc == 80.0          # opponent b = 0 rejected us, we are paid anyway


def test_overcharging_costs_the_issuer_nothing_directly():
    inc, _ = decide.realised_payoff(a=500.0, b=0.0, t=100.0, opp_a=0.0, opp_b=0.0)
    assert inc == 0.0           # forfeited, but no negative term


# ------------------------------------------------------------- end-to-end
def test_decide_produces_valid_api_payload():
    post = mk(180.0, 0.35, p_covered=0.9)
    d = decide.decide(post, 16)
    payload = d.to_api()
    assert payload["index"] == 1
    assert payload["charge_price"] >= 0 and math.isfinite(payload["charge_price"])
    assert payload["acceptance_limit"] >= 0 and math.isfinite(payload["acceptance_limit"])


def test_our_strategy_beats_the_field_in_simulation():
    """Simulated tournament against the archetypes seen on the real leaderboard.

    Crucially each player prices off its OWN noisy estimate of t rather than a
    fixed quantile, so a realistic mix of fair and fraudulent charges arrives -
    which is the regime our low-b rule is built for. On the live leaderboard 57
    of 98 non-zero charges were fraudulent, so this is the honest setup.
    """
    rng = random.Random(11)
    sigma = 0.4          # each team's uncertainty about t
    post = mk(200.0, sigma)
    a_us = decide.optimal_charge(post, 16)[0]
    b_us = decide.optimal_accept_limit(post)

    def strategy(name: str, est: float) -> tuple[float, float]:
        """(a, b) given this player's own point estimate of t."""
        p = Posterior(index=1, mu_log=math.log(est), sigma_log=sigma)
        if name == "us":
            return decide.optimal_charge(p, 16)[0], decide.optimal_accept_limit(p)
        if name == "do_nothing":
            return 0.0, 0.0
        if name == "timid":
            return p.quantile(0.10), p.quantile(0.10)
        if name == "greedy":
            return p.quantile(0.95), p.quantile(0.95)
        if name == "brief_original":
            # The original brief: a = t_hat - 0.5*sigma, b = t_hat + 1.5*sigma.
            return est * math.exp(-0.5 * sigma), est * math.exp(1.5 * sigma)
        raise AssertionError(name)

    names = ["us", "do_nothing", "timid", "greedy", "brief_original"]
    nets = {n: 0.0 for n in names}

    for _ in range(3000):
        t = math.exp(post.mu_log + sigma * rng.gauss(0, 1))
        # Everyone observes t through independent noise of the same width.
        players = {
            n: strategy(n, math.exp(math.log(t) + sigma * rng.gauss(0, 1)))
            for n in names
        }
        for name, me in players.items():
            for oname, opp in players.items():
                if oname == name:
                    continue
                i, c = decide.realised_payoff(me[0], me[1], t, opp[0], opp[1])
                nets[name] += i - c

    ranked = sorted(nets.items(), key=lambda kv: -kv[1])
    assert ranked[0][0] == "us", f"we did not win: {ranked}"
    # The specific claim of this build: our b beats the brief's b.
    assert nets["us"] > nets["brief_original"] * 1.05

    # Unused locals kept meaningful: our own top-level numbers stay sane.
    assert 0 < a_us < post.median and 0 < b_us < post.median
