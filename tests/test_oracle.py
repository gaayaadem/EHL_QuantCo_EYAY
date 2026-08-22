"""Tests for the t-bracket inference. These encode the payoff semantics."""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c2f import oracle  # noqa: E402


def tx(issuer, reviewer, idx, accepted, amount):
    return {"issuer": issuer, "reviewer": reviewer, "line_item_index": idx,
            "accepted": accepted, "amount": amount}


# ------------------------------------------------------- charge recovery
def test_rejected_with_money_means_fair_and_reveals_the_charge():
    """Wrongful reject: the issuer is still paid, so amount == a and a <= t."""
    rows = [tx("A", "B", 1, False, 122.94)]
    got = oracle.recover_charges(rows)
    assert got[(1, "A")] == (122.94, True)


def test_rejected_with_nothing_means_fraud_with_hidden_value():
    """Rightful reject: no money flows, so the charge value is never revealed."""
    rows = [tx("A", "B", 1, False, 0.0)]
    a, is_fair = got = oracle.recover_charges(rows)[(1, "A")]
    assert is_fair is False
    assert math.isnan(a)


def test_accepted_only_is_ambiguous():
    """Everyone accepted: we see min(a,c) but cannot tell which side of t."""
    rows = [tx("A", "B", 1, True, 90.0), tx("A", "C", 1, True, 90.0)]
    a, is_fair = oracle.recover_charges(rows)[(1, "A")]
    assert a == 90.0 and is_fair is None


def test_zero_charge_is_distinguished_from_fraud():
    rows = [tx("A", "B", 1, True, 0.0)]
    assert oracle.recover_charges(rows)[(1, "A")] == (0.0, None)


def test_mixed_accept_and_reject_resolves_to_fair():
    rows = [tx("A", "B", 1, True, 50.0), tx("A", "C", 1, False, 50.0)]
    assert oracle.recover_charges(rows)[(1, "A")] == (50.0, True)


# ------------------------------------------------------------- brackets
def test_bracket_is_sandwiched_by_fair_and_fraud_charges():
    rows = [
        tx("A", "X", 1, False, 310.0),   # fair   -> t >= 310
        tx("B", "X", 1, True, 425.0),    # value known
        tx("B", "Y", 1, False, 0.0),     # fraud  -> t < 425
        tx("C", "X", 1, True, 0.0),      # charged nothing
    ]
    b = oracle.brackets_for_game(1, rows)[0]
    assert b.lo == 310.0
    assert b.hi == 425.0
    assert b.is_two_sided
    assert b.n_fair == 1 and b.n_fraud == 1 and b.n_silent == 1


def test_bracket_is_one_sided_when_nobody_overshot():
    rows = [tx("A", "X", 1, False, 569.16)]
    b = oracle.brackets_for_game(1, rows)[0]
    assert b.lo == 569.16 and b.hi is None
    assert not b.is_two_sided and b.width == float("inf")


def test_inconsistent_bracket_drops_the_upper_bound():
    """A 'fraud' charge below a known-fair one is impossible; prefer no ceiling.

    This happens for real via the accepted-fraud cap, where amount != a.
    """
    rows = [
        tx("A", "X", 1, False, 500.0),   # fair -> t >= 500
        tx("B", "X", 1, True, 100.0),    # value 100
        tx("B", "Y", 1, False, 0.0),     # ruled fraud -> t < 100  (contradiction)
    ]
    b = oracle.brackets_for_game(1, rows)[0]
    assert b.lo == 500.0
    assert b.hi is None, "contradictory ceiling must be dropped, not kept"


def test_uncovered_item_yields_a_zero_floor():
    rows = [tx("A", "X", 1, True, 0.0), tx("B", "X", 1, True, 0.0)]
    b = oracle.brackets_for_game(1, rows)[0]
    assert b.lo == 0.0 and b.n_silent == 2


# ---------------------------------------------------------- opponent b
def test_opponent_limits_are_bracketed_by_their_decisions():
    rows = [
        tx("A", "V", 1, False, 100.0),   # A charged 100 (fair), V rejected -> b_V < 100
        tx("B", "V", 1, False, 40.0),    # B charged 40  (fair), V accepted -> b_V >= 40
    ]
    rows[1] = tx("B", "V", 1, True, 40.0)
    bounds = {b.team: b for b in oracle.opponent_bounds(1, rows)}
    assert bounds["V"].b_lo == 40.0
    assert bounds["V"].b_hi == 100.0
