"""Tests for the offline shadow-mode calibration harness.

These guard the two things that would silently invalidate the whole evaluation:
lookahead, and scoring our own charge against a bracket it helped create.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c2f import config, oracle, shadow  # noqa: E402


@pytest.fixture(scope="module")
def replay():
    """One walk-forward replay shared by every test - it is not cheap."""
    res = shadow.run(min_history=2)
    if "error" in res:
        pytest.skip(res["error"])
    return res


# ------------------------------------------------- additive-only guarantee
def test_exclude_defaults_to_current_behaviour():
    """The live runner must see bit-identical brackets."""
    rows = [
        {"issuer": "A", "reviewer": "B", "line_item_index": 1,
         "accepted": False, "amount": 100.0},
        {"issuer": "eyay", "reviewer": "B", "line_item_index": 1,
         "accepted": False, "amount": 150.0},
    ]
    a = oracle.brackets_for_game(1, rows)
    b = oracle.brackets_for_game(1, rows, exclude=None)
    assert [x.model_dump() for x in a] == [x.model_dump() for x in b]


def test_exclude_drops_that_issuers_probe():
    """Our own fair charge sets `lo`; excluding it must lower the bracket."""
    rows = [
        {"issuer": "A", "reviewer": "B", "line_item_index": 1,
         "accepted": False, "amount": 100.0},
        {"issuer": "eyay", "reviewer": "B", "line_item_index": 1,
         "accepted": False, "amount": 150.0},
    ]
    full = oracle.brackets_for_game(1, rows)[0]
    excl = oracle.brackets_for_game(1, rows, exclude={"eyay"})[0]
    assert full.lo == 150.0, "our own charge should set the floor"
    assert excl.lo == 100.0, "excluding us must fall back to the next probe"


@pytest.mark.parametrize("game_id", [15])
def test_exclude_changes_a_real_game(game_id):
    """Proves the parameter bites on live data, not just a synthetic fixture."""
    if not config.TEAM_NAME:
        pytest.skip("TEAM_NAME unset")
    try:
        full = oracle.brackets_for_game(game_id)
        excl = oracle.brackets_for_game(game_id, exclude={config.TEAM_NAME})
    except Exception:
        pytest.skip("leaderboard unreachable")
    changed = [(f.index, f.lo, e.lo) for f, e in zip(full, excl)
               if (f.lo, f.hi) != (e.lo, e.hi)]
    assert changed, "excluding our own probes changed nothing - is TEAM_NAME right?"
    # Excluding a probe can only ever lower (or hold) the proven floor.
    for _, f_lo, e_lo in changed:
        assert e_lo <= f_lo + 1e-9


# ------------------------------------------------------------ walk-forward
class _SpyArm:
    """Records the rounds an arm was allowed to see."""

    def __init__(self):
        self.seen: list[list[int]] = []

    def __call__(self, history, ys):
        self.seen.append([r.game_id for r in history])
        assert len(ys) == len(history), "observations must align with history"
        return 0.0, 1.0


def test_arms_never_see_the_round_they_are_scored_on(monkeypatch):
    rounds = shadow.load_rounds(exclude_self=True)
    if len(rounds) < 5:
        pytest.skip("not enough replayable rounds")
    spy = _SpyArm()
    monkeypatch.setattr(shadow, "ARMS", {"spy": spy})
    res = shadow.run(min_history=2)
    assert "error" not in res
    evaluated = res["rounds_evaluated"]
    assert len(spy.seen) == len(evaluated)
    for scored_gid, history in zip(evaluated, spy.seen):
        assert scored_gid not in history, "lookahead: arm saw the scored round"
        assert all(g < scored_gid for g in history), "history must be strictly earlier"


def test_oracle_arm_is_an_upper_bound_and_not_promotable(replay):
    arms = replay["arms"]
    assert arms["oracle"]["promote"] is False
    assert arms["champion"]["promote"] is False
    # Hindsight cannot lose to a walk-forward rule on the same metric.
    assert arms["oracle"]["d_bar"] >= -1e-6


# ------------------------------------------------------------- statistics
def test_promotion_rule_requires_both_conditions(replay):
    """A challenger with a positive mean but a poor win rate must not promote."""
    for name, a in replay["arms"].items():
        if a["promote"]:
            assert a["K"] >= 10
            assert a["ci_lower"] > 0
            assert a["win_rate"] >= 0.70


def test_scoring_is_deterministic():
    rounds = shadow.load_rounds(exclude_self=True)
    if not rounds:
        pytest.skip("no replayable rounds")
    r = rounds[0]
    assert shadow.score_round(r, -0.1, 1.5) == shadow.score_round(r, -0.1, 1.5)


def test_replay_uses_a_readonly_connection(tmp_path):
    """The live runner holds the DB open; we must never take a write lock."""
    conn = shadow._ro_conn()
    try:
        with pytest.raises(Exception):
            conn.execute("CREATE TABLE _shadow_probe (x INTEGER)")
    finally:
        conn.close()
