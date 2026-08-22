"""Public leaderboard scraper + inference of the hidden fair value t.

The /leaderboard/api endpoints need no authentication and expose, for every
COMPLETED game, one row per (issuer, reviewer, line_item) with the amount the
issuer received. Reconciliation against /standings pins the semantics:

    rejected, amount > 0   ->  wrongful reject  => a <= t  AND  a == amount
    rejected, amount == 0  ->  rightful reject  => a > t
    accepted, amount > 0   ->  a <= b; amount == min(a, c)   (fair/fraud ambiguous)
    accepted, amount == 0  ->  a == 0

Only *rejected* rows are unambiguous, so those alone drive the t brackets. An
issuer charge value is recoverable whenever any reviewer rejected it
(amount == a) or accepted it (amount == min(a, c), which equals a below the cap).
"""
from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from collections import defaultdict
from typing import Any, Iterable

from c2f import config
from c2f.models import OpponentBound, TBracket

_TIMEOUT = 20.0


def _get(path: str, **params: Any) -> Any:
    url = f"{config.LEADERBOARD_API}/{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=_TIMEOUT) as fh:
        return json.load(fh)


# ------------------------------------------------------------------ fetching
def standings() -> list[dict]:
    return _get("standings", page_size=200)["items"]


def team_names() -> list[str]:
    return [t["team_name"] for t in standings()]


def games(completed_only: bool = False) -> list[dict]:
    kw: dict[str, Any] = {"page_size": 1000}
    if completed_only:
        kw["completed_only"] = "true"
    return _get("games", **kw)["items"]


def completed_game_ids() -> list[int]:
    return [g["id"] for g in games(completed_only=True)]


def performance(team: str) -> dict:
    return _get("performance", team=team)


def transactions(game_id: int, teams: Iterable[str] | None = None) -> list[dict]:
    """All transactions for a game.

    The endpoint requires a team filter, so we union over every team and
    de-duplicate on (issuer, reviewer, line_item_index).
    """
    names = list(teams) if teams is not None else team_names()
    rows: dict[tuple, dict] = {}
    for tm in names:
        page = 1
        while True:
            resp = _get("transactions", game_id=game_id, team=tm, page=page, page_size=2000)
            for it in resp["items"]:
                rows[(it["issuer"], it["reviewer"], it["line_item_index"])] = it
            if page >= resp.get("total_pages", 1):
                break
            page += 1
    return list(rows.values())


# ----------------------------------------------------------------- inference
def recover_charges(rows: list[dict]) -> dict[tuple[int, str], tuple[float, bool | None]]:
    """(line_item_index, issuer) -> (charge a, is_fair).

    is_fair is True  when some reviewer rejected it and money still flowed
                     (wrongful reject => a <= t), and then a == amount exactly;
             False   when some reviewer rejected it and nothing flowed (a > t);
             None    when every reviewer accepted, so we see min(a, c) but
                     cannot tell which side of t it fell on.

    A charge of NaN means "known fraudulent, value hidden" - every counterparty
    rejected it, so no amount was ever revealed.
    """
    out: dict[tuple[int, str], tuple[float, bool | None]] = {}
    by_key: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for r in rows:
        by_key[(r["line_item_index"], r["issuer"])].append(r)

    for key, rr in by_key.items():
        amount = max((r["amount"] for r in rr), default=0.0)
        rejected = [r for r in rr if not r["accepted"]]
        is_fair: bool | None = None
        if rejected:
            is_fair = any(r["amount"] > 0 for r in rejected)
            if not is_fair and amount == 0.0:
                out[key] = (math.nan, False)   # a > t, value never revealed
                continue
        if amount == 0.0 and is_fair is None:
            out[key] = (0.0, None)             # charged nothing at all
            continue
        out[key] = (amount, is_fair)
    return out


def brackets_for_game(
    game_id: int,
    rows: list[dict] | None = None,
    exclude: set[str] | None = None,
) -> list[TBracket]:
    """Two-sided bracket lo <= t < hi for every line item of a completed game.

    `exclude` drops those issuers' probes before the bracket is formed. Default
    None reproduces the production bracket exactly.

    This exists for counterfactual replay. Our own charge is one of the 17 probes
    that build the bracket, so if we charged `a` and it was fair then `lo >= a`
    by construction. Scoring a replayed charge against a bracket it helped create
    puts our action on both sides of the comparison and biases the score upward.
    Offline evaluation must pass exclude={TEAM_NAME}; live code must not.
    """
    rows = rows if rows is not None else transactions(game_id)
    if exclude:
        rows = [r for r in rows if r["issuer"] not in exclude]
    charges = recover_charges(rows)
    indices = sorted({r["line_item_index"] for r in rows})

    out: list[TBracket] = []
    for idx in indices:
        fair_vals: list[float] = []
        fraud_vals: list[float] = []
        n_silent = 0
        n_fraud = 0
        for (i, _team), (a, is_fair) in charges.items():
            if i != idx:
                continue
            if is_fair is None:
                if a == 0.0:
                    n_silent += 1
            elif is_fair:
                fair_vals.append(a)
            else:
                n_fraud += 1
                if not math.isnan(a):
                    fraud_vals.append(a)

        lo = max(fair_vals, default=0.0)
        hi = min(fraud_vals) if fraud_vals else None
        if hi is not None and hi <= lo:
            # Inconsistent: a charge below a known-fair one was ruled fraudulent.
            # Can happen via the accepted-fraud cap making amount != a. Drop the
            # upper bound rather than emit an empty interval.
            hi = None
        out.append(TBracket(
            game_id=game_id, index=idx, lo=lo, hi=hi,
            n_fair=len(fair_vals), n_fraud=n_fraud, n_silent=n_silent,
        ))
    return out


def opponent_bounds(game_id: int, rows: list[dict] | None = None) -> list[OpponentBound]:
    """Bracket every team acceptance limit b, per line item.

    accepted a -> b >= a ; rejected a -> b < a. Only charges whose value we
    recovered carry information.
    """
    rows = rows if rows is not None else transactions(game_id)
    charges = recover_charges(rows)
    acc: dict[tuple[int, str], list[float]] = defaultdict(list)
    rej: dict[tuple[int, str], list[float]] = defaultdict(list)

    for r in rows:
        a, _ = charges.get((r["line_item_index"], r["issuer"]), (math.nan, None))
        if math.isnan(a) or a <= 0:
            continue
        key = (r["line_item_index"], r["reviewer"])
        (acc if r["accepted"] else rej)[key].append(a)

    out: list[OpponentBound] = []
    for key in set(acc) | set(rej):
        idx, team = key
        b_lo = max(acc.get(key, []), default=0.0)
        rejs = rej.get(key, [])
        b_hi = min(rejs) if rejs else None
        out.append(OpponentBound(game_id=game_id, index=idx, team=team, b_lo=b_lo, b_hi=b_hi))
    return out


def acceptance_curve(game_ids: list[int]) -> list[tuple[float, int, int]]:
    """Empirical opponent acceptance behaviour, for the fraud-upside term in a*.

    Returns (charge, n_accepted, n_offered) triples over every recovered charge.
    Used to estimate E|{j : b_j >= a}| as a function of a.
    """
    out: list[tuple[float, int, int]] = []
    for g in game_ids:
        rows = transactions(g)
        charges = recover_charges(rows)
        by_key: dict[tuple[int, str], list[dict]] = defaultdict(list)
        for r in rows:
            by_key[(r["line_item_index"], r["issuer"])].append(r)
        for key, rr in by_key.items():
            a, _ = charges.get(key, (math.nan, None))
            if math.isnan(a) or a <= 0:
                continue
            out.append((a, sum(1 for r in rr if r["accepted"]), len(rr)))
    return out


# --------------------------------------------------------------- self-checks
def reconcile(game_ids: list[int]) -> tuple[bool, list[str]]:
    """Recompute income from transactions and assert it matches /standings.

    This is the regression test that keeps the amount-semantics honest. If the
    organisers change the payout rules mid-tournament, this is what trips.
    """
    st = {t["team_name"]: t for t in standings()}
    got: dict[str, float] = defaultdict(float)
    paid_base: dict[str, float] = defaultdict(float)
    for g in game_ids:
        for r in transactions(g):
            got[r["issuer"]] += r["amount"]
            paid_base[r["reviewer"]] += r["amount"]

    msgs: list[str] = []
    ok = True
    for team, s in st.items():
        if abs(got[team] - s["income"]) > 0.01:
            ok = False
            msgs.append(
                f"income mismatch {team}: recomputed {got[team]:.2f} vs {s['income']:.2f}"
            )
    # Teams that reject everything must show costs == 1.5 * (fair charges faced).
    for team, s in st.items():
        if s["income"] == 0.0 and paid_base[team] > 0:
            expect = paid_base[team] * (1.0 + config.LAWYER_PENALTY_RATE)
            if abs(expect - s["costs"]) > 0.01:
                ok = False
                msgs.append(
                    f"do-nothing cost mismatch {team}: {expect:.2f} vs {s['costs']:.2f}"
                )
    return ok, msgs
