"""Shadow-mode calibration evaluation. Entirely offline, never submits.

Compares candidate calibration update rules against the one in production by
counterfactual replay, and applies a pre-registered statistical test. It
promotes nothing: the output is evidence, the decision is a human's.

Why replay is valid
-------------------
`t` is set by the organisers before we act and does not depend on our charge, so
our action cannot move the thing we are scored against. We persist `t_hat`,
`sigma_log`, `p_covered` and the calibration actually applied for every
submission, so for any candidate (bias, spread) we can reconstruct the charge we
WOULD have made:

    mu    = ln(t_hat / p_covered) - applied_bias + bias      (raw model median)
    sigma = clamp(sigma_log / applied_spread * spread)
    a     = decide.optimal_charge(Posterior(mu, sigma, p_covered))

and score it against the bracket recovered from the public feed. No API calls.

Own-row contamination
---------------------
Our own charge is one of the 17 probes forming a bracket: if we charged `a` and
it was fair then `lo >= a` by construction. Scoring a replayed charge against a
bracket it helped create puts our action on both sides and inflates the score.
Every bracket here is therefore computed with `exclude={TEAM_NAME}`.

Usage
-----
    python -m c2f.shadow            # human-readable table
    python -m c2f.shadow --json     # machine-readable
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from c2f import calibrate, config, decide, oracle
from c2f.models import Posterior

CACHE = config.STATE_DIR / "shadow_brackets.json"
JSONL = config.LOGS_DIR / "shadow.jsonl"

#: Candidate grid for the per-round hindsight optimum y_k and for the arms.
BIAS_GRID = [-0.6, -0.5, -0.4, -0.3, -0.2, -0.15, -0.1, -0.05,
             0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
SPREAD_GRID = [1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5]

#: One-sided t_{0.95, df}. Falls back to the normal quantile for large df.
_T95 = {
    1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895,
    8: 1.860, 9: 1.833, 10: 1.812, 11: 1.796, 12: 1.782, 13: 1.771, 14: 1.761,
    15: 1.753, 16: 1.746, 17: 1.740, 18: 1.734, 19: 1.729, 20: 1.725,
    21: 1.721, 22: 1.717, 23: 1.714, 24: 1.711, 25: 1.708, 30: 1.697,
    40: 1.684, 60: 1.671,
}


def t95(df: int) -> float:
    if df in _T95:
        return _T95[df]
    if df < 1:
        return float("inf")
    keys = sorted(_T95)
    for k in keys:
        if df < k:
            return _T95[k]
    return 1.645


# --------------------------------------------------------------------- data
@dataclass
class Item:
    """One replayable line item: our raw estimate + the truth bracket."""

    game_id: int
    index: int
    med_raw: float        # model's conditional median, calibration stripped out
    sigma_raw: float      # model's sigma, calibration stripped out
    p_covered: float
    lo: float
    hi: float | None
    applied_bias: float = 0.0     # calibration in force when this was submitted
    applied_spread: float = 1.0


@dataclass
class Round:
    game_id: int
    items: list[Item] = field(default_factory=list)


def _ro_conn() -> sqlite3.Connection:
    """Read-only connection: the live runner holds this database open."""
    conn = sqlite3.connect(f"file:{config.DB_PATH.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _load_brackets(game_ids: Iterable[int], exclude: set[str] | None) -> dict:
    """Brackets per game, cached to disk (the feed needs 17 requests per game)."""
    key = "excl" if exclude else "all"
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    out = {}
    dirty = False
    for g in game_ids:
        ck = f"{key}|{g}"
        if ck not in cache:
            try:
                bs = oracle.brackets_for_game(g, exclude=exclude)
            except Exception:
                # A round that just finished may not be in the public feed yet,
                # and the feed can rate-limit. Skip it rather than abort the
                # whole offline evaluation; it will be picked up next run.
                continue
            cache[ck] = [[b.index, b.lo, b.hi] for b in bs]
            dirty = True
        out[g] = {int(i): (lo, hi) for i, lo, hi in cache[ck]}
    if dirty:
        CACHE.write_text(json.dumps(cache))
    return out


def load_rounds(exclude_self: bool = True) -> list[Round]:
    """Replayable rounds, oldest first.

    Only rounds carrying both `p_covered` and `calib_bias` are usable: without
    the applied calibration we cannot strip it back out to recover the model's
    raw estimate, and guessing it would silently bias every arm.
    """
    conn = _ro_conn()
    order = {"blind": 0, "fast": 1, "refined": 2, "ensemble": 3}
    best: dict[tuple[int, int], dict] = {}
    for r in conn.execute(
        "SELECT game_id, idx, t_hat, sigma_log, p_covered, calib_bias,"
        " calib_spread, stage FROM submissions"
        " WHERE stage IN ('fast','refined','ensemble')"
        "   AND t_hat > 0 AND p_covered IS NOT NULL AND calib_bias IS NOT NULL"
    ):
        k = (r["game_id"], r["idx"])
        if k not in best or order.get(r["stage"], 0) >= order.get(best[k]["stage"], 0):
            best[k] = dict(r)
    conn.close()

    game_ids = sorted({g for g, _ in best})
    excl = {config.TEAM_NAME} if (exclude_self and config.TEAM_NAME) else None
    brackets = _load_brackets(game_ids, excl)

    rounds: dict[int, Round] = {g: Round(game_id=g) for g in game_ids}
    for (g, idx), r in sorted(best.items()):
        br = brackets.get(g, {}).get(idx)
        if br is None:
            continue
        lo, hi = br
        p_cov = max(r["p_covered"] or 1.0, 1e-6)
        applied_b = r["calib_bias"] or 0.0
        applied_s = r["calib_spread"] or 1.0
        med_applied = r["t_hat"] / p_cov
        if med_applied <= 0:
            continue
        rounds[g].items.append(Item(
            game_id=g,
            index=idx,
            med_raw=med_applied / math.exp(applied_b),
            # sigma_log was stored post-spread and post-clamp; dividing back out
            # is exact unless the clamp bound, which is rare and documented.
            sigma_raw=max((r["sigma_log"] or 0.55) / max(applied_s, 1e-6), 1e-3),
            p_covered=p_cov,
            lo=lo,
            hi=hi,
            applied_bias=applied_b,
            applied_spread=applied_s,
        ))
    return [rounds[g] for g in game_ids if rounds[g].items]


# ------------------------------------------------------------------ scoring
def score_round(rnd: Round, bias: float, spread: float,
                n_opp: int = config.N_OPPONENTS_DEFAULT) -> float:
    """R_k = sum_i N * a_i * P(t_i >= a_i), t_i log-uniform in its bracket.

    Reuses calibrate._p_fair and calibrate.ONE_SIDED_MULT so the metric matches
    the production objective exactly.
    """
    total = 0.0
    for it in rnd.items:
        sig = min(max(it.sigma_raw * spread, config.MIN_SIGMA_LOG),
                  config.MAX_SIGMA_LOG)
        post = Posterior(index=it.index, mu_log=math.log(it.med_raw) + bias,
                         sigma_log=sig, p_covered=it.p_covered)
        a, _ = decide.optimal_charge(post, n_opp)
        total += n_opp * a * calibrate._p_fair(a, it.lo, it.hi)
    return total


def best_params(rnds: list[Round]) -> tuple[float, float]:
    """Hindsight-optimal (bias, spread) over the given rounds."""
    best, best_val = (0.0, 1.0), -1.0
    for b in BIAS_GRID:
        for s in SPREAD_GRID:
            v = sum(score_round(r, b, s) for r in rnds)
            if v > best_val:
                best_val, best = v, (b, s)
    return best


# --------------------------------------------------------------------- arms
Arm = Callable[[list[Round], list[tuple[float, float]]], tuple[float, float]]


def arm_champion(history: list[Round], ys: list[tuple[float, float]]) -> tuple[float, float]:
    """Faithful replica of production calibrate.current().

    Production does NOT fit an absolute (bias, spread). It fits an INCREMENT on
    top of the calibration already baked into the stored estimates, using its own
    delta grids, then adds the applied calibration back, shrinks toward the
    default and clamps. Fitting an absolute over a different grid range explores
    a different parameter space and diverges badly (spread collapsing to 1.0
    where production sits at ~2.2), which would make the whole comparison
    measure the wrong baseline.
    """
    items = [it for r in history for it in r.items]
    if len(items) < calibrate.MIN_PAIRS_FOR_ERM:
        return calibrate.DEFAULT_BIAS, calibrate.DEFAULT_SPREAD

    # `applied` = the average calibration in force across the fitted rows,
    # matching calibrate.applied().
    ab = statistics.fmean(it.applied_bias for it in items)
    asp = statistics.fmean(it.applied_spread for it in items)

    best_d, best_val = (0.0, 1.0), -1.0
    for d_b in calibrate._BIAS_DELTA_GRID:
        for d_s in calibrate._SPREAD_DELTA_GRID:
            # absolute = applied + delta, exactly as production composes it
            val = sum(score_round(r, ab + d_b, asp * d_s) for r in history)
            if val > best_val:
                best_val, best_d = val, (d_b, d_s)

    absolute = (ab + best_d[0], asp * best_d[1])
    w = min(1.0, len(items) / _shrink_denom())
    bias = w * absolute[0] + (1 - w) * calibrate.DEFAULT_BIAS
    spread = w * absolute[1] + (1 - w) * calibrate.DEFAULT_SPREAD
    bias = max(calibrate.BIAS_FLOOR, min(calibrate.BIAS_CAP, bias))
    return bias, max(spread, 1.0)


def _shrink_denom() -> float:
    """Read the production shrinkage denominator out of calibrate.current()."""
    import inspect
    src = inspect.getsource(calibrate.current)
    for tok in src.split("len(rows) / ")[1:]:
        return float(tok.split(")")[0])
    return 90.0


def make_ewma(alpha: float) -> Arm:
    def arm(history: list[Round], ys: list[tuple[float, float]]) -> tuple[float, float]:
        if not ys:
            return calibrate.DEFAULT_BIAS, calibrate.DEFAULT_SPREAD
        b, s = ys[0]
        for yb, ysp in ys[1:]:
            b = (1 - alpha) * b + alpha * yb
            s = (1 - alpha) * s + alpha * ysp
        b = max(calibrate.BIAS_FLOOR, min(calibrate.BIAS_CAP, b))
        return b, max(s, 1.0)
    return arm


def make_kalman(q: float) -> Arm:
    """Scalar random walk per component.

    beta_k = beta_{k-1} + K_k (y_k - beta_{k-1}),  K_k = (P+Q)/(P+Q+R_k)
    R_k is scaled by the round's bracket count: a round with more line items is
    a more reliable observation, so it gets more weight.
    """
    def arm(history: list[Round], ys: list[tuple[float, float]]) -> tuple[float, float]:
        if not ys:
            return calibrate.DEFAULT_BIAS, calibrate.DEFAULT_SPREAD
        b, s = calibrate.DEFAULT_BIAS, calibrate.DEFAULT_SPREAD
        pb = ps = 1.0
        for rnd, (yb, ysp) in zip(history, ys):
            n = max(len(rnd.items), 1)
            r_k = 1.0 / n                 # more items -> less observation noise
            kb = (pb + q) / (pb + q + r_k)
            b = b + kb * (yb - b)
            pb = (1 - kb) * (pb + q)
            ks = (ps + q) / (ps + q + r_k)
            s = s + ks * (ysp - s)
            ps = (1 - ks) * (ps + q)
        b = max(calibrate.BIAS_FLOOR, min(calibrate.BIAS_CAP, b))
        return b, max(s, 1.0)
    return arm


ARMS: dict[str, Arm] = {
    "champion": arm_champion,
    "ewma_a0.10": make_ewma(0.10),
    "ewma_a0.20": make_ewma(0.20),
    "ewma_a0.35": make_ewma(0.35),
    "kalman_q1e-4": make_kalman(1e-4),
    "kalman_q1e-3": make_kalman(1e-3),
    "kalman_q1e-2": make_kalman(1e-2),
}


# ------------------------------------------------------------------ harness
def run(min_history: int = 2) -> dict:
    """Walk-forward replay. Returns a result dict; writes JSONL as a side effect."""
    rounds = load_rounds(exclude_self=True)
    if len(rounds) < min_history + 2:
        return {"error": f"only {len(rounds)} replayable rounds"}

    # y_k = per-round hindsight optimum, the observation fed to ewma/kalman.
    ys = [best_params([r]) for r in rounds]

    scores: dict[str, list[float]] = {name: [] for name in ARMS}
    scores["oracle"] = []
    params: dict[str, list[tuple[float, float]]] = {name: [] for name in ARMS}
    evaluated: list[int] = []
    records = []

    for k in range(min_history, len(rounds)):
        hist = rounds[:k]          # strictly rounds < k
        hist_ys = ys[:k]           # strictly observations < k
        rnd = rounds[k]
        evaluated.append(rnd.game_id)

        for name, arm in ARMS.items():
            b, s = arm(hist, hist_ys)
            r = score_round(rnd, b, s)
            scores[name].append(r)
            params[name].append((b, s))
            records.append({"game_id": rnd.game_id, "arm": name, "bias": b,
                            "spread": s, "income": r, "n_items": len(rnd.items)})

        ob, os_ = ys[k]            # hindsight for THIS round: upper bound only
        r_or = score_round(rnd, ob, os_)
        scores["oracle"].append(r_or)
        records.append({"game_id": rnd.game_id, "arm": "oracle", "bias": ob,
                        "spread": os_, "income": r_or, "n_items": len(rnd.items)})

    with JSONL.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    # Baseline is the champion when present; fall back to the first arm so the
    # harness still works when ARMS is substituted (e.g. by tests).
    baseline_name = "champion" if "champion" in scores else next(iter(ARMS), "oracle")
    champ = scores[baseline_name]
    out_arms = {}
    for name, vals in scores.items():
        d = [c - ch for c, ch in zip(vals, champ)]
        K = len(d)
        mean_d = statistics.fmean(d)
        sd = statistics.stdev(d) if K > 1 and any(x != d[0] for x in d) else 0.0
        se = sd / math.sqrt(K) if K else 0.0
        lower = mean_d - t95(K - 1) * se
        wins = sum(1 for x in d if x > 0)
        win_rate = wins / K if K else 0.0
        promote = (name not in (baseline_name, "oracle") and K >= 10
                   and lower > 0 and win_rate >= 0.70)
        out_arms[name] = {
            "mean_income": statistics.fmean(vals),
            "d_bar": mean_d,
            "d_pct": 100 * mean_d / statistics.fmean(champ) if champ else 0.0,
            "se": se,
            "ci_lower": lower,
            "win_rate": win_rate,
            "K": K,
            "promote": promote,
            "params_last": params.get(name, [(None, None)])[-1] if name in params else None,
        }

    return {
        "baseline": baseline_name,
        "rounds_evaluated": evaluated,
        "K": len(evaluated),
        "arms": out_arms,
        "oracle_gap_pct": 100 * (statistics.fmean(scores["oracle"])
                                 - statistics.fmean(champ)) / statistics.fmean(champ),
    }


# -------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline calibration shadow evaluation")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    res = run()
    if "error" in res:
        print(res["error"])
        return 1
    if args.json:
        print(json.dumps(res, indent=2))
        return 0

    print(f"Shadow replay over K={res['K']} rounds: {res['rounds_evaluated']}")
    print(f"Brackets exclude our own probes (exclude={{{config.TEAM_NAME!r}}})\n")
    print(f"{'arm':14}{'mean R':>11}{'d_bar':>11}{'+/- SE':>10}"
          f"{'d %':>8}{'win':>7}  verdict")
    for name, a in sorted(res["arms"].items(), key=lambda kv: -kv[1]["d_bar"]):
        if name == "champion":
            verdict = "(baseline)"
        elif name == "oracle":
            verdict = "UPPER BOUND (not promotable)"
        else:
            verdict = "PROMOTE" if a["promote"] else "no"
        print(f"{name:14}{a['mean_income']:>11.0f}{a['d_bar']:>11.0f}"
              f"{a['se']:>10.0f}{a['d_pct']:>7.1f}%{a['win_rate']:>6.0%}  {verdict}")
    print(f"\nchampion -> oracle headroom: {res['oracle_gap_pct']:.1f}%")
    print("(that is the most ANY scheme could win; if small, stop looking)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
