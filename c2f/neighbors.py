"""Predict t from similar line items seen in past rounds.

The public oracle gives us a bracket for nearly every line item of every
completed game, and `backfill` joins those to the line-item text. Descriptions
recur across cases, and when they do the brackets agree closely:

    "Vehicle costs"        x11   t in [0,28) [0,21) [0,20) [0,38) ...
    "Shipping"             x2    t in [0,12) [0,9)
    "Installation"         x2    t in [0,44) [0,45)
    "Damaged speaker ..."  x2    t in [310,425) [230,335)

That first class matters a lot: ancillary items (vehicle costs, shipping,
call-out extras) are consistently worth almost nothing, and the model keeps
pricing them at 45-67 and getting zeroed. A lookup fixes it in one step, and
unlike the category price book it needs no taxonomy and no hand-tuned priors.

Pure token-overlap similarity, deliberately: it is deterministic, needs no API
call inside the 60s window, and the descriptions are short and formulaic.
"""
from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import dataclass

from c2f import config

_STOP = {
    "the", "and", "for", "with", "from", "per", "pcs", "unit", "flat", "rate",
    "hrs", "incl", "excl", "of", "to", "on", "in", "a", "an",
}
_TOKEN_RE = re.compile(r"[a-zA-ZäöüßÄÖÜ]{3,}")

MIN_SIM = 0.45          # below this a neighbour is not evidence
MAX_NEIGHBOURS = 8
#: A one-sided bracket [lo, inf) is treated as t ~ ONE_SIDED_MULT * lo.
ONE_SIDED_MULT = 1.3
#: For [0, hi) we only know t < hi; take a fraction of hi as the central value.
ZERO_SIDED_FRAC = 0.45


def tokens(text: str) -> frozenset[str]:
    return frozenset(t.lower() for t in _TOKEN_RE.findall(text)) - _STOP


def similarity(a: frozenset[str], b: frozenset[str]) -> float:
    """Overlap-weighted similarity, deliberately not plain Jaccard.

    Jaccard divides by the union, so a short generic query can only match other
    short generic entries: "Installation" scored 1.00 against a bare
    "Installation" but only 0.33 against "Installation - living-room unit" -
    below the threshold - so the specific, informative precedent was discarded
    while two uninformative generic ones dominated. That is backwards: the
    longer entry is *more* relevant, not less.

    We use the containment coefficient (intersection over the smaller set) with
    a mild penalty for unmatched extra tokens, so extra specificity costs a
    little but does not disqualify.
    """
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if not inter:
        return 0.0
    containment = inter / min(len(a), len(b))
    extra = len(a | b) - inter
    return containment / (1.0 + 0.15 * extra)


@dataclass
class Prior:
    mu_log: float          # log of the per-unit value implied by neighbours
    sigma_log: float
    p_covered: float
    n: int
    top_sim: float

    @property
    def strength(self) -> float:
        """How much to trust this, in [0, 1]."""
        s = min(1.0, self.n / 4.0) * min(1.0, (self.top_sim - MIN_SIM) / 0.35 + 0.35)
        return max(0.0, min(1.0, s))


def _unit_value(lo: float, hi: float | None, qty: float) -> tuple[float | None, bool]:
    """Central estimate of t per unit, and whether the item looked covered."""
    qty = max(qty, 1e-9)
    if lo > 0:
        t = math.sqrt(lo * hi) if (hi and hi > lo) else lo * ONE_SIDED_MULT
        return t / qty, True
    if hi and hi > 0:
        return (hi * ZERO_SIDED_FRAC) / qty, False
    return None, False


def load_index(conn: sqlite3.Connection) -> list[tuple[frozenset[str], float, bool]]:
    """(tokens, per-unit value, looked_covered) for every labelled past item."""
    rows = conn.execute(
        """
        SELECT li.description, li.qty, b.lo, b.hi
        FROM brackets b JOIN line_items li
          ON li.game_id = b.game_id AND li.idx = b.idx
        """
    ).fetchall()
    out = []
    for r in rows:
        v, covered = _unit_value(r["lo"], r["hi"], r["qty"] or 1.0)
        if v is None or v <= 0:
            continue
        out.append((tokens(r["description"]), v, covered))
    return out


def lookup(index, description: str, qty: float) -> Prior | None:
    """Prior on t for a new line item, from its nearest past neighbours."""
    q = tokens(description)
    if not q:
        return None
    scored = []
    for toks, val, covered in index:
        s = similarity(q, toks)
        if s >= MIN_SIM:
            scored.append((s, val, covered))
    if not scored:
        return None
    scored.sort(key=lambda x: -x[0])
    scored = scored[:MAX_NEIGHBOURS]

    weights = [s for s, _, _ in scored]
    logs = [math.log(v) for _, v, _ in scored]
    wsum = sum(weights)
    mu = sum(w * l for w, l in zip(weights, logs)) / wsum

    if len(logs) > 1:
        var = sum(w * (l - mu) ** 2 for w, l in zip(weights, logs)) / wsum
        sigma = max(math.sqrt(var), config.MIN_SIGMA_LOG)
    else:
        sigma = 0.55
    sigma = min(sigma, config.MAX_SIGMA_LOG)

    p_cov = sum(w for w, (_, _, c) in zip(weights, scored) if c) / wsum
    return Prior(
        mu_log=mu + math.log(max(qty, 1e-9)),   # back to whole-line value
        sigma_log=sigma,
        p_covered=p_cov,
        n=len(scored),
        top_sim=scored[0][0],
    )


def blend(post, prior: Prior | None):
    """Precision-weighted blend of the neighbour prior into the VALUE only.

    Neighbours inform what a piece of work is worth - that generalises across
    cases, because a square metre of laminate costs what it costs. They must NOT
    decide COVERAGE, which depends on this case's policy and damage description.
    The index sees only a line of invoice text; the model sees the policy.

    Measured over all completed games, letting neighbours move `p_covered` was a
    coin flip - 17 genuinely covered items wrongly suppressed vs 20 uncovered
    ones correctly suppressed - so it bought nothing on average while adding
    severe tail risk. In game 20 the bare description "Installation" matched two
    generic near-zero precedents, produced prior p_covered = 0.00 at strength
    0.75, and dragged the model's judgement down to 0.24 on an item whose true
    t was >= 432. That single item cost ~7.5k: we charged 42 instead of ~432 AND
    set b = 0, wrongly rejecting eight fair claims. Meanwhile the genuinely
    relevant precedent ("Installation - living-room unit", t in [468,522)) was
    excluded because Jaccard punishes the extra tokens.
    """
    if prior is None:
        return post
    w = prior.strength
    if w <= 0:
        return post

    tau_post = 1.0 / max(post.sigma_log, 1e-6) ** 2
    tau_prior = (1.0 / max(prior.sigma_log, 1e-6) ** 2) * w
    tau = tau_post + tau_prior
    mu = (post.mu_log * tau_post + prior.mu_log * tau_prior) / tau

    return post.model_copy(update={
        "mu_log": mu,
        "sigma_log": min(max(1.0 / math.sqrt(tau), config.MIN_SIGMA_LOG),
                         config.MAX_SIGMA_LOG),
        # p_covered deliberately left to the model - see docstring.
    })
