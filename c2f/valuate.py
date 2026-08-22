"""Estimate the hidden fair value t for each line item.

Design note (differs from the original brief): the invoice carries NO prices,
and the damage description frequently states the value outright ("the bike was
worth 420 Euros"). So this is primarily a *document reasoning* problem, not a
price-book lookup. The model therefore estimates t directly from the policy,
the damage description and the line item, and returns an uncertainty band.

The per-category price book (pricebook.py) supplies a prior that is blended in,
and the public t brackets calibrate the model's systematic bias and
overconfidence. That calibration - two global scalars - learns far faster from
the ~15 brackets we get per round than 37 separate category means would.

The model NEVER sets a or b. It reports facts and a value band; decide.py owns
the decision rule.
"""
from __future__ import annotations

import itertools
import json
import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from openai import OpenAI

from c2f import config
from c2f.models import ExtractedInvoice, Posterior, RoundInput

_clients: list[OpenAI] = []
_rr = itertools.count()


def _pool() -> list[OpenAI]:
    global _clients
    if not _clients:
        keys = config.OPENAI_API_KEYS or [config.OPENAI_API_KEY]
        _clients = [OpenAI(api_key=k, timeout=config.OPENAI_TIMEOUT_S) for k in keys]
    return _clients


def client() -> OpenAI:
    """Next client in round-robin rotation across the key pool.

    Rotating per call spreads spend and load across all keys, and means one
    exhausted or rate-limited key degrades throughput rather than failing a
    whole round (the caller retries land on a different key).
    """
    pool = _pool()
    return pool[next(_rr) % len(pool)]


SYSTEM = """You are a senior German property & casualty claims adjuster.

For each invoice line item you decide what a claims expert would consider the
maximum appropriate GROSS amount (incl. 19% VAT) for the WHOLE line item
(quantity x unit price), in EUR.

Rules you must apply:
- If the item is NOT covered by the policy, NOT related to the reported damage,
  or is explicitly excluded, the fair value is 0.
- Betterment / upgrades ("premium", "higher specification", "upgrade from
  pre-loss ..."): only the value of restoring the ORIGINAL pre-loss standard is
  owed, not the upgrade. That is usually a positive number, not 0.
- Preventive or precautionary work with no confirmed damage is generally not
  owed.
- If the damage description states a value, that value governs.
- Otherwise use normal German market rates for the trade, times the quantity.

Answer TWO SEPARATE questions per line, and do not let one contaminate the other:

  covered_prob  - probability the item is covered and related at all.
  t_if_covered  - what the work is worth ON ITS MERITS if it IS covered. This
                  must always be a realistic positive price, even when
                  covered_prob is near zero. Never collapse it to 0 or 1 just
                  because you doubt coverage - that throws away the valuation.

  t_point       - your overall best estimate (may reflect coverage doubt).
  t_low/t_high  - a genuine 80% interval around t_if_covered: you should be
                  outside it about 1 time in 5. Do not make it artificially narrow."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["items"],
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["index", "covered_prob", "t_if_covered", "t_point",
                             "t_low", "t_high", "reason"],
                "properties": {
                    "index": {"type": "integer"},
                    "covered_prob": {
                        "type": "number",
                        "description": "Probability this item is covered and related at all (t > 0).",
                    },
                    "t_if_covered": {
                        "type": "number",
                        "description": (
                            "Fair gross EUR for this whole line ASSUMING it is covered and "
                            "related - i.e. price the work on its merits, ignoring coverage "
                            "doubt. Must be > 0 even when covered_prob is low."
                        ),
                    },
                    "t_point": {"type": "number", "description": "Best estimate of t, gross EUR, whole line."},
                    "t_low": {"type": "number", "description": "10th percentile of t."},
                    "t_high": {"type": "number", "description": "90th percentile of t."},
                    "reason": {"type": "string"},
                },
            },
        }
    },
}


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = text[: int(limit * 0.7)]
    tail = text[-int(limit * 0.3):]
    return f"{head}\n\n[... {len(text) - limit} chars elided ...]\n\n{tail}"


def build_prompt(
    ri: RoundInput,
    invoice: ExtractedInvoice,
    precedent_index=None,
    rulebook: dict | None = None,
) -> str:
    """Assemble the valuation prompt.

    `precedent_index` and `rulebook` are optional extra context built from our
    own published outcomes. Passing neither - or leaving config.USE_PRECEDENT
    off - reproduces the original prompt byte-for-byte, so the live path is
    unchanged until the flag is deliberately flipped.
    """
    lines = "\n".join(
        f"{it.index}. {it.description}  [quantity {it.qty:g} {it.unit}]"
        for it in invoice.items
    )

    extra = ""
    if (config.USE_RULEBOOK or config.USE_PRECEDENT) and (
            precedent_index is not None or rulebook is not None):
        from c2f import rulebook as rb
        blocks = []
        if rulebook is not None and config.USE_RULEBOOK:
            rules = rb.render_rulebook_block(rulebook)
            if rules:
                blocks.append(rules)
        if precedent_index is not None and config.USE_PRECEDENT:
            prec = rb.render_precedent_block(precedent_index, invoice.items)
            if prec:
                blocks.append(prec)
        if blocks:
            extra = "\n\n" + "\n\n".join(blocks)

    return (
        f"DAMAGE DESCRIPTION\n{ri.description}\n\n"
        f"INSURANCE POLICY\n{_truncate(ri.policy_text, 60000)}\n\n"
        f"INVOICE LINE ITEMS ({len(invoice.items)} items)\n{lines}"
        f"{extra}\n\n"
        f"Return one entry for EVERY line item index listed above."
    )


def _valuate_once(
    ri: RoundInput,
    invoice: ExtractedInvoice,
    model: str,
    effort: str,
    timeout: float,
    precedent_index=None,
    rulebook: dict | None = None,
) -> dict[int, dict]:
    resp = client().with_options(timeout=timeout).responses.create(
        model=model,
        input=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_prompt(
                ri, invoice, precedent_index=precedent_index, rulebook=rulebook)},
        ],
        reasoning={"effort": effort},
        text={"format": {"type": "json_schema", "name": "valuation",
                         "strict": True, "schema": SCHEMA}},
    )
    payload = json.loads(resp.output_text)
    return {int(it["index"]): it for it in payload["items"]}


def valuate(
    ri: RoundInput,
    invoice: ExtractedInvoice,
    model: str | None = None,
    effort: str | None = None,
    timeout: float | None = None,
    precedent_index=None,
    rulebook: dict | None = None,
) -> dict[int, dict]:
    """Value every line item. Returns {index: {covered_prob, t_point, t_low, ...}}.

    Long invoices are split into parallel chunks so latency is driven by the
    policy length (fixed) rather than the item count. Game 8 had 39 line items
    and a single call blew through the 55s watchdog; chunked, each call returns
    in roughly the time a short case takes.

    Every chunk still sees the full policy and damage description - only the
    line-item list is split, so no coverage context is lost.
    """
    model = model or config.MODEL_POLICY
    effort = effort or config.REASONING_EFFORT
    timeout = timeout or config.OPENAI_TIMEOUT_S
    items = invoice.items

    if len(items) <= config.VALUATION_CHUNK_SIZE:
        return _valuate_once(ri, invoice, model, effort, timeout,
                             precedent_index, rulebook)

    chunks = [
        ExtractedInvoice(items=items[i:i + config.VALUATION_CHUNK_SIZE])
        for i in range(0, len(items), config.VALUATION_CHUNK_SIZE)
    ]
    merged: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=min(len(chunks), 6)) as ex:
        futs = [
            ex.submit(_valuate_once, ri, ch, model, effort, timeout,
                      precedent_index, rulebook)
            for ch in chunks
        ]
        for fut in futs:
            try:
                merged.update(fut.result())
            except Exception:
                continue          # a lost chunk falls back to the prior posterior
    return merged


def merge(*estimates: dict[int, dict]) -> dict[int, dict]:
    """Ensemble several models' valuations of the same invoice.

    Head-to-head on games 7-11 the cheap and expensive models scored within 3%
    of each other, each winning some rounds - so neither should simply overwrite
    the other. Averaging in log space is the standard win, and more importantly
    their DISAGREEMENT is real evidence of uncertainty that neither model's own
    stated band captures. We widen sigma to at least the spread between them,
    which feeds straight into how conservatively decide.py charges.
    """
    present = [e for e in estimates if e]
    if not present:
        return {}
    if len(present) == 1:
        return present[0]

    out: dict[int, dict] = {}
    for idx in set().union(*(set(e) for e in present)):
        votes = [e[idx] for e in present if idx in e]
        if not votes:
            continue
        if len(votes) == 1:
            out[idx] = votes[0]
            continue
        vals = [max(float(v.get("t_if_covered") or v.get("t_point") or 0.0), 1e-9)
                for v in votes]
        logs = [math.log(x) for x in vals]
        mu = sum(logs) / len(logs)
        # Half-spread between models, in log space.
        disagree = (max(logs) - min(logs)) / 2.0

        base = votes[0]
        lo = [max(float(v.get("t_low") or 0.0), 1e-9) for v in votes]
        hi = [max(float(v.get("t_high") or 0.0), 1e-9) for v in votes]
        band = (math.log(sum(hi) / len(hi)) - math.log(sum(lo) / len(lo))) / 2
        widened = max(band, disagree * 2.0)

        out[idx] = {
            **base,
            "t_if_covered": math.exp(mu),
            "t_point": math.exp(mu),
            "t_low": math.exp(mu - widened),
            "t_high": math.exp(mu + widened),
            "covered_prob": sum(
                min(max(float(v.get("covered_prob", 1.0)), 0.0), 1.0) for v in votes
            ) / len(votes),
            "reason": f"ensemble of {len(votes)} (log-spread {disagree * 2:.2f})",
        }
    return out


# ------------------------------------------------------------- to posterior
def to_posterior(
    index: int,
    est: dict | None,
    qty: float = 1.0,
    calib_bias: float = 0.0,
    calib_spread: float = 1.0,
    fallback_eur: float = 100.0,
) -> Posterior:
    """Turn one model estimate into a lognormal-with-zero-atom posterior.

    calib_bias   additive shift in log space, learned from past brackets
                 (positive => the model systematically underestimates t).
    calib_spread multiplier on sigma, learned the same way (>1 => the model is
                 overconfident and its bands are too narrow).
    """
    if est is None:
        return Posterior(
            index=index,
            mu_log=math.log(max(fallback_eur, 1e-6)),
            sigma_log=config.PRIOR_SIGMA_LOG_UNKNOWN,
            p_covered=1.0 - config.UNCOVERED_PRIOR,
            qty=qty,
        )

    lo = max(float(est.get("t_low") or 0.0), 0.0)
    hi = max(float(est.get("t_high") or 0.0), 0.0)
    p_cov = min(max(float(est.get("covered_prob", 1.0)), 0.0), 1.0)

    # The lognormal describes the value GIVEN the item is covered; p_covered
    # carries the coverage doubt as a separate atom at zero. Keeping them apart
    # matters: collapsing a doubtful item to a EUR 1 *value* forfeits it
    # entirely, and since overcharging carries no penalty for the issuer, a
    # doubtful item is free optionality that should still be priced on merit.
    point = max(float(est.get("t_if_covered") or 0.0), 0.0)
    if point <= 0.0:
        point = max(hi, lo, float(est.get("t_point") or 0.0), 1.0)
    p_cov = max(p_cov, config.MIN_P_COVERED)

    # An 80% interval spans 2 * 1.2816 sigma in log space.
    if hi > lo > 0:
        sigma = (math.log(hi) - math.log(lo)) / (2 * 1.2815515655446004)
    else:
        sigma = config.PRIOR_SIGMA_LOG_UNKNOWN

    sigma = min(max(sigma * calib_spread, config.MIN_SIGMA_LOG), config.MAX_SIGMA_LOG)
    return Posterior(
        index=index,
        mu_log=math.log(point) + calib_bias,
        sigma_log=sigma,
        p_covered=p_cov,
        qty=qty,
    )
