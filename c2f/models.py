"""Pydantic data models shared across the pipeline."""
from __future__ import annotations

import datetime as dt
import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from categories import Category


# --------------------------------------------------------------------- input
class RoundInput(BaseModel):
    """One decrypted case, normalised."""

    game_id: int
    start_time: dt.datetime
    description: str = ""
    policy_text: str = ""
    invoice_text: str = ""
    photo_paths: list[str] = Field(default_factory=list)
    policy_hash: str = ""


class LineItem(BaseModel):
    """A single invoice line. Invoices carry NO prices - qty/unit only."""

    index: int = Field(ge=1, description="1-based line item index used by the submission API")
    description: str
    category: Category = Category.UNKNOWN
    qty: float = Field(default=1.0, ge=0.0)
    unit: str = ""
    raw: str = ""

    @field_validator("qty")
    @classmethod
    def _finite_qty(cls, v: float) -> float:
        if not math.isfinite(v) or v < 0:
            return 1.0
        return v


class ExtractedInvoice(BaseModel):
    items: list[LineItem] = Field(default_factory=list)
    currency: str = "EUR"
    notes: str = ""


class CoverageVerdict(BaseModel):
    """Per-line-item coverage judgement from the policy analysis."""

    index: int
    covered: bool = True
    #: P(this item is covered AND related to the damage). Drives the spike-at-zero mixture.
    covered_prob: float = Field(default=0.85, ge=0.0, le=1.0)
    reason: str = ""


class PolicyFacts(BaseModel):
    deductible: float = 0.0
    coverage_pct: float = 1.0
    caps: dict[str, float] = Field(default_factory=dict)
    exclusions: list[str] = Field(default_factory=list)
    verdicts: list[CoverageVerdict] = Field(default_factory=list)


class PhotoCheck(BaseModel):
    damage_type_visible: str = ""
    plausibility_flags: list[str] = Field(default_factory=list)


# ----------------------------------------------------------------- posterior
class Posterior(BaseModel):
    """Posterior over the hidden fair value t for ONE line item.

    Represented as a lognormal on the positive part mixed with a point mass at
    zero (the "not covered" outcome, where the rules state t = 0 exactly):

        t = 0                     with probability  1 - p_covered
        t ~ LogNormal(mu, sigma)  with probability  p_covered
    """

    index: int
    mu_log: float          # mean of log t, conditional on covered
    sigma_log: float       # sd of log t, conditional on covered
    p_covered: float = Field(default=1.0, ge=0.0, le=1.0)
    category: Category = Category.UNKNOWN
    qty: float = 1.0

    @property
    def median(self) -> float:
        """Conditional median of t given covered."""
        return math.exp(self.mu_log)

    @property
    def mean(self) -> float:
        """Unconditional mean of t."""
        return self.p_covered * math.exp(self.mu_log + 0.5 * self.sigma_log**2)

    def survival(self, a: float) -> float:
        """S(a) = P(t >= a). Note S(0) = 1 including the zero atom."""
        if a <= 0.0:
            return 1.0
        z = (math.log(a) - self.mu_log) / self.sigma_log
        # P(covered) * P(LogNormal >= a); the zero atom never exceeds a > 0.
        return self.p_covered * 0.5 * math.erfc(z / math.sqrt(2.0))

    def quantile(self, q: float) -> float:
        """Smallest x with P(t <= x) >= q, accounting for the atom at zero."""
        p0 = 1.0 - self.p_covered
        if q <= p0:
            return 0.0
        qc = (q - p0) / self.p_covered
        qc = min(max(qc, 1e-12), 1 - 1e-12)
        # inverse standard normal via erfcinv-free bisection on erfc
        return math.exp(self.mu_log + self.sigma_log * _probit(qc))


def _probit(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation)."""
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    pl, ph = 0.02425, 1 - 0.02425
    if p < pl:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > ph:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


# ------------------------------------------------------------------ decision
class Decision(BaseModel):
    index: int
    charge_price: float = Field(ge=0.0)      # a
    acceptance_limit: float = Field(ge=0.0)  # b
    t_hat: float = 0.0
    sigma_log: float = 0.0
    p_covered: float = 1.0
    stage: Literal["blind", "fast", "refined", "ensemble", "manual"] = "blind"
    #: The calibration actually applied when this decision was made. Recorded so
    #: the ERM fit can tell an absolute correction from an incremental one.
    calib_bias: float = 0.0
    calib_spread: float = 1.0
    rationale: str = ""

    def to_api(self) -> dict:
        return {
            "index": self.index,
            "charge_price": round(float(self.charge_price), 2),
            "acceptance_limit": round(float(self.acceptance_limit), 2),
        }


# -------------------------------------------------------------------- oracle
class TBracket(BaseModel):
    """What the public transaction log tells us about a hidden t."""

    game_id: int
    index: int
    lo: float = 0.0                 # t >= lo   (highest charge that was confirmed fair)
    hi: float | None = None         # t <  hi   (lowest charge confirmed fraudulent)
    n_fair: int = 0
    n_fraud: int = 0
    n_silent: int = 0

    @property
    def is_two_sided(self) -> bool:
        return self.hi is not None

    @property
    def width(self) -> float:
        return float("inf") if self.hi is None else self.hi - self.lo


class OpponentBound(BaseModel):
    """Interval bounds on one opponent's acceptance limit b for one line item."""

    game_id: int
    index: int
    team: str
    b_lo: float = 0.0                # accepted a  ->  b >= a
    b_hi: float | None = None        # rejected a  ->  b <  a
