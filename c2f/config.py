"""All tunable constants. Nothing numeric is hardcoded elsewhere."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES_DIR = ROOT / "cases"
STATE_DIR = ROOT / "state"
LOGS_DIR = ROOT / "logs"
WORK_DIR = STATE_DIR / "work"
DB_PATH = STATE_DIR / "c2f.sqlite"
PRIORS_CSV = ROOT / "priors.csv"

for _d in (STATE_DIR, LOGS_DIR, WORK_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()

# ---------------------------------------------------------------- endpoints
BASE_URL = "https://c2f.public.quantco.cloud"
API_URL = f"{BASE_URL}/api"               # authed: needs X-API-Key
LEADERBOARD_API = f"{BASE_URL}/leaderboard/api"   # public, no auth

TEAM_API_KEY = os.environ.get("TEAM_API_KEY", "").strip()
TEAM_NAME = os.environ.get("TEAM_NAME", "").strip()
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()

# Optional pool of keys (comma-separated) for round-robin rotation and
# resilience. Falls back to the single primary key. Lets us spread load and
# survive one key being rate-limited or exhausted mid-tournament.
OPENAI_API_KEYS = [
    k.strip() for k in os.environ.get("OPENAI_API_KEYS", "").split(",") if k.strip()
] or ([OPENAI_API_KEY] if OPENAI_API_KEY else [])

# ---------------------------------------------------------------- models
# Measured 2026-08-22 on a 32k-token payload with a strict JSON schema:
# gpt-5.4-mini 5.5s, gpt-5.4 5.3s at reasoning.effort="low".
# NB "minimal" is NOT a valid effort for the 5.4 line; use none|low|medium|high|xhigh.
MODEL_INVOICE = "gpt-5.4-mini"     # fast stage: 12.8s chunked on a 39-item case
MODEL_POLICY = "gpt-5.4"           # coverage judgement: highest-value call, use the big model
MODEL_VISION = "gpt-5.4-mini"      # photo consistency check
REASONING_EFFORT = "low"
OPENAI_TIMEOUT_S = 25.0
# Long invoices are split into parallel chunks so latency tracks the policy
# length, not the item count. Game 8 had 39 items and one call overran the
# 55s watchdog.
VALUATION_CHUNK_SIZE = 10
OPENAI_MAX_RETRIES = 1

# ---------------------------------------------------------------- timing
# Hard window is 60s from game start_time. Staged submission ladder, seconds after T0.
T_BLIND = 2.0      # decrypt + count items -> submit flat fallback immediately
T_FAST = 15.0      # invoice extraction + price book
T_REFINED = 45.0   # + coverage judgement + photo
T_WATCHDOG = 55.0  # freeze and submit whatever we have, no matter what
SUBMIT_DEADLINE = 60.0

# ---------------------------------------------------------------- failover
# Two machines can run the same tournament for redundancy. They cannot see each
# other, and the submission API is LAST-WRITE-WINS, so without ordering the
# backup could silently overwrite a better answer from the primary with a worse
# one - the same race that cost us when several runners ran locally.
#
# The ordering is enforced purely with time, which needs no coordination:
#   primary : normal ladder, then RE-SENDS its best answer at T_CONFIRM.
#   backup  : same ladder but stops early (T_BACKUP_WATCHDOG), never re-sends.
#
# So while the primary is alive its confirm write is always last and always
# wins. If the primary is dead, the backup's earlier write is the only one and
# it stands. No heartbeat, no shared state, no split-brain.
C2F_ROLE = os.environ.get("C2F_ROLE", "primary").strip().lower()
IS_BACKUP = C2F_ROLE == "backup"

T_CONFIRM = 50.0            # primary re-sends its best here, to win the last write
T_BACKUP_WATCHDOG = 38.0    # backup must be finished before the primary confirms

SCHEDULE_POLL_S = 20.0     # how often to refresh the game schedule
PRE_ARM_S = 30.0           # spin up the round worker this long before start_time
CLOCK_SKEW_GUARD_S = 0.5   # assume our clock may be this far ahead of the server
#: How far into a round we will still enter it. A round we sit out is not
#: neutral: omitted line items default to charge 0 / accept 0, so we earn
#: nothing AND reject every fair charge at the 1.5x penalty. That cost 11,652 in
#: game 39 and 14,090 in game 49, both lost to a schedule fetch that failed in
#: the last seconds before the start. Entering late still gets the blind stage
#: in, which is worth far more than nothing.
LATE_ENTRY_S = 45.0

# ---------------------------------------------------------------- game rules
# From GAME_DESCRIPTION.md. These are facts, not tunables.
LAWYER_PENALTY_RATE = 0.5   # wrongful rejection costs the insurer a + 0.5a
CAP_MULTIPLE = 4.0          # accepted-fraud payment cap c >= 4t
N_OPPONENTS_DEFAULT = 16    # refreshed from /standings at runtime

# ---------------------------------------------------------------- decisions
# b*: accept iff P(t >= a) > ACCEPT_PROB_THRESHOLD.
# Derived: E[cost|accept] ~ a vs E[cost|reject] = 1.5*a*P(t>=a) -> threshold 1/1.5 = 2/3.
ACCEPT_PROB_THRESHOLD = 1.0 / (1.0 + LAWYER_PENALTY_RATE)   # = 2/3

# a*: argmax over a grid of the revenue functional. Grid is in units of sigma_log.
CHARGE_GRID_LO_Z = -4.0
# Never charge above the conditional median of t. The unconstrained optimum of
# a*S(a) for a lognormal has first-order condition Mills(z) = 1/sigma, so z* -> 0
# as sigma grows and turns POSITIVE above sigma ~= 0.8 - i.e. a very vague
# posterior would justify charging above our own best guess, purely on the
# strength of the lognormal right tail. That is a modelling artifact, not
# knowledge, so we clamp at z = 0. It binds only in the high-ignorance regime
# and costs almost nothing when sigma is moderate.
CHARGE_GRID_HI_Z = 0.0
CHARGE_GRID_N = 481

# Post-argmax charge uplift, applied in decide.optimal_charge and still clamped
# at the conditional median (the z<=0 rail). Motivated by the field comparison
# (games 44-70: our median charge/floor 0.75, 14th of 16 teams, while Oasis and
# error404 sit at 0.87-0.88 with comparable or lower fraud) and validated on
# split windows so it does not repeat the regime-dependent bias mistake:
# replayed income at gamma=1.05 was +13,383 on games 44-58 AND +7,132 on games
# 59-73 (+20,515 combined, fraud crossings +5 of 293 items). gamma=1.10 flips
# RAISED TO 1.10 after re-running the sweep with the precedent floors and the
# coverage gate live (the sweep below predated both, so it no longer described
# the pipeline). Decisions rebuilt from the stored posterior, NET vs gamma=1.00:
#     gamma   games 55-70   games 71-82   combined
#     1.05        -637         +6,058      +5,421
#     1.10      +2,869        +10,866     +13,736
#     1.15      +5,790         +8,183     +13,972
#     1.20     +10,977         -7,439      +3,538   <- regime-dependent, rejected
# 1.10 and 1.15 both clear the both-windows-positive bar; 1.10 wins the RECENT
# window, which is the regime we are in. Why the margin is the right lever at
# all: a/floor = 0.76 decomposes as model accuracy (median/floor = 0.92) x rule
# margin (a/median = 0.77), so the under-charging is the rule giving away its own
# median, not the model being wrong. Across the corpus under-charging forfeits
# 591k against 315k forfeited to over-charging, and items landing at 0.8-1.0 of
# floor earn 9,577 each against 3,697 for items below 0.6.
#
# Original 1.05 finding, kept for the record: gamma=1.10 measured
# negative (-7,140) on the early window, so 1.05 was the largest regime-robust
# setting. The replay ignores accepted-fraud income on crossed charges, so this
# estimate is conservative.
CHARGE_UPLIFT = 1.10

# Safety rails while the price book is still cold.
BLIND_CHARGE_EUR = 150.0      # flat a used by the T+2s blind submission
BLIND_ACCEPT_EUR = 50.0      # flat b used by the T+2s blind submission
MIN_SIGMA_LOG = 0.05         # never let a category collapse to certainty
MAX_SIGMA_LOG = 1.20         # cap on ignorance
PRIOR_SIGMA_LOG_UNKNOWN = 0.90   # sigma for category "unknown"

# Blind values tuned on the observed bracket distribution: a flat 150 was
# provably fair on 19 of 61 historical line items, and the guaranteed-income
# curve is nearly flat from 125 to 300.

# --- neighbour prior -------------------------------------------------------
# DISABLED after measurement. The similarity prior built from past line items
# never earned its place: -0.0% end-to-end when introduced, log-MAE 0.79-0.82
# vs the model's own 0.755 at every similarity threshold, and finally -6.6%
# expected income on games 14-16. Its coverage override also caused the single
# worst item of game 20 (charged 42 where t >= 432, and b = 0 wrongly rejecting
# eight fair claims, ~7.5k lost).
# Kept behind a flag, not deleted: with several hundred more labelled items the
# matching may sharpen enough to pay. Re-validate with state/nbdecide.py.
USE_NEIGHBOUR_PRIOR = False

# --- precedent / rulebook injection ---------------------------------------
# Feed our own published outcomes back into the valuation prompt: a small
# induced rulebook plus the k nearest past line items WITH their recovered
# brackets. Distinct from the (disabled) neighbour prior, which blended a number
# into the posterior after the fact; this changes the model's INPUT so it can
# reason about which precedent applies and scale it by quantity.
# Leave-one-game-out over 8 games / 132 labelled items decided these
# separately, because they behave differently:
#
#   rulebook only : coverage 85% (unchanged), income +2.9%, bracket hit 17->25%
#   + precedent   : coverage 85% -> 77%,      income +6.5%, bracket hit 26%
#
# The rulebook is a strict improvement, so it is ON. Per-item precedent buys
# another ~3.6% of charge income but regresses coverage by 8 points, and a
# coverage error also forces b = 0 (33rd-percentile rule), whose wrongful-
# rejection cost the income metric does NOT capture - that exact mechanism cost
# ~7.5k on a single line item in game 20. Not worth it on this evidence.
USE_RULEBOOK = True
USE_PRECEDENT = False

# --- precedent as a charge FLOOR (not as prompt text) ----------------------
# Re-measured the disabled precedent injection on games 71-75 with the corpus
# restricted to earlier games and the "use for value only" guard in place:
#   precedent OFF  value log-dist 0.424   coverage false-neg 18/63 (29%)
#   precedent ON   value log-dist 0.368   coverage false-neg 24/63 (38%)
# So the original decision stands - it does help value, but it still poisons
# the coverage call even when told not to, and a coverage false-negative forces
# b = 0 and pays 1.5x on every fair charge. USE_PRECEDENT stays off.
#
# The same evidence applied AFTER the decision rule cannot touch coverage at
# all, because the model never sees it. If this exact line description has been
# settled in an earlier game, never charge far below what that work proved to
# be worth. Replay on games 55-75 (206 items, 56% with an exact prior-game
# match) at k = 0.8: +41,772 income for 4 new fraud crossings, positive in
# every sub-window (+12,606 / +4,239 / +24,927). k = 1.0 earns more but doubles
# the crossings, so 0.8 is the conservative setting.
USE_PRECEDENT_FLOOR = True
# Stepped 0.8 -> 0.9 -> 1.0, each notch validated on both windows before
# shipping. Sweep (uplift/floors/gate rebuilt from stored posteriors, corrected
# cost accounting), NET vs k=0.8:
#     k=0.9   +9,120 (games 55-70)   +30,012 (games 71-87)
#     k=1.0  +20,357                 +76,732
# Live confirmation of the 0.9 step: charge/floor went 0.78 -> 0.92 -> 0.89 over
# games 87-89 with 1 fraud crossing in 26 items and 942 of accepted-fraud cost.
# k=1.0 targets the bucket where the leader actually beats us: covered items
# with a bracket centre of 200-800, where we sit at charge/floor 0.79 with
# 104,491 of income headroom and 81% of those items have an exact precedent.
PRECEDENT_FLOOR_K = 1.0

# The same floor is applied to b. Games 75/76 lost 27,007 and 13,447 to
# WRONGFUL-REJECTION penalties against only 5,198 and 0 of accepted fraud - the
# damage is b sitting under the truth, not b sitting over it. A charge below a
# level this exact line has already proven to be worth is almost certainly fair,
# so rejecting it just buys the 1.5x penalty. Replay on games 55-77 against
# every real opponent charge, k = 0.8: cost -26,962 with accepted fraud
# UNCHANGED (44,494 at every k tested, because the newly accepted charges all
# sat below the proven floor). k = 0.9 saves more still; 0.8 keeps a margin for
# the case where the same wording carries a much smaller quantity (g26 vs g37
# tiles differed 20x on near-identical text).
USE_PRECEDENT_B_FLOOR = True

# Only apply either floor when the model believes the item is actually covered.
# A precedent says what this KIND of work has been worth; whether it is covered
# is a property of THIS case's policy, and letting a cross-case price override a
# case-specific coverage judgement is what cost us game 80: the floor helped on
# every item the model believed covered (p_cov 0.62-0.96: +815, +2345, +1344)
# and hurt on every item it doubted (p_cov 0.12-0.17: -138, -1793, -3089).
# Replay games 55-80 with decisions rebuilt from the stored posterior, floor on
# both sides, NET vs no floor at all:
#   gate 0.00 (ungated)  +63,437   accepted-fraud cost 81,006
#   gate 0.50            +75,237   accepted-fraud cost 59,234
# and gate 0.50 wins in BOTH sub-windows (55-70: +17,414 vs +14,380;
# 71-80: +57,823 vs +49,058), so this is a strict improvement on the ungated
# floor rather than a regime bet. It only ever makes the floor fire less often.
PRECEDENT_FLOOR_MIN_PCOV = 0.5

# Probability mass we put on "this item is not covered at all" (t = 0) when the
# policy analysis is uncertain. A covered-item posterior is mixed with a spike at 0.
UNCOVERED_PRIOR = 0.15

# Never let coverage doubt drive the charge to zero. There is no penalty for
# overcharging as issuer, so an item we believe is uncovered is free
# optionality: if we are wrong we collect, if we are right we get 0 either way.
# Game 8 lost ~12k of income on one line item priced at EUR 1 whose true t was
# at least 765.
MIN_P_COVERED = 0.12
