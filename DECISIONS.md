# DECISIONS

Every assumption and design choice made while building, one line each, newest
section last. Reconcile against the official handout / organiser answers.

## Corrections to the original brief (verified against the real game)

- **Submission is PER LINE ITEM, not per case.** `PUT /api/games/{id}/submissions`
  takes `[{index, charge_price, acceptance_limit}]`. Observed item counts: 18, 7,
  2, 15, 17, 2, 6, 39, 16.
- **Invoices contain NO prices.** The `TOTAL` column is blank - that is the
  number we supply. So the LLM does not extract prices; it estimates them.
- **Penalties are fully specified, not TBD.** Lawyer penalty is exactly `0.5a`;
  accepted-fraud cap `c >= 4t`. No constant was left to guess.
- **`b` belongs BELOW `t_hat`, not above.** The brief's `b = t_hat + 1.5*sigma`
  is backwards under the real payoff table. Derivation in `c2f/decide.py`;
  simulation puts our rule at 5.7x the brief's rule (net 745,975 vs 130,394),
  almost entirely on the cost side.
- **`a < t_hat < b` is NOT an invariant.** The brief asserted it; it is false.
  Both `a` and `b` sit below `t_hat`, and `b < a` is common and correct - they
  answer different questions.
- **Outcomes are public, not manually entered.** The `/leaderboard/api`
  endpoints need no authentication and reveal every team's charge and every
  accept/reject, so L5 feedback is fully automatic.
- **Manual/dashboard submission was dropped.** 96 rounds x 60s across a 20-hour
  overnight schedule; a human-in-the-loop design would forfeit most of the
  tournament. User confirmed fully autonomous.
- **Per-case `t` is not summed from line items.** Each line item is one trade at
  one quantity, so `t_i = qty_i * unit_price` exactly - a lognormal, no
  Gaussian-sum approximation needed. The brief's `sigma^2 = sum(qty_i^2 sigma_i^2)`
  applied to a whole-case `t` that we never actually submit.

## Game mechanics established by reconciliation (not guesses)

- `amount` in the transactions feed = **what the issuer received**, confirmed by
  `sum(amount over issuer rows) == income` to the cent for all 17 teams.
- Do-nothing cost `== 1.5 * sum(fair charges faced)`, confirmed exactly
  (8,945.06 x 1.5 = 13,417.59). This pins the 0.5a penalty.
- Therefore: rejected+`amount>0` => `a <= t` and `a == amount`;
  rejected+`amount==0` => `a > t`; accepted rows are ambiguous.
- **A fair charge is paid by every opponent regardless of accept/reject.** The
  issuer's payoff does not depend on opponent behaviour at all when `a <= t`.
- **There is no penalty for overcharging as issuer** - only forfeited income.
  This makes a doubtful item free optionality, which drives the `MIN_P_COVERED`
  floor.

## Modelling choices (ours, revisit if wrong)

- `t` per line item modelled as lognormal-with-atom-at-zero: `t = 0` with prob
  `1 - p_covered`, else `LogNormal(mu, sigma)`. The atom is required because the
  rules state `t = 0` exactly for uncovered items.
- **Charge clamped at the conditional median (`z <= 0`).** Unclamped, `argmax
  a*S(a)` solves `Mills(z) = 1/sigma` and turns positive above `sigma ~ 0.8`,
  i.e. a vague posterior would justify charging above our own best guess purely
  on the lognormal right tail. Judged a modelling artifact, not knowledge.
- **Calibration is empirical risk minimisation, not moment matching.** The median
  residual says the model is ~4% unbiased about where `t` sits, which is true and
  useless: charging at the centre fails half the time. We optimise expected
  income over historical brackets instead.
- **Widening `sigma` is deliberately not the main calibration lever**, because of
  the Mills-ratio effect above - it pulls the charge back up. A direct log shift
  (`bias`) is the honest control.
- Cold-start calibration `(bias, spread) = (-0.30, 1.30)`, softer than the raw
  optimum on 40 points to avoid overfitting; ERM takes over at 25+ paired rows
  and shrinks toward the default until 120.
- `t` assumed **log-uniform inside its recovered bracket** when scoring
  calibration; one-sided `[lo, inf)` brackets capped at `1.6*lo` so an unknown
  ceiling cannot dominate the objective. `ONE_SIDED_MULT` is a guess.
- Rows without `p_covered` (games 7-8, pre-schema-change) are **excluded** from
  calibration rather than approximated - `t_hat` is coverage-weighted and mixing
  it with the conditional median double-counts coverage doubt.
- Blind fallback `a = 150`: provably fair on 19 of 61 historical line items, and
  the guaranteed-income curve is nearly flat from 125 to 300.
- Price book (`categories.py`, `priors.csv`) is currently **only a cold-start
  fallback**, not in the hot path - see Open questions.

## Operational

- `pyzipper` instead of shelling out to `7z` as the starter script does: 7-Zip is
  not installed here, and it removes a subprocess from the 60s hot path.
- Invoice parsing is **deterministic** (pdfplumber word coordinates, fixed
  columns POS@51/DESC@84/AMOUNT@412/UNIT@430), not an LLM call. Frees the whole
  budget for valuation and cannot hallucinate a line item.
- Staged submission ladder relies on the documented last-write-wins behaviour.
- `gpt-5.4-mini` chunked does 39 items in 12.8s; a single un-chunked `gpt-5.4`
  call on the same case took 70s and blew the watchdog in game 8.
- Chunks each receive the **full** policy and damage description; only the
  line-item list is split, so no coverage context is lost.
- Runner holds a PID lockfile. Three instances were accidentally live at once
  during development; they race on last-write-wins and the loser's worse stage
  can silently overwrite the winner's.

## Compliance

- Organiser rule (2026-08-22): claim data must not be committed to a public repo,
  on pain of ranking penalties. `.gitignore` excludes `cases/`, all PDFs/images,
  `state/`, `logs/`; `python -m c2f.guard` actively scans the tree and git index.
- Public leaderboard scraping: user confirmed acceptable as published results. It
  is the official leaderboard UI's own API and exposes completed rounds only.
- **We never try a released key against a not-yet-released case**, even though
  all 101 archives are local - that would be obtaining a case early.

## Open questions for the organisers / user

- What is the absolute floor on the accepted-fraud cap `c`? Stated only as
  `c >= 4t` and "never below an absolute floor". Affects how much upside there is
  in charging high on items we believe are uncovered.
- Is post-hoc scraping of the public transactions view definitely in bounds?
  Worth a direct confirmation given it is our main edge.
- `priors.csv` numbers are all marked ESTIMATE and need review, though they
  currently only matter as a fallback.
- Should the price book be revived as a **description-similarity prior**? We now
  have brackets joined to line-item text, and repeated descriptions ("Vehicle
  costs" appeared 4x in one case with consistent brackets) suggest nearest
  neighbour on past descriptions would beat the category enum.

## Measured during the live tournament

- **`gpt-5.4-mini` is not worse than `gpt-5.4` at this task.** Head-to-head on
  games 7, 9, 10, 11 (expected income against recovered brackets): mini 140,888
  vs full 136,771, mini ahead in 3 of 4 rounds. Within noise, but mini is ~5x
  faster (12.8s vs 70s on a 39-item case), which buys watchdog margin.
- Consequently the two models are **ensembled** rather than one overwriting the
  other: geometric mean in log space, and `sigma` widened to at least their
  disagreement. Model disagreement is real evidence of uncertainty that neither
  model's own stated band captures.
- **`p_covered` is well calibrated.** Game 10: all four items the model put at
  `p_cov=0.12` had true `t` under 72; both items at `p_cov>0.9` were covered
  (`t >= 7225` and `t >= 404`). So `b = 0` on doubtful items is correct, not a bug.
- **We undercharge badly on high-confidence, high-value items.** Game 10 item 3:
  we charged 4,034 against a true `t >= 7,225`, forfeiting ~51k of income. The
  blanket `-0.30` shift costs most exactly where the stakes are highest. Left to
  the ERM calibration to correct once it has enough paired rows rather than
  hand-tuned on 6 observations.
- The neighbour prior currently shows **no measured end-to-end gain** (-0.0% on
  games 7-9) despite 53% leave-one-game-out bracket accuracy. Kept because it
  fires on only 36 of 122 items today and the labelled set grows ~15/round, but
  it is not yet earning its place - recheck around game 30.
- **Like-for-like we are level with the leader.** Over games 7-9, the only ones
  we played: net 40,322 (us) vs 40,750 (error404 ai), 38,174 (AsianSuperNerds).
  Our league position reflects the 6 rounds we missed before going live, not
  per-round performance.

## Reliability

- `supervise.py` restarts the runner on any exit, with backoff, and clears the
  stale PID lock left by a hard kill. Verified by killing the runner mid-flight.
- Invoice parsing has a layout-independent fallback: if the column geometry ever
  stops matching, a loose "line starts with an integer" scan still yields line
  items. Returning zero items forfeits the entire round, so this failure mode is
  worth the extra code.

## Post-game-13 tuning round (competitor-data review)

- **Root cause of the income gap was `ONE_SIDED_MULT`, not the bias itself.**
  ~40% of brackets are one-sided `[lo, inf)`. At 1.6 the ERM objective credited
  phantom upside there and recommended bias `+0.27`, which would charge a median
  **1.28x the proven-fair floor** - i.e. straight into fraud. Set to **1.35**,
  grounded in the observed two-sided `hi/lo` median of 1.34 (n=78). ERM then
  recommends a sane `-0.08`.
- Added `BIAS_CAP = +0.15` / `BIAS_FLOOR = -0.45` as a hard rail so no future
  fit can push us to charge materially above the model's own estimate.
- ERM bias delta grid extended to `+0.6` (was saturating at the old `+0.4`
  ceiling, hiding the true optimum) and shrinkage denominator `120 -> 90`.
- **Live effect: median `a/t_floor` moved 0.53 -> 0.66 -> 0.77** across games
  12-13, 15-17, 18, versus the field benchmark of ~0.67. Rank 5 -> 3.

### Cost side deliberately left alone

A counterfactual sweep of the `b` bias over games 7-13 showed total cost is
**flat (~225k) across the whole range** - raising `b` only trades wrongful-
rejection penalties for accepted fraud. Our 471 wrongful rejections are the
correct price of uncertainty, not a defect. We accept only 10% of fraud thrown
at us, the best of all 17 teams.

### Stronger models do NOT help (tested, rejected)

With ~$300 of additional budget available, backtested on labelled games 14-16:

| model | log-MAE | exp. income (game 15) | latency |
| --- | --- | --- | --- |
| gpt-5.4-mini / low | 0.755 | **47,917** | 9s |
| gpt-5.4 / medium   | 0.706 | -      | 34s |
| gpt-5.5 / low      | **0.694** | 41,866 | 14s |

`gpt-5.5` is measurably more *accurate* yet earns **less**. Under this payoff
the objective is landing UNDER `t`, not being close to it, so a better central
estimate does not convert into income. Kept `gpt-5.4-mini`. Budget is not the
constraint; the asymmetric loss is.

- Multi-key pool added (`OPENAI_API_KEYS`, round-robin in `valuate.client()`)
  for rate-limit resilience, not for model upgrades.
- `guard.py` now skips itself when scanning for secrets - it necessarily
  contains the detection regexes, which produced a permanent false positive.
