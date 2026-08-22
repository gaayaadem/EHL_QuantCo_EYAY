# Claim to Fame — system spec

Living document. Reflects what the system actually does, not the original brief;
every deviation from the brief is logged in [DECISIONS.md](DECISIONS.md).

## The game, as it really works

100 games, one every 758s (12.6 min), ending 2026-08-23T09:50Z. Each game
releases an AES-encrypted case archive (already on disk in `cases/`); we fetch
its decryption key from the API at start time and have **60 seconds** to submit.

Each case contains `description.txt`, `policy.txt`, `invoices.pdf` (often several
invoices from different trades, POS numbering continuing across them), and
sometimes `photo.jpg`. **The invoice has no prices** — the `TOTAL` column is
blank. We supply, **per line item**:

- `a` — charge price, what we bill other teams
- `b` — acceptance limit, the most we will pay when billed

against a hidden fair value `t`. Uncovered items have `t = 0` exactly.

### Payoff table (from the handout)

|                    | `a ≤ t` (fair)          | `a > t` (fraud)                  |
| ------------------ | ----------------------- | -------------------------------- |
| `a ≤ b` accepted   | I pays `a`, H gets `a`  | I pays `min(a,c)`, H gets `min(a,c)` |
| `a > b` rejected   | I pays `1.5a`, H gets `a` | I pays 0, H gets 0             |

Two consequences drive everything:

1. **A fair charge is paid by every opponent regardless of accept/reject.** The
   issuer's payoff is independent of opponent behaviour when `a ≤ t`. And there
   is **no penalty for overcharging** — `a > t` merely forfeits income.
2. **Wrongful rejection costs only `0.5a`, wrongly accepting costs the full `a`.**
   Rejection is cheap.

### Decision rules (derived, see `c2f/decide.py`)

- **`b* = 33rd percentile of the t posterior.`** Accept iff `P(t ≥ a) > 2/3`.
  This sits *below* the point estimate — the brief had it above.
- **`a* = argmax_a [ N·a·S(a) + N·min(a,c)·(1−S(a))·f(a) ]`**, solved on a grid,
  clamped at the conditional median. `f(a)` is the fraction of opponents who
  would accept.

Measured on the live leaderboard: income dominates cost-savings roughly 8:1, so
`a` is where the game is won.

## Architecture

```
c2f/
  config.py     every constant; nothing numeric lives elsewhere
  models.py     Pydantic models + the lognormal-with-zero-atom posterior
  api.py        authed client: list_games, get_key, submit
  oracle.py     public leaderboard scraper -> t brackets, opponent b bounds
  cases.py      pyzipper decrypt + deterministic invoice parsing (+ fallback)
  valuate.py    OpenAI structured-output valuation, chunked and parallel
  neighbors.py  similarity prior from past line items with known t
  calibrate.py  ERM correction (bias, spread) learned from past brackets
  decide.py     a* and b* solvers — pure, unit-tested
  runner.py     the round daemon (staged submission + watchdog + PID lock)
  backfill.py   decrypt completed games to build the labelled dataset
  store.py      SQLite + JSONL round logs
  ui.py         read-only monitoring dashboard
  guard.py      claim-data leak guard
supervise.py    restarts the runner across the 20-hour tournament
```

### Round pipeline

1. **T+0** fetch key (retry loop), decrypt with `pyzipper`, parse the invoice
   deterministically from pdfplumber word coordinates (columns POS@51,
   DESC@84, AMOUNT@412, UNIT@430). No LLM — it cannot hallucinate a line item,
   and it frees the whole budget for valuation.
2. **T+~1s blind** submit a flat fallback (`a=150`, `b=50`) for every index, so
   a slow model can never drop us to the do-nothing baseline.
3. **T+~13s fast** `gpt-5.4-mini`, chunked 10 items per call in parallel.
4. **T+~20s refined** `gpt-5.4`. Whichever lands later wins (the API is
   last-write-wins); a hung call can never block a ready better one.
5. **T+55s watchdog** freeze regardless of what is in flight.
6. After the round, harvest the previous game's public results into SQLite.

### The learning loop

`/leaderboard/api` is public and unauthenticated. For every completed game it
gives one row per (issuer, reviewer, line item) with the amount the issuer
received. Only *rejected* rows are unambiguous:

- rejected + `amount > 0` ⇒ wrongful reject ⇒ `a ≤ t`, and `a == amount`
- rejected + `amount == 0` ⇒ rightful reject ⇒ `a > t`

Combining across 16 issuers brackets `t` per line item — often tightly (game 5
item 2 → `t ∈ [150, 199)`). Verified by reconciliation: recomputed income matches
`/standings` to the cent for all 17 teams, and do-nothing costs equal exactly
1.5× the fair charges faced.

Those brackets feed two things: `calibrate.py` (global correction, by direct
income maximisation) and `neighbors.py` (per-item prior from similar past
descriptions).

## Operating it

```bash
python supervise.py        # the tournament daemon — start this
python -m c2f.ui           # dashboard at http://127.0.0.1:8777
python -m c2f.backfill     # rebuild the labelled dataset
python -m c2f.guard        # check no claim data is committable
python -m pytest tests/ -q
python -m c2f.runner --once 8   # replay one game, no submission
```

`.env` holds `TEAM_API_KEY`, `OPENAI_API_KEY`, `TEAM_NAME`. Never committed.

## Compliance

Organiser rule (2026-08-22): **claim data must not be committed** — invoice
PDFs, policies, descriptions, photos — on pain of ranking penalties.
`.gitignore` excludes `cases/`, all PDFs and images, `state/` and `logs/` (the
SQLite DB and round logs contain extracted claim text). `python -m c2f.guard`
scans the working tree *and* the git index and fails loudly.

We never try a released decryption key against a game that has not started,
even though all 101 archives are local.

## Status

Live since game 7. Per-game results and current standing are on the dashboard;
`DECISIONS.md` carries the open questions.
