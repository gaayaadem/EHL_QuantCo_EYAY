# Archived Prompt: Shadow-Mode Calibration Evaluation Harness

Status: Not adopted. Counterfactual comparison produced bad results.

Build a SHADOW-MODE calibration evaluation harness. It must run entirely
offline and must not affect the live tournament loop in any way.

## Hard constraints -- read first

The runner is LIVE, submitting every ~12.6 min, PID-locked (`state/runner.lock`),
supervised by `supervise.py`, dashboard on `:8777`.

- DO NOT restart, kill, or otherwise disturb the runner or supervisor.
- DO NOT change the behaviour of the live decision path: `c2f/decide.py`,
  `c2f/valuate.py`, `c2f/calibrate.py:current()`, or the submit ladder in
  `c2f/runner.py`.
- Any edit to a module the runner imports (`oracle.py`, `store.py`) must be
  PURELY ADDITIVE with defaults that preserve today's behaviour exactly, so
  that nothing changes when the runner is next restarted.
- `state/c2f.sqlite` is held open by the live runner. Open your own connection
  READ-ONLY (`sqlite3.connect("file:...?mode=ro", uri=True)`) to avoid lock
  contention. Do not write to existing tables.
- No OpenAI calls. This is pure arithmetic over data already stored.

## Goal

Compare candidate calibration update rules against the current one, using
counterfactual replay, and decide with a pre-registered statistical test
whether any is worth promoting. Promote NOTHING automatically.