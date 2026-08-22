# Two-machine failover

## Was it already like this? No.

Both machines would have submitted independently with no knowledge of each
other. The submission API is **last-write-wins**, so whichever finished *later*
would win — including a worse answer overwriting a better one. That is the same
race that cost us when three runners were accidentally live on one machine.

## How it works now

Ordering is enforced with time alone. No heartbeat, no shared database, no
split-brain risk:

| role | ladder | stops at | re-sends? |
| --- | --- | --- | --- |
| **primary** (this PC) | blind → fast → ensemble | T+55s | **yes, at T+50s** |
| **standby** (other PC) | blind → fast → ensemble | **T+38s** | never |

- While the primary is alive, its **confirm write at T+50s is always the last
  one the server sees**, so the standby can never overwrite it.
- If the primary is dead, the standby's write (by T+38s) is the only one and it
  stands.
- Both are inside the 60s deadline with margin.

Nothing needs to detect a failure. The standby always submits; it simply always
loses the race when the primary is healthy.

## Setting up the standby machine

1. **Copy `.env`** — it is gitignored, so it is NOT in the clone. It carries the
   team key, the OpenAI key pool and `TEAM_NAME`.

2. **Set the role.** This is the only difference between the machines:

   PowerShell (persists for the user):
   ```
   [Environment]::SetEnvironmentVariable("C2F_ROLE","backup","User")
   ```
   Or add `C2F_ROLE=backup` to the standby's `.env`.

   Verify before starting:
   ```
   python -c "from c2f import config; print(config.C2F_ROLE, config.IS_BACKUP)"
   ```
   It must print `backup True`. If it prints `primary False`, both machines will
   re-send at T+50s and the ordering guarantee is gone.

3. **Copy `cases/`** — all 101 encrypted archives. Without them the standby
   cannot decrypt anything. They are gitignored too (organiser rule: claim data
   must never be committed).

4. **Seed the calibration.** The standby has no submission history, so it would
   cold-start at the defaults, which are materially worse than what we have
   learned. Copy **`state/calibration.json`** across; the runner prefers it
   whenever it has fewer than 25 local paired observations. Re-copy occasionally
   — the primary rewrites it every round.

   Optionally copy `state/c2f.sqlite` too for the full history, but do it while
   the primary is between rounds.

5. **Install deps and start:**
   ```
   pip install pyzipper openai pdfplumber pydantic fastapi uvicorn
   python supervise.py
   ```

6. **Confirm the role in the log.** The first line reads:
   ```
   runner starting (dry_run=False) role=BACKUP [standby: stops at T+38s, never re-sends]
   ```

## Checking it is working

On the standby, rounds should complete by ~T+38s and show **no** `confirmed …`
line. On the primary you should see, every round:

```
submitted N items (ensemble) at T+26.3s
confirmed N items at T+50.0s (primary wins last write)
```

If the primary goes down, the standby keeps submitting and you lose nothing
except the primary's slightly longer thinking time.

## Costs and caveats

- **Double OpenAI spend.** Irrelevant here: ~$5 used of ~$300.
- **The standby's own history diverges.** It records only the rounds it played,
  so its locally-fitted calibration will lag. The snapshot file is the fix.
- **Do not run two primaries.** Both would re-send at T+50s and race, which is
  worse than either alone. The check in step 2 exists for this reason.
- Power outage on the primary is exactly the case this covers: the standby
  simply becomes the only writer, with no action needed from you.
