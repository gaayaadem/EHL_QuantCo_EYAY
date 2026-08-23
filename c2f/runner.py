"""The round daemon.

One game every ~758s, each with a hard 60s submit window. The API is explicitly
last-write-wins, so we submit a ladder of progressively better answers and let
each overwrite the previous:

    T+~2s   blind    decrypt, count line items, submit a flat fallback
    T+~20s  fast     cheap model valuation
    T+~45s  refined  big model valuation
    T+55s   watchdog freeze and stop, whatever is still in flight

The blind stage is the important one for robustness: it costs one API call and
guarantees we are never sitting at the do-nothing baseline (which measured
-4,472 per game on the live leaderboard) just because OpenAI was slow.

Run:  python -m c2f.runner            # live loop
      python -m c2f.runner --once N   # replay a single game, no submission
"""
from __future__ import annotations

import argparse
import atexit
import os
import subprocess
import concurrent.futures as cf
import datetime as dt
import sys
import time
import traceback

from c2f import api, cases, config, decide, neighbors, oracle, store, valuate
from c2f.models import Decision


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


# ------------------------------------------------------------------ stages
def blind_decisions(indices: list[int]) -> list[Decision]:
    """Flat fallback, tuned on the historical bracket distribution.

    A flat 150 was fair on 19 of 61 observed line items; the guaranteed-income
    curve is nearly flat between 125 and 300, so this is a robust choice that
    does not depend on knowing anything about the case.
    """
    return [
        Decision(
            index=i,
            charge_price=config.BLIND_CHARGE_EUR,
            acceptance_limit=config.BLIND_ACCEPT_EUR,
            stage="blind",
            rationale="flat fallback",
        )
        for i in indices
    ]


def decisions_from_estimates(
    estimates: dict[int, dict],
    invoice,
    n_opponents: int,
    stage: str,
    calib_bias: float = 0.0,
    calib_spread: float = 1.0,
    nb_index=None,
    floors: dict[str, float] | None = None,
) -> list[Decision]:
    out = []
    for it in invoice.items:
        post = valuate.to_posterior(
            it.index,
            estimates.get(it.index),
            qty=it.qty,
            calib_bias=calib_bias,
            calib_spread=calib_spread,
        )
        if nb_index and config.USE_NEIGHBOUR_PRIOR:
            prior = neighbors.lookup(nb_index, it.description, it.qty)
            post = neighbors.blend(post, prior)
        d = decide.decide(post, n_opponents=n_opponents, stage=stage,
                          calib=(calib_bias, calib_spread))
        # This exact line has been settled before: do not charge far under what
        # it proved to be worth. Charge side only - b and the coverage call are
        # untouched, which is the whole reason this is not a prompt injection.
        if floors:
            from c2f.rulebook import _norm_desc
            pf = floors.get(_norm_desc(it.description))
            if pf and post.p_covered >= config.PRECEDENT_FLOOR_MIN_PCOV:
                floor = config.PRECEDENT_FLOOR_K * pf
                if floor > d.charge_price:
                    d.charge_price = floor
                # Same evidence on the review side: do not reject a charge that
                # sits below what this line has already proven to be worth.
                if config.USE_PRECEDENT_B_FLOOR and floor > d.acceptance_limit:
                    d.acceptance_limit = floor
        out.append(d)
    return out


# ------------------------------------------------------------- one round
def play(game_id: int, start_time: dt.datetime, dry_run: bool = False) -> None:
    # In a replay the real start_time is long past, so measure the budget from
    # now instead - otherwise the watchdog fires before the first model call.
    t_zero = _now() if dry_run else start_time
    budget = config.T_BACKUP_WATCHDOG if config.IS_BACKUP else config.T_WATCHDOG
    deadline = t_zero + dt.timedelta(seconds=budget)
    conn = store.connect()
    best: list[Decision] = []

    def elapsed() -> float:
        return (_now() - t_zero).total_seconds()

    def send(decisions: list[Decision], stage: str) -> None:
        nonlocal best
        if not decisions:
            return
        best = decisions
        if dry_run:
            log(f"  [dry-run] would submit {len(decisions)} items ({stage})")
            return
        try:
            api.submit(game_id, decisions)
            store.record_submission(conn, game_id, decisions)
            log(f"  submitted {len(decisions)} items ({stage}) at T+{elapsed():.1f}s")
        except Exception as e:
            log(f"  !! submit failed ({stage}): {e}")

    # ---- decrypt -----------------------------------------------------------
    key = None
    for attempt in range(12):
        try:
            key = api.get_key(game_id, timeout=4.0)
            break
        except Exception as e:
            if attempt == 0:
                log(f"  key not ready ({e}); retrying")
            time.sleep(0.4)
    if key is None:
        log("  !! never got the decryption key; aborting round")
        return

    case_dir = cases.decrypt(game_id, key)
    ri, invoice = cases.load_round(game_id, start_time, case_dir)
    indices = [it.index for it in invoice.items]
    log(f"  decrypted at T+{elapsed():.1f}s: {len(indices)} line items, "
        f"policy {len(ri.policy_text)} chars, photos {len(ri.photo_paths)}")
    store.upsert_line_items(conn, game_id, invoice.items)
    store.log_event("round_start", {"game_id": game_id, "n_items": len(indices)})

    if not indices:
        log("  !! no line items parsed; submitting nothing")
        return

    # ---- blind -------------------------------------------------------------
    send(blind_decisions(indices), "blind")

    n_opp = _opponent_count()
    bias, spread = _calibration(conn)
    nb_index = []
    if config.USE_NEIGHBOUR_PRIOR:
        try:
            nb_index = neighbors.load_index(conn)
            log(f"  neighbour index: {len(nb_index)} labelled past line items")
        except Exception as e:
            log(f"  neighbour index unavailable: {e}")

    # Extra prompt context built from our own published outcomes. Loading is
    # wrapped because a missing or malformed rulebook must never cost a round.
    book = prec_index = None
    if config.USE_RULEBOOK:
        try:
            from c2f import rulebook as rb
            book = rb.load_rulebook()
            n_rules = len(book.get("induced", [])) + len(book.get("handwritten", []))
            if n_rules == 0:
                # state/ is gitignored, so a freshly cloned machine has no
                # rulebook and would run with the flag on but no content -
                # a silent downgrade. Say so loudly instead.
                book = None
                log("  !! RULEBOOK EMPTY - state/rulebook.json missing or blank. "
                    "USE_RULEBOOK is on but nothing will be injected. "
                    "Copy state/rulebook.json from the other machine, or run "
                    "`python -m c2f.rulebook --rebuild`.")
            else:
                log(f"  rulebook: {n_rules} rules")
        except Exception as e:
            log(f"  rulebook unavailable: {e}")
    if config.USE_PRECEDENT:
        try:
            from c2f import rulebook as rb
            prec_index = rb.build_index(rb.load_corpus())
            log(f"  precedent index: {len(prec_index)} labelled past line items")
        except Exception as e:
            log(f"  precedent index unavailable: {e}")

    floors = None
    if config.USE_PRECEDENT_FLOOR:
        try:
            from c2f import rulebook as rb
            floors = rb.precedent_floors()
            hits = sum(1 for it in invoice.items
                       if rb._norm_desc(it.description) in floors)
            log(f"  precedent floors: {len(floors)} known lines, "
                f"{hits}/{len(invoice.items)} matched this invoice")
        except Exception as e:
            log(f"  precedent floors unavailable: {e}")

    # ---- fast + refined in parallel ---------------------------------------
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        fut_fast = ex.submit(
            valuate.valuate, ri, invoice,
            config.MODEL_INVOICE, "low", config.OPENAI_TIMEOUT_S,
            prec_index, book,
        )
        fut_ref = ex.submit(
            valuate.valuate, ri, invoice,
            config.MODEL_POLICY, config.REASONING_EFFORT, config.OPENAI_TIMEOUT_S + 15,
            prec_index, book,
        )

        # Submit as soon as either model lands, then upgrade to the ensemble of
        # both. Neither model dominates the other head-to-head, so the second
        # result must not simply overwrite the first - it joins it.
        stage_of = {fut_fast: "fast", fut_ref: "refined"}
        got: dict[str, dict] = {}
        pending = set(stage_of)

        while pending:
            remaining = (deadline - _now()).total_seconds()
            if remaining <= 0:
                log(f"  watchdog at T+{elapsed():.1f}s; {len(pending)} call(s) abandoned")
                break
            done, pending = cf.wait(
                pending, timeout=max(0.1, remaining), return_when=cf.FIRST_COMPLETED
            )
            for fut in done:
                stage = stage_of[fut]
                try:
                    got[stage] = fut.result()
                except Exception as e:
                    log(f"  {stage} failed: {e}")
                    continue

            if not got:
                continue
            if len(got) > 1:
                est, label = valuate.merge(*got.values()), "ensemble"
            else:
                est, label = next(iter(got.values())), next(iter(got))
            ds = decisions_from_estimates(est, invoice, n_opp, label, bias,
                                          spread, nb_index, floors)
            send(ds, label)

    # The primary re-sends its best answer late so that, whenever it is alive,
    # its write is the last one the server sees and the backup can never
    # overwrite it. Costs one extra API call and nothing else.
    if best and not dry_run and not config.IS_BACKUP:
        wait = (t_zero + dt.timedelta(seconds=config.T_CONFIRM) - _now()).total_seconds()
        if wait > 0:
            time.sleep(wait)
        try:
            api.submit(game_id, best)
            log(f"  confirmed {len(best)} items at T+{elapsed():.1f}s (primary wins last write)")
        except Exception as e:
            log(f"  !! confirm failed: {e}")

    log(f"  round done at T+{elapsed():.1f}s; final stage = "
        f"{best[0].stage if best else 'none'}")
    store.log_event("round_end", {
        "game_id": game_id,
        "stage": best[0].stage if best else "none",
        "decisions": [d.model_dump() for d in best],
    })


def due_game(schedule: list[dict], played: set[int]) -> dict | None:
    """The soonest game we still owe a submission, including one already running.

    api.next_game() only ever returns games that have NOT started, so the moment
    a start instant passes the round becomes invisible. If the schedule fetch
    happens to fail in those last seconds the round is skipped in silence - that
    is how games 39 and 49 were lost. A round stays playable until its submit
    window closes, so a game that started seconds ago is still worth entering.
    """
    now = _now()
    due = [
        g for g in schedule
        if g["id"] not in played and g["id"] != 0
        and (now - api._parse(g["start_time"])).total_seconds() <= config.LATE_ENTRY_S
    ]
    return min(due, key=lambda g: api._parse(g["start_time"])) if due else None


def _opponent_count() -> int:
    try:
        return max(1, len(oracle.standings()) - 1)
    except Exception:
        return config.N_OPPONENTS_DEFAULT


#: Calibration is expensive (a grid search over every labelled row) and it only
#: changes when new brackets are harvested, i.e. once per round. Computing it
#: inside the 60s submission window cost ~31s in game 36 and nearly tripped the
#: watchdog. It is now refreshed between rounds and merely read during one.
_CALIB_CACHE: tuple[float, float] | None = None


#: Portable snapshot of the fitted calibration. The standby machine has no
#: submission history of its own, so without this it would cold-start at the
#: defaults - materially worse than what the primary has learned. Copy this one
#: small file across (or sync it) and the standby inherits the fit immediately.
CALIB_FILE = config.STATE_DIR / "calibration.json"


def refresh_calibration(conn) -> tuple[float, float]:
    """Recompute the calibration. Call BETWEEN rounds, never inside one."""
    global _CALIB_CACHE
    try:
        from c2f import calibrate
        t0 = time.time()
        n_pairs = len(calibrate.pairs(conn))
        if n_pairs < calibrate.MIN_PAIRS_FOR_ERM:
            # Cold machine: prefer a snapshot from the primary over the defaults.
            snap = _load_calib_snapshot()
            if snap:
                _CALIB_CACHE = snap
                log(f"  calibration: only {n_pairs} local pairs; using snapshot "
                    f"bias={snap[0]:+.3f} spread={snap[1]:.2f}")
                return _CALIB_CACHE
        _CALIB_CACHE = calibrate.current(conn)
        log(f"  calibration refreshed in {time.time() - t0:.1f}s -> "
            f"bias={_CALIB_CACHE[0]:+.3f} spread={_CALIB_CACHE[1]:.2f}")
        _save_calib_snapshot(_CALIB_CACHE, n_pairs)
    except Exception as e:
        log(f"  calibration refresh failed: {e}")
    return _CALIB_CACHE or (calibrate_default())


def _save_calib_snapshot(calib: tuple[float, float], n_pairs: int) -> None:
    import json
    try:
        CALIB_FILE.write_text(json.dumps(
            {"bias": calib[0], "spread": calib[1], "n_pairs": n_pairs,
             "saved_at": _now().isoformat()}), encoding="utf-8")
    except OSError:
        pass


def _load_calib_snapshot() -> tuple[float, float] | None:
    import json
    try:
        d = json.loads(CALIB_FILE.read_text(encoding="utf-8"))
        return float(d["bias"]), float(d["spread"])
    except Exception:
        return None


def calibrate_default() -> tuple[float, float]:
    try:
        from c2f import calibrate
        return calibrate.DEFAULT_BIAS, calibrate.DEFAULT_SPREAD
    except Exception:
        return 0.0, 1.0


def _calibration(conn) -> tuple[float, float]:
    """Read the cached calibration. Never computes inside the hot path."""
    if _CALIB_CACHE is not None:
        return _CALIB_CACHE
    return calibrate_default()


# ------------------------------------------------------------------- loop
def _acquire_lock() -> bool:
    """Refuse to start if another runner is already live.

    Two runners race on the same game and last-write-wins means the loser's
    older, worse stage can silently overwrite the winner's refined answer. This
    happened during development and is invisible in the logs, so guard it.
    """
    lock = config.STATE_DIR / "runner.lock"
    if lock.exists():
        try:
            pid = int(lock.read_text().strip())
        except (ValueError, OSError):
            pid = -1
        if pid > 0 and _pid_alive(pid):
            log(f"!! another runner is already running (pid {pid}); refusing to start")
            return False
        log(f"clearing stale lock (pid {pid} not alive)")
    lock.write_text(str(os.getpid()))
    atexit.register(lambda: lock.unlink(missing_ok=True))
    return True


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True, text=True,
        ).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main_loop(dry_run: bool = False) -> None:
    log(f"runner starting (dry_run={dry_run}) role={config.C2F_ROLE.upper()}"
        f"{' [standby: stops at T+%.0fs, never re-sends]' % config.T_BACKUP_WATCHDOG if config.IS_BACKUP else ''}")
    if not config.TEAM_API_KEY:
        log("!! TEAM_API_KEY missing - cannot submit")
        return
    if not _acquire_lock():
        return
    try:
        refresh_calibration(store.connect())
    except Exception as e:
        log(f"initial calibration failed: {e}")
    played: set[int] = set()
    missed: set[int] = set()
    started_at = _now()
    #: Last schedule we successfully fetched. The schedule is fixed for the
    #: tournament, so a stale copy is far better than losing a round to a
    #: transient network failure.
    schedule: list[dict] = []

    while True:
        fresh = True
        try:
            schedule = api.list_games()
        except Exception as e:
            fresh = False
            log(f"schedule fetch failed: {e}"
                + ("; using cached schedule" if schedule else ""))
            if not schedule:
                time.sleep(config.SCHEDULE_POLL_S)
                continue

        # Say so when a round goes by unplayed. A zero on the leaderboard is
        # otherwise indistinguishable from a round we played badly, and the
        # usual cause - the connection being down across the whole 60s window -
        # leaves no other trace in our own logs.
        for g in schedule:
            if g["id"] in played or g["id"] in missed or g["id"] == 0:
                continue
            g_start = api._parse(g["start_time"])
            age = (_now() - g_start).total_seconds()
            if age > config.LATE_ENTRY_S and g_start > started_at:
                missed.add(g["id"])
                log(f"!! MISSED game {g['id']} - started {age:.0f}s ago, never "
                    f"played. Nothing was submitted, so every line item scores "
                    f"charge 0 / accept 0 (no income, 1.5x penalty on fair claims).")

        game = due_game(schedule, played)
        if game is None:
            # Only trust an empty result from a schedule we just fetched: a
            # stale cache cannot know about games added since.
            if fresh:
                log("no upcoming games; tournament over")
                return
            time.sleep(config.SCHEDULE_POLL_S)
            continue

        gid = game["id"]
        start = api._parse(game["start_time"])
        wait = (start - _now()).total_seconds()

        if wait < 0:
            log(f"!! game {gid} already started {-wait:.0f}s ago - entering late")

        if wait > config.PRE_ARM_S:
            log(f"next game {gid} in {wait:.0f}s")
            time.sleep(min(config.SCHEDULE_POLL_S, wait - config.PRE_ARM_S))
            continue

        # Armed. Sleep to the start instant, then play.
        if wait > 0:
            time.sleep(max(0.0, wait - config.CLOCK_SKEW_GUARD_S))
        log(f"=== GAME {gid} starting")
        played.add(gid)
        try:
            play(gid, start, dry_run=dry_run)
        except Exception:
            log("!! round crashed:\n" + traceback.format_exc())

        # Harvest the previous game's public results while we wait. Also catch
        # up on any recent game whose harvest failed (e.g. a connection reset):
        # without this a transient network error silently and permanently drops
        # that game's brackets from the calibration and precedent data.
        try:
            _harvest_missing(gid - 1)
        except Exception as e:
            log(f"harvest failed: {e}")

        # Refresh the calibration now, while we have ~12 idle minutes, so the
        # next round only has to read it.
        try:
            refresh_calibration(store.connect())
        except Exception as e:
            log(f"calibration refresh failed: {e}")


def _harvest_missing(upto: int, window: int = 5) -> None:
    """Harvest `upto` plus any of the previous `window` games with no brackets.

    Bounded so a bracket-less null round only costs a bounded re-check, and a
    long-dead game is not chased forever.
    """
    conn = store.connect()
    have = {r[0] for r in conn.execute("SELECT DISTINCT game_id FROM brackets")}
    for g in range(max(1, upto - window), upto + 1):
        if g not in have:
            _harvest(g)


def _harvest(game_id: int) -> None:
    if game_id < 1:
        return
    conn = store.connect()
    brs = oracle.brackets_for_game(game_id)
    if not brs:
        return
    store.upsert_brackets(conn, brs)
    store.upsert_opponent_bounds(conn, oracle.opponent_bounds(game_id))
    two = sum(1 for b in brs if b.is_two_sided)
    log(f"  harvested game {game_id}: {len(brs)} brackets ({two} two-sided)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--once", type=int, help="replay one game id without submitting")
    args = ap.parse_args()

    if args.once is not None:
        gid = args.once
        g = next((x for x in api.list_games() if x["id"] == gid), None)
        if g is None:
            sys.exit(f"no such game {gid}")
        play(gid, api._parse(g["start_time"]), dry_run=True)
    else:
        main_loop(dry_run=args.dry_run)
