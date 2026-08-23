"""Keep the runner alive for the whole tournament.

The tournament runs ~20 hours unattended with a game every 12.6 minutes, and a
missed round costs roughly 13k of net on current form. So the runner must
survive crashes, transient network failures, and OpenAI outages without a human
present.

This supervisor restarts the runner whenever it exits, with backoff, and logs
every restart. It deliberately does NOT try to be clever: the runner already
holds a PID lock, so a double-start is harmless.

    python supervise.py
"""
from __future__ import annotations

import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "logs" / "supervisor.log"
RUNNER_LOG = ROOT / "logs" / "runner.log"

MIN_BACKOFF = 5.0
MAX_BACKOFF = 120.0
#: A run shorter than this counts as a crash loop and escalates the backoff.
HEALTHY_RUN_S = 300.0
#: Liveness: the runner logs at least every ~30s in every state (schedule
#: polls, round stages, harvest/calibration). If runner.log stops advancing for
#: this long the process is hung (e.g. a blocking call with no timeout), which
#: proc.wait() alone can never detect. Kill it and let the loop restart it.
STALL_S = 300.0


def log(msg: str) -> None:
    line = f"[{dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main() -> int:
    backoff = MIN_BACKOFF
    restarts = 0
    log("supervisor starting")

    # A stale lock from a hard kill would block every restart forever.
    lock = ROOT / "state" / "runner.lock"

    while True:
        started = time.time()
        with RUNNER_LOG.open("a", encoding="utf-8") as out:
            proc = subprocess.Popen(
                [sys.executable, "-u", "-m", "c2f.runner"],
                cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
            )
            log(f"runner started (pid {proc.pid})")
            while True:
                try:
                    code = proc.wait(timeout=15.0)
                    break
                except subprocess.TimeoutExpired:
                    try:
                        stale = time.time() - RUNNER_LOG.stat().st_mtime
                    except OSError:
                        continue
                    if stale > STALL_S:
                        log(f"runner silent for {stale:.0f}s (limit {STALL_S:.0f}s); "
                            f"killing hung pid {proc.pid}")
                        proc.kill()
                        code = proc.wait()
                        break

        ran = time.time() - started
        if code == 0 and ran > HEALTHY_RUN_S:
            log(f"runner exited cleanly after {ran / 60:.0f} min - tournament over")
            return 0

        restarts += 1
        if ran >= HEALTHY_RUN_S:
            backoff = MIN_BACKOFF        # it was healthy; treat this as a one-off
        else:
            backoff = min(backoff * 2, MAX_BACKOFF)

        log(f"runner exited code={code} after {ran:.0f}s "
            f"(restart #{restarts}); retrying in {backoff:.0f}s")

        # The dead process cannot have cleaned up its own lock if it was killed.
        if lock.exists():
            try:
                pid = int(lock.read_text().strip())
                if pid == proc.pid:
                    lock.unlink()
                    log("cleared lock left by the dead runner")
            except (ValueError, OSError):
                lock.unlink(missing_ok=True)

        time.sleep(backoff)


if __name__ == "__main__":
    raise SystemExit(main())
