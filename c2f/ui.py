"""Read-only monitoring dashboard.

The loop is autonomous, so this deliberately has no editing controls - it exists
so a human can see at a glance whether we are still alive and still winning.

    python -m c2f.ui       then open http://127.0.0.1:8777
"""
from __future__ import annotations

import datetime as dt
import html
import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from c2f import api, calibrate, config, oracle, store

app = FastAPI(title="Claim to Fame")

REFRESH_S = 10


def _runner_alive() -> tuple[bool, int | None]:
    lock = config.STATE_DIR / "runner.lock"
    if not lock.exists():
        return False, None
    try:
        pid = int(lock.read_text().strip())
    except (ValueError, OSError):
        return False, None
    from c2f.runner import _pid_alive
    return _pid_alive(pid), pid


def _state() -> dict:
    conn = store.connect()
    now = dt.datetime.now(dt.timezone.utc)

    try:
        nxt = api.next_game()
        next_id = nxt["id"] if nxt else None
        secs = (api._parse(nxt["start_time"]) - now).total_seconds() if nxt else None
    except Exception:
        next_id, secs = None, None

    try:
        st = oracle.standings()
    except Exception:
        st = []

    last = conn.execute(
        "SELECT MAX(game_id) g FROM submissions"
    ).fetchone()["g"]
    items = []
    if last:
        rows = conn.execute(
            "SELECT idx,a,b,stage,t_hat,sigma_log,p_covered FROM submissions"
            " WHERE game_id=? ORDER BY idx", (last,)
        ).fetchall()
        best = {}
        order = {"blind": 0, "fast": 1, "refined": 2}
        for r in rows:
            k = r["idx"]
            if k not in best or order.get(r["stage"], 0) >= order.get(best[k]["stage"], 0):
                best[k] = dict(r)
        br = {b["idx"]: b for b in conn.execute(
            "SELECT idx,lo,hi FROM brackets WHERE game_id=?", (last,))}
        for i in sorted(best):
            d = best[i]
            b = br.get(i)
            d["truth"] = (
                f"[{b['lo']:.0f}, {b['hi']:.0f})" if b and b["hi"] is not None
                else (f"[{b['lo']:.0f}, inf)" if b else "-")
            )
            if b:
                hi = b["hi"] if b["hi"] is not None else float("inf")
                d["verdict"] = "fair" if d["a"] <= b["lo"] else (
                    "FRAUD" if d["a"] >= hi else "?")
            else:
                d["verdict"] = ""
            items.append(d)

    alive, pid = _runner_alive()
    n_labelled = conn.execute("""
        SELECT COUNT(*) c FROM brackets b JOIN line_items li
          ON li.game_id=b.game_id AND li.idx=b.idx""").fetchone()["c"]

    return {
        "now": now.isoformat(timespec="seconds"),
        "next_game": next_id,
        "next_in": round(secs) if secs is not None else None,
        "runner_alive": alive,
        "runner_pid": pid,
        "standings": st,
        "last_game": last,
        "items": items,
        "calibration": calibrate.report(conn),
        "labelled_items": n_labelled,
        "team": config.TEAM_NAME or "(TEAM_NAME unset)",
    }


@app.get("/api/state")
def api_state() -> JSONResponse:
    return JSONResponse(_state())


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    s = _state()
    e = html.escape

    rows = "".join(
        f"<tr class='{'me' if t['team_name'] == s['team'] else ''}'>"
        f"<td>{i}</td><td>{e(t['team_name'])}</td>"
        f"<td class='n'>{t['income']:,.0f}</td><td class='n'>{t['costs']:,.0f}</td>"
        f"<td class='n {'pos' if t['net'] >= 0 else 'neg'}'>{t['net']:,.0f}</td></tr>"
        for i, t in enumerate(s["standings"], 1)
    )

    verdict_class = {"fair": "pos", "FRAUD": "neg", "?": "", "": ""}
    irows = "".join(
        f"<tr><td>{d['idx']}</td>"
        f"<td class='n'>{d['a']:,.2f}</td><td class='n'>{d['b']:,.2f}</td>"
        f"<td class='n'>{d['t_hat']:,.0f}</td>"
        f"<td class='n'>{(d['p_covered'] or 1):.2f}</td>"
        f"<td>{e(d['stage'])}</td><td class='n'>{e(d['truth'])}</td>"
        f"<td class='{verdict_class.get(d['verdict'], '')}'>{e(d['verdict'])}</td></tr>"
        for d in s["items"]
    )

    status = ("<span class='pos'>RUNNING</span>" if s["runner_alive"]
              else "<span class='neg'>DOWN</span>")
    nxt = (f"game {s['next_game']} in {s['next_in']}s"
           if s["next_game"] is not None else "no upcoming game")

    return f"""<!doctype html><meta charset=utf-8>
<meta http-equiv=refresh content={REFRESH_S}>
<title>Claim to Fame - {e(s['team'])}</title>
<style>
 body{{font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;
   background:#0e1116;color:#d7dde5;margin:0;padding:24px}}
 h1{{font-size:18px;margin:0 0 4px}} h2{{font-size:14px;margin:28px 0 8px;color:#8b98a9}}
 .bar{{display:flex;gap:28px;flex-wrap:wrap;padding:12px 16px;background:#161b22;
   border:1px solid #232a34;border-radius:8px;margin-bottom:8px}}
 .bar div span{{color:#8b98a9}}
 table{{border-collapse:collapse;width:100%;max-width:900px}}
 th,td{{padding:4px 10px;text-align:left;border-bottom:1px solid #1d232c}}
 th{{color:#8b98a9;font-weight:normal}}
 td.n{{text-align:right;font-variant-numeric:tabular-nums}}
 .pos{{color:#3fb950}} .neg{{color:#f85149}}
 tr.me{{background:#132a1a}} tr.me td{{color:#7ee787;font-weight:bold}}
 .note{{color:#8b98a9;font-size:12px;margin-top:6px}}
</style>
<h1>Claim to Fame &mdash; {e(s['team'])}</h1>
<div class=bar>
  <div><span>runner</span> {status} {f"(pid {s['runner_pid']})" if s['runner_pid'] else ""}</div>
  <div><span>next</span> {e(nxt)}</div>
  <div><span>last played</span> {s['last_game'] or '-'}</div>
  <div><span>labelled items</span> {s['labelled_items']}</div>
  <div><span>utc</span> {e(s['now'])}</div>
</div>
<div class=note>{e(s['calibration'])}</div>

<h2>Standings</h2>
<table><tr><th>#</th><th>team</th><th>income</th><th>costs</th><th>net</th></tr>
{rows}</table>

<h2>Last round &mdash; game {s['last_game'] or '-'}
    <span style="color:#8b98a9">(truth appears once the game completes)</span></h2>
<table><tr><th>item</th><th>a (charge)</th><th>b (accept)</th><th>t&#770;</th>
<th>p_cov</th><th>stage</th><th>true t</th><th></th></tr>
{irows}</table>
<div class=note>b sits below t&#770; by design: wrongful rejection costs only 0.5a,
while accepting fraud costs the full a. See DECISIONS.md.</div>
"""


def main() -> None:
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8777, log_level="warning")


if __name__ == "__main__":
    main()
