"""Decrypt every completed game and store its line items + brackets.

Only games whose start_time has passed are touched - the keys for those are
legitimately available to us. Never call this on a scheduled game.
"""
from __future__ import annotations

import datetime as dt

from c2f import api, cases, oracle, store


def run(verbose: bool = True) -> int:
    conn = store.connect()
    games = {g["id"]: g for g in api.list_games()}
    now = dt.datetime.now(dt.timezone.utc)
    done = 0
    for gid in oracle.completed_game_ids():
        g = games.get(gid)
        if g is None:
            continue
        start = api._parse(g["start_time"])
        if start > now:
            continue                      # not released; must not touch
        have = conn.execute(
            "SELECT COUNT(*) c FROM line_items WHERE game_id=?", (gid,)
        ).fetchone()["c"]
        if not have:
            try:
                key = api.get_key(gid)
                d = cases.decrypt(gid, key)
                _, inv = cases.load_round(gid, start, d)
                store.upsert_line_items(conn, gid, inv.items)
                if verbose:
                    print(f"  game {gid}: {len(inv.items)} line items")
            except Exception as e:
                print(f"  game {gid}: FAILED {e}")
                continue
        store.upsert_brackets(conn, oracle.brackets_for_game(gid))
        done += 1
    rows = store.training_rows(conn)
    print(f"backfill complete: {done} games, {len(rows)} labelled line items")
    return len(rows)


if __name__ == "__main__":
    run()
