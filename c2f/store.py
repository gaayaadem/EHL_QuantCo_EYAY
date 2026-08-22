"""SQLite persistence + JSONL round logs.

NOTE: line_items and raw round logs contain claim data (invoice descriptions,
policy text). Both live under state/ and logs/, which .gitignore excludes and
c2f.guard enforces. Never relocate them into the repo proper.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from c2f import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS games (
    game_id     INTEGER PRIMARY KEY,
    start_time  TEXT,
    status      TEXT,
    n_items     INTEGER,
    policy_hash TEXT
);
CREATE TABLE IF NOT EXISTS line_items (
    game_id     INTEGER,
    idx         INTEGER,
    description TEXT,
    category    TEXT,
    qty         REAL,
    unit        TEXT,
    PRIMARY KEY (game_id, idx)
);
CREATE TABLE IF NOT EXISTS brackets (
    game_id  INTEGER,
    idx      INTEGER,
    lo       REAL,
    hi       REAL,
    n_fair   INTEGER,
    n_fraud  INTEGER,
    n_silent INTEGER,
    updated  TEXT,
    PRIMARY KEY (game_id, idx)
);
CREATE TABLE IF NOT EXISTS submissions (
    game_id   INTEGER,
    idx       INTEGER,
    a         REAL,
    b         REAL,
    stage     TEXT,
    t_hat     REAL,
    sigma_log REAL,
    p_covered REAL,
    sent_at   TEXT,
    PRIMARY KEY (game_id, idx, stage)
);
CREATE TABLE IF NOT EXISTS opponent_bounds (
    game_id INTEGER,
    idx     INTEGER,
    team    TEXT,
    b_lo    REAL,
    b_hi    REAL,
    PRIMARY KEY (game_id, idx, team)
);
CREATE TABLE IF NOT EXISTS pricebook (
    category  TEXT PRIMARY KEY,
    mu_log    REAL,
    sigma_log REAL,
    n_obs     INTEGER,
    updated   TEXT
);
CREATE TABLE IF NOT EXISTS policy_cache (
    policy_hash TEXT PRIMARY KEY,
    facts_json  TEXT,
    created     TEXT
);
"""


#: Columns added after the first schema shipped. CREATE TABLE IF NOT EXISTS will
#: not add them to an existing database, so apply them explicitly.
_MIGRATIONS = [("submissions", "p_covered", "REAL"),
               ("submissions", "calib_bias", "REAL"),
               ("submissions", "calib_spread", "REAL")]


def connect(path: Path | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(path or config.DB_PATH, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    for table, column, decl in _MIGRATIONS:
        cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
            conn.commit()
    return conn


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


# ------------------------------------------------------------------- writers
def upsert_brackets(conn: sqlite3.Connection, brackets: Iterable[Any]) -> int:
    rows = [
        (b.game_id, b.index, b.lo, b.hi, b.n_fair, b.n_fraud, b.n_silent, _now())
        for b in brackets
    ]
    conn.executemany(
        "INSERT INTO brackets (game_id, idx, lo, hi, n_fair, n_fraud, n_silent, updated)"
        " VALUES (?,?,?,?,?,?,?,?)"
        " ON CONFLICT(game_id, idx) DO UPDATE SET"
        " lo=excluded.lo, hi=excluded.hi, n_fair=excluded.n_fair,"
        " n_fraud=excluded.n_fraud, n_silent=excluded.n_silent, updated=excluded.updated",
        rows,
    )
    conn.commit()
    return len(rows)


def upsert_opponent_bounds(conn: sqlite3.Connection, bounds: Iterable[Any]) -> int:
    rows = [(b.game_id, b.index, b.team, b.b_lo, b.b_hi) for b in bounds]
    conn.executemany(
        "INSERT INTO opponent_bounds (game_id, idx, team, b_lo, b_hi) VALUES (?,?,?,?,?)"
        " ON CONFLICT(game_id, idx, team) DO UPDATE SET"
        " b_lo=excluded.b_lo, b_hi=excluded.b_hi",
        rows,
    )
    conn.commit()
    return len(rows)


def upsert_line_items(conn: sqlite3.Connection, game_id: int, items: Iterable[Any]) -> int:
    rows = [
        (game_id, it.index, it.description, str(it.category), it.qty, it.unit)
        for it in items
    ]
    conn.executemany(
        "INSERT INTO line_items (game_id, idx, description, category, qty, unit)"
        " VALUES (?,?,?,?,?,?)"
        " ON CONFLICT(game_id, idx) DO UPDATE SET"
        " description=excluded.description, category=excluded.category,"
        " qty=excluded.qty, unit=excluded.unit",
        rows,
    )
    conn.commit()
    return len(rows)


def record_submission(conn: sqlite3.Connection, game_id: int, decisions: Iterable[Any]) -> int:
    rows = [
        (game_id, d.index, d.charge_price, d.acceptance_limit, d.stage,
         d.t_hat, d.sigma_log, d.p_covered, d.calib_bias, d.calib_spread, _now())
        for d in decisions
    ]
    conn.executemany(
        "INSERT INTO submissions"
        " (game_id, idx, a, b, stage, t_hat, sigma_log, p_covered,"
        "  calib_bias, calib_spread, sent_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?)"
        " ON CONFLICT(game_id, idx, stage) DO UPDATE SET"
        " a=excluded.a, b=excluded.b, t_hat=excluded.t_hat,"
        " sigma_log=excluded.sigma_log, p_covered=excluded.p_covered,"
        " calib_bias=excluded.calib_bias, calib_spread=excluded.calib_spread,"
        " sent_at=excluded.sent_at",
        rows,
    )
    conn.commit()
    return len(rows)


def save_pricebook(conn: sqlite3.Connection, book: dict[str, tuple[float, float, int]]) -> None:
    conn.executemany(
        "INSERT INTO pricebook (category, mu_log, sigma_log, n_obs, updated) VALUES (?,?,?,?,?)"
        " ON CONFLICT(category) DO UPDATE SET mu_log=excluded.mu_log,"
        " sigma_log=excluded.sigma_log, n_obs=excluded.n_obs, updated=excluded.updated",
        [(c, mu, sg, n, _now()) for c, (mu, sg, n) in book.items()],
    )
    conn.commit()


def load_pricebook(conn: sqlite3.Connection) -> dict[str, tuple[float, float, int]]:
    return {
        r["category"]: (r["mu_log"], r["sigma_log"], r["n_obs"])
        for r in conn.execute("SELECT * FROM pricebook")
    }


def cache_policy(conn: sqlite3.Connection, policy_hash: str, facts_json: str) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO policy_cache (policy_hash, facts_json, created) VALUES (?,?,?)",
        (policy_hash, facts_json, _now()),
    )
    conn.commit()


def get_cached_policy(conn: sqlite3.Connection, policy_hash: str) -> str | None:
    row = conn.execute(
        "SELECT facts_json FROM policy_cache WHERE policy_hash=?", (policy_hash,)
    ).fetchone()
    return row["facts_json"] if row else None


def training_rows(conn: sqlite3.Connection) -> list[dict]:
    """Join recovered t brackets to the line items they describe.

    This is the supervised signal for the price book. Rows only exist for games
    whose archive we have decrypted (i.e. games we participated in or backfilled).
    """
    q = """
    SELECT b.game_id, b.idx, b.lo, b.hi, b.n_fair, b.n_fraud,
           li.description, li.category, li.qty, li.unit
    FROM brackets b JOIN line_items li
      ON li.game_id = b.game_id AND li.idx = b.idx
    """
    return [dict(r) for r in conn.execute(q)]


# ---------------------------------------------------------------- jsonl logs
def log_event(kind: str, payload: dict) -> None:
    """Append-only structured log, one file per UTC day."""
    day = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
    path = config.LOGS_DIR / f"rounds-{day}.jsonl"
    rec = {"ts": _now(), "kind": kind, **payload}
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
