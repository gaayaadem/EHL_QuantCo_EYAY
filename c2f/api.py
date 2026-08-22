"""Authenticated game API client. Small and boring on purpose."""
from __future__ import annotations

import datetime as dt
import json
import urllib.error
import urllib.request
from typing import Any, Iterable

from c2f import config
from c2f.models import Decision


class ApiError(RuntimeError):
    pass


def _request(method: str, path: str, body: Any = None, timeout: float = 8.0) -> Any:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"{config.API_URL}{path}",
        data=data,
        method=method,
        headers={
            "X-API-Key": config.TEAM_API_KEY,
            **({"Content-Type": "application/json"} if data else {}),
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as fh:
            return json.load(fh)
    except urllib.error.HTTPError as e:
        raise ApiError(f"{method} {path} -> {e.code}: {e.read()[:300].decode(errors='replace')}") from e


def list_games() -> list[dict]:
    return _request("GET", "/games/list")


def next_game(now: dt.datetime | None = None) -> dict | None:
    """The soonest game that has not started yet."""
    now = now or dt.datetime.now(dt.timezone.utc)
    upcoming = [
        g for g in list_games()
        if _parse(g["start_time"]) > now and g["id"] != 0
    ]
    return min(upcoming, key=lambda g: _parse(g["start_time"])) if upcoming else None


def _parse(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def get_key(game_id: int, timeout: float = 8.0) -> str:
    return _request("GET", f"/games/{game_id}/key", timeout=timeout)["decryption_key"]


def submit(game_id: int, decisions: Iterable[Decision], timeout: float = 8.0) -> list[dict]:
    """PUT the submissions. Last write wins, so this is safe to repeat."""
    payload = [d.to_api() for d in decisions]
    if not payload:
        return []
    return _request("PUT", f"/games/{game_id}/submissions", payload, timeout=timeout)
