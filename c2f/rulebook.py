"""Offline rule induction + per-item precedent retrieval.

Two ways of feeding our own accumulated outcome data back into the valuation
prompt:

1. A RULEBOOK - a compact set of general claims-handling rules induced once from
   the whole labelled corpus by a single model call, with the evidence count
   behind each. Cheap to carry in every prompt.
2. PRECEDENT - the k nearest past line items to the one being priced, with the
   bracket the public feed recovered for them.

Both are built from `brackets JOIN line_items`, i.e. only from outcomes the
organisers have already published. Everything here is offline; nothing in this
module submits or touches the live loop.

    python -m c2f.rulebook --rebuild     # regenerate state/rulebook.{json,md}
    python -m c2f.rulebook --show "Skilled worker hours" --qty 14
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
from dataclasses import dataclass

from c2f import config, neighbors

RULEBOOK_JSON = config.STATE_DIR / "rulebook.json"
RULEBOOK_MD = config.STATE_DIR / "rulebook.md"

#: How many precedents to show per line item.
K_PRECEDENT = 6
#: Below this similarity a past item is not evidence about the current one.
MIN_SIM = 0.40

#: Explaining bracket notation is not optional. `[360, inf)` means "at least
#: 360, ceiling unknown"; a model that reads it as "360" will systematically
#: undercharge on exactly the big-ticket items where the ceiling was never
#: probed - which is where most of our forfeited income lives.
BRACKET_LEGEND = """How to read the observed values (recovered from published outcomes):
  [0, 28)     the fair value was BELOW 28 - small, exact figure unknown
  [498, 774)  the fair value was BETWEEN 498 and 774
  [360, inf)  the fair value was AT LEAST 360, ceiling never probed.
              Do NOT read this as "360" - the true value may be far higher."""


@dataclass
class Precedent:
    description: str
    qty: float
    lo: float
    hi: float | None
    sim: float
    game_id: int

    def render(self) -> str:
        hi = f"{self.hi:.0f}" if self.hi is not None else "inf"
        return (f"    qty {self.qty:>5g}  observed t in [{self.lo:.0f}, {hi})"
                f"   \"{self.description[:64]}\"")


# ------------------------------------------------------------------- corpus
def _ro_conn() -> sqlite3.Connection:
    """Read-only: the live runner holds this database open."""
    conn = sqlite3.connect(f"file:{config.DB_PATH.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def load_corpus(exclude_game: int | None = None) -> list[dict]:
    """Every labelled line item. `exclude_game` supports leave-one-game-out."""
    conn = _ro_conn()
    q = """
        SELECT li.game_id, li.idx, li.description, li.qty, b.lo, b.hi
        FROM brackets b JOIN line_items li
          ON li.game_id = b.game_id AND li.idx = b.idx
    """
    rows = [dict(r) for r in conn.execute(q)]
    conn.close()
    if exclude_game is not None:
        rows = [r for r in rows if r["game_id"] != exclude_game]
    return rows


def _norm_desc(d: str) -> str:
    return " ".join(d.lower().split())


def precedent_floors() -> dict[str, float]:
    """{normalised line description: median proven floor} from settled games.

    Applied by the runner as a post-hoc floor on the charge, never injected
    into the prompt - see config.USE_PRECEDENT_FLOOR for the A/B that decided
    that split. Brackets are only harvested for games already played, so this
    can never see the round being priced.
    """
    conn = _ro_conn()
    rows = conn.execute(
        """SELECT li.description, b.lo
           FROM brackets b JOIN line_items li
             ON li.game_id = b.game_id AND li.idx = b.idx
           WHERE b.lo > 0"""
    ).fetchall()
    conn.close()
    agg: dict[str, list[float]] = {}
    for r in rows:
        if r["description"]:
            agg.setdefault(_norm_desc(r["description"]), []).append(float(r["lo"]))
    return {k: sorted(v)[len(v) // 2] for k, v in agg.items()}


def build_index(corpus: list[dict]) -> list[tuple[frozenset[str], dict]]:
    return [(neighbors.tokens(r["description"]), r) for r in corpus
            if r["description"]]


# ---------------------------------------------------------------- precedent
def find_precedents(index, description: str, k: int = K_PRECEDENT) -> list[Precedent]:
    """Nearest past items, deliberately including CONTRADICTING evidence.

    Taking the top-k by similarity alone tends to return one consensus cluster
    ("Vehicle costs" is [0, 28) ten times over) and hide the exception
    ([43, 180) once). The exception is often the informative case, so once the
    closest matches are chosen we make sure the extremes of the observed range
    are represented rather than only its mode.
    """
    q = neighbors.tokens(description)
    if not q:
        return []
    scored = []
    for toks, row in index:
        s = neighbors.similarity(q, toks)
        if s >= MIN_SIM:
            scored.append((s, row))
    if not scored:
        return []
    scored.sort(key=lambda x: -x[0])

    chosen = scored[:k]
    # Ensure the lowest and highest observed outcomes among ALL matches appear,
    # so the model sees the spread rather than just the consensus.
    if len(scored) > k:
        by_lo = sorted(scored, key=lambda x: x[1]["lo"])
        for extreme in (by_lo[0], by_lo[-1]):
            if extreme not in chosen:
                chosen[-1] = extreme
                chosen = chosen[:k]
    return [Precedent(description=r["description"], qty=r["qty"] or 1.0,
                      lo=r["lo"], hi=r["hi"], sim=s, game_id=r["game_id"])
            for s, r in chosen]


def render_precedent_block(index, items) -> str:
    """The precedent section injected into the valuation prompt."""
    chunks = []
    for it in items:
        ps = find_precedents(index, it.description)
        if not ps:
            continue
        lines = "\n".join(p.render() for p in ps)
        chunks.append(f"  line {it.index} \"{it.description[:64]}\" "
                      f"[qty {it.qty:g} {it.unit}]\n{lines}")
    if not chunks:
        return ""
    return (
        "PRECEDENT FROM PAST CASES\n"
        "These are values a claims expert actually accepted in earlier claims.\n"
        f"{BRACKET_LEGEND}\n\n"
        "USE THESE FOR VALUE ONLY (t_if_covered). Do NOT use them to decide "
        "covered_prob. Coverage depends entirely on THIS case's policy and "
        "damage description - a past case had a different policy, and a line "
        "that was excluded there may be perfectly covered here. Judge coverage "
        "from the policy above and ignore the precedent when doing so.\n\n"
        "Policies differ between cases, so treat these as evidence about how "
        "this KIND of work is normally PRICED, not as a lookup table. Scale by "
        "quantity: compare the qty shown against the qty of the line you are "
        "pricing.\n\n"
        + "\n\n".join(chunks)
    )


# ----------------------------------------------------------------- rulebook
INDUCTION_SYSTEM = """You are analysing outcome data from an insurance claims game.

Each row is an invoice line item and the range the hidden fair value t was
later proven to fall in. Induce a SHORT list of general, transferable rules a
claims adjuster could apply to a NEW case.

Rules must be:
- general (about kinds of work, not one-off items),
- backed by the data you were given, with the observation count stated,
- actionable when pricing a line item.

Prefer rules about what is NOT payable, and about typical magnitudes for
recurring trades. Do not invent rules you cannot support from the rows."""

INDUCTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["rules"],
    "properties": {
        "rules": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["rule", "evidence", "n_observations"],
                "properties": {
                    "rule": {"type": "string"},
                    "evidence": {"type": "string"},
                    "n_observations": {"type": "integer"},
                },
            },
        }
    },
}


def _corpus_digest(corpus: list[dict], limit: int = 400) -> str:
    rows = sorted(corpus, key=lambda r: (r["description"] or "").lower())[:limit]
    out = []
    for r in rows:
        hi = f"{r['hi']:.0f}" if r["hi"] is not None else "inf"
        out.append(f"qty {r['qty'] or 1:g} | t in [{r['lo']:.0f}, {hi}) | {r['description'][:70]}")
    return "\n".join(out)


def induce(corpus: list[dict], model: str | None = None) -> list[dict]:
    """One model call over the labelled corpus. Offline; not on the hot path."""
    from c2f import valuate
    payload = (
        f"{BRACKET_LEGEND}\n\n"
        f"OUTCOME DATA ({len(corpus)} line items)\n{_corpus_digest(corpus)}"
    )
    resp = valuate.client().with_options(timeout=180).responses.create(
        model=model or "gpt-5.4",
        input=[{"role": "system", "content": INDUCTION_SYSTEM},
               {"role": "user", "content": payload}],
        reasoning={"effort": "medium"},
        text={"format": {"type": "json_schema", "name": "rulebook",
                         "strict": True, "schema": INDUCTION_SCHEMA}},
    )
    return json.loads(resp.output_text)["rules"]


def load_rulebook() -> dict:
    if RULEBOOK_JSON.exists():
        return json.loads(RULEBOOK_JSON.read_text(encoding="utf-8"))
    return {"induced": [], "handwritten": []}


def save_rulebook(book: dict) -> None:
    RULEBOOK_JSON.write_text(json.dumps(book, indent=2), encoding="utf-8")
    lines = ["# Rulebook", "",
             "Induced from our own published outcomes. `handwritten` rules are",
             "preserved across `--rebuild`; edit them in state/rulebook.json.", ""]
    if book.get("handwritten"):
        lines += ["## Hand-written (authoritative, survive regeneration)", ""]
        lines += [f"- {r}" for r in book["handwritten"]] + [""]
    if book.get("induced"):
        lines += ["## Induced", ""]
        for r in book["induced"]:
            lines.append(f"- {r['rule']}  \n  _evidence: {r['evidence']} "
                         f"(n={r['n_observations']})_")
    RULEBOOK_MD.write_text("\n".join(lines), encoding="utf-8")


def render_rulebook_block(book: dict | None = None) -> str:
    book = book if book is not None else load_rulebook()
    parts = []
    for r in book.get("handwritten", []):
        parts.append(f"  - {r}")
    for r in book.get("induced", []):
        parts.append(f"  - {r['rule']} (observed in {r['n_observations']} cases)")
    if not parts:
        return ""
    return ("RULES LEARNED FROM PAST OUTCOMES\n"
            "Derived from claims already settled in this tournament. The policy "
            "in front of you always overrides these.\n" + "\n".join(parts))


#: Seeded by hand from bracket evidence; survives --rebuild.
DEFAULT_HANDWRITTEN = [
    "Air-conditioning units and their installation: LIVING-ROOM units have been "
    "covered and valuable (t 1233-2345+), KITCHEN units have not (t < 250). "
    "Observed across 3 separate cases.",
    "Ancillary lines - vehicle/travel costs, freight, express-delivery "
    "surcharges, contractor admin fees - are usually worth very little "
    "(t < 45), but are NOT always zero; several were 43-180.",
    "Betterment/upgrade wording ('premium', 'higher specification', 'upgrade "
    "from pre-loss') does not zero the line: the pre-loss equivalent is still "
    "owed, typically a large positive number.",
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="re-induce rules (1 model call)")
    ap.add_argument("--show", type=str, help="show precedent for a description")
    ap.add_argument("--qty", type=float, default=1.0)
    args = ap.parse_args(argv)

    if args.show:
        idx = build_index(load_corpus())
        ps = find_precedents(idx, args.show)
        print(BRACKET_LEGEND, "\n")
        print(f"precedent for {args.show!r} [qty {args.qty:g}]:")
        for p in ps:
            print(p.render(), f"  (sim {p.sim:.2f}, game {p.game_id})")
        if not ps:
            print("  none found")
        return 0

    book = load_rulebook()
    if not book.get("handwritten"):
        book["handwritten"] = list(DEFAULT_HANDWRITTEN)
    if args.rebuild:
        corpus = load_corpus()
        print(f"inducing rules from {len(corpus)} labelled line items...")
        book["induced"] = induce(corpus)
        print(f"  got {len(book['induced'])} rules")
    save_rulebook(book)
    print(f"wrote {RULEBOOK_JSON} and {RULEBOOK_MD}")
    print()
    print(render_rulebook_block(book))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
