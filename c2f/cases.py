"""Case archive handling: decrypt, parse the invoice PDF, normalise.

The invoice PDFs have no ruling lines, so pdfplumber finds no tables - but the
columns sit at stable x positions, so word coordinates recover the rows exactly:

    POS.@51   DESCRIPTION@84   AMOUNT@~412 (right-aligned)   UNIT@430   TOTAL@515

A line item starts on any row carrying an integer in the POS column; rows with
text only in the DESCRIPTION column are continuations of the item above. The
TOTAL column is always blank - that is the number we are being asked to supply.

One case may contain SEVERAL invoices (one per trade) concatenated into the same
PDF, with POS numbering continuing across them. The POS number is exactly the
`index` the submission API expects.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import urllib.request
from collections import defaultdict
from pathlib import Path

import pdfplumber
import pyzipper

from c2f import config
from c2f.models import ExtractedInvoice, LineItem, RoundInput

# Column geometry, learned from the fixtures and re-derived per page from the
# header row so a layout change degrades gracefully instead of silently.
_DEFAULT_COLS = {"pos": 51.0, "desc": 84.0, "amount": 380.0, "unit": 430.0, "total": 515.0}
_ROW_TOL = 4.0          # points; words within this vertical distance are one row
_FOOTER_RE = re.compile(r"^Created on\b", re.I)


# ------------------------------------------------------------------ decrypt
def fetch_key(game_id: int, timeout: float = 8.0) -> str:
    req = urllib.request.Request(
        f"{config.API_URL}/games/{game_id}/key",
        headers={"X-API-Key": config.TEAM_API_KEY},
    )
    with urllib.request.urlopen(req, timeout=timeout) as fh:
        return json.load(fh)["decryption_key"]


def archive_path(game_id: int) -> Path:
    """cases/case_NN.zip, matching the starter script naming."""
    p = config.CASES_DIR / f"case_{game_id:02d}.zip"
    if p.exists():
        return p
    return config.CASES_DIR / f"case_{game_id}.zip"


def decrypt(game_id: int, key: str, dest: Path | None = None) -> Path:
    """Extract the case archive. Returns the directory."""
    out = dest or (config.WORK_DIR / f"case_{game_id:02d}")
    if out.exists():
        shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    with pyzipper.AESZipFile(archive_path(game_id)) as z:
        z.setpassword(key.encode())
        z.extractall(out)
    return out


# --------------------------------------------------------------- pdf parsing
def _columns_from_header(words: list[dict]) -> dict[str, float] | None:
    """Locate the POS./DESCRIPTION/AMOUNT/UNIT/TOTAL header on a page."""
    by_text = {w["text"].upper().rstrip("."): w["x0"] for w in words}
    need = ("POS", "DESCRIPTION", "AMOUNT", "UNIT", "TOTAL")
    if not all(k in by_text for k in need):
        return None
    return {
        "pos": by_text["POS"],
        "desc": by_text["DESCRIPTION"],
        "amount": by_text["AMOUNT"],
        "unit": by_text["UNIT"],
        "total": by_text["TOTAL"],
    }


def _rows(words: list[dict]) -> list[list[dict]]:
    buckets: dict[float, list[dict]] = defaultdict(list)
    for w in words:
        buckets[round(w["top"] / _ROW_TOL) * _ROW_TOL].append(w)
    return [sorted(buckets[y], key=lambda w: w["x0"]) for y in sorted(buckets)]


def parse_invoice_pdf(pdf_path: Path) -> ExtractedInvoice:
    """Deterministic line-item extraction. No LLM involved."""
    items: list[LineItem] = []
    current: LineItem | None = None

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            words = page.extract_words(use_text_flow=False, keep_blank_chars=False)
            cols = _columns_from_header(words) or _DEFAULT_COLS
            # Midpoints between column starts define the cell boundaries.
            desc_lo = (cols["pos"] + cols["desc"]) / 2
            amt_lo = cols["amount"] - 40.0        # AMOUNT is right-aligned
            unit_lo = cols["unit"] - 6.0
            total_lo = cols["total"] - 10.0

            in_items = False
            for row in _rows(words):
                text = " ".join(w["text"] for w in row)
                if not in_items:
                    if _columns_from_header(row) is not None:
                        in_items = True
                    continue
                if _FOOTER_RE.match(text.strip()):
                    in_items = False
                    continue

                pos_tok = [w for w in row if w["x0"] < desc_lo]
                desc_tok = [w for w in row if desc_lo <= w["x0"] < amt_lo]
                amt_tok = [w for w in row if amt_lo <= w["x0"] < unit_lo]
                unit_tok = [w for w in row if unit_lo <= w["x0"] < total_lo]

                starts_item = bool(pos_tok) and pos_tok[0]["text"].rstrip(".").isdigit()

                if starts_item:
                    if current is not None:
                        items.append(current)
                    current = LineItem(
                        index=int(pos_tok[0]["text"].rstrip(".")),
                        description=" ".join(w["text"] for w in desc_tok),
                        qty=_num(" ".join(w["text"] for w in amt_tok)) or 1.0,
                        unit=" ".join(w["text"] for w in unit_tok),
                        raw=text,
                    )
                elif current is not None:
                    # Continuation. Descriptions wrap; qty/unit sometimes land on
                    # the wrapped row instead of the first one.
                    if desc_tok:
                        current.description = (
                            current.description + " " + " ".join(w["text"] for w in desc_tok)
                        ).strip()
                    if amt_tok and not current.raw.endswith("|qty"):
                        n = _num(" ".join(w["text"] for w in amt_tok))
                        if n is not None and current.qty == 1.0:
                            current.qty = n
                    if unit_tok and not current.unit:
                        current.unit = " ".join(w["text"] for w in unit_tok)

    if current is not None:
        items.append(current)

    # Deduplicate on index, keeping the richest description.
    best: dict[int, LineItem] = {}
    for it in items:
        prev = best.get(it.index)
        if prev is None or len(it.description) > len(prev.description):
            best[it.index] = it

    if not best:
        # The column geometry did not match. Rather than submit nothing for the
        # whole round, fall back to a looser line-oriented scan. A wrong
        # description still gets priced; a missing line item scores zero.
        return _fallback_parse(pdf_path)
    return ExtractedInvoice(items=[best[i] for i in sorted(best)])


_LOOSE_RE = re.compile(r"^\s*(\d{1,3})[.)]?\s+(\S.*?)\s*$")


def _fallback_parse(pdf_path: Path) -> ExtractedInvoice:
    """Layout-independent last resort: any line starting with an integer."""
    items: dict[int, LineItem] = {}
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            for line in (page.extract_text() or "").splitlines():
                m = _LOOSE_RE.match(line)
                if not m:
                    continue
                idx = int(m.group(1))
                if not 1 <= idx <= 200 or idx in items:
                    continue
                rest = m.group(2)
                qty = _num(rest.split()[-2]) if len(rest.split()) > 1 else None
                items[idx] = LineItem(
                    index=idx, description=rest, qty=qty or 1.0, unit="", raw=line
                )
    return ExtractedInvoice(items=[items[i] for i in sorted(items)])


def _num(s: str) -> float | None:
    s = s.strip().replace(",", ".")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group()) if m else None


# ------------------------------------------------------------------ assemble
def load_round(game_id: int, start_time, case_dir: Path) -> tuple[RoundInput, ExtractedInvoice]:
    def read(name: str) -> str:
        p = case_dir / name
        return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""

    description = read("description.txt")
    policy = read("policy.txt")
    photos = [str(p) for p in sorted(case_dir.iterdir())
              if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]

    pdf = case_dir / "invoices.pdf"
    invoice = parse_invoice_pdf(pdf) if pdf.exists() else ExtractedInvoice()

    ri = RoundInput(
        game_id=game_id,
        start_time=start_time,
        description=description,
        policy_text=policy,
        invoice_text="\n".join(f"{i.index}. {i.description} [{i.qty:g} {i.unit}]"
                               for i in invoice.items),
        photo_paths=photos,
        policy_hash=hashlib.sha256(policy.encode("utf-8")).hexdigest()[:16],
    )
    return ri, invoice
