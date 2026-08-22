"""Invoice parsing tests.

The parser is deterministic and sits on the critical path: if it returns nothing
we submit nothing and forfeit the whole round, so its failure modes matter more
than its happy path.

These run against real decrypted cases when present (state/work/case_NN), and
skip otherwise, so the suite stays green on a clean checkout with no API key.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c2f import cases, config  # noqa: E402

WORK = config.WORK_DIR


def _case(gid: int) -> Path:
    p = WORK / f"case_{gid:02d}" / "invoices.pdf"
    if not p.exists():
        pytest.skip(f"case {gid} not decrypted locally")
    return p


# Item counts independently confirmed against the public transaction feed,
# which lists exactly the line items each game actually had.
@pytest.mark.parametrize("gid,expected", [(1, 18), (5, 17), (8, 39)])
def test_item_count_matches_the_public_feed(gid, expected):
    inv = cases.parse_invoice_pdf(_case(gid))
    assert len(inv.items) == expected


def test_indices_are_contiguous_from_one():
    """POS numbering continues across the several invoices inside one PDF."""
    inv = cases.parse_invoice_pdf(_case(5))
    assert [i.index for i in inv.items] == list(range(1, len(inv.items) + 1))


def test_descriptions_and_quantities_are_recovered():
    inv = cases.parse_invoice_pdf(_case(5))
    by_idx = {i.index: i for i in inv.items}
    # Wrapped description lines must be joined back onto their POS row.
    assert "electro-acoustic" in by_idx[1].description
    assert by_idx[1].description.endswith("sink")
    # The quantity column must not be captured from a neighbouring wrapped row.
    assert by_idx[3].qty == 14 and by_idx[3].unit == "hrs"
    assert by_idx[2].qty == 1


def test_no_price_is_ever_extracted():
    """Invoices carry no prices - the TOTAL column is blank by design."""
    inv = cases.parse_invoice_pdf(_case(5))
    for it in inv.items:
        assert not hasattr(it, "unit_price")
        assert not hasattr(it, "total")


def test_fallback_parser_recovers_items_when_columns_are_missing():
    """If the header geometry ever changes we must still return line items."""
    inv = cases._fallback_parse(_case(5))
    assert len(inv.items) >= 10, "loose scan should still find most items"
    assert all(i.index >= 1 for i in inv.items)


def test_parse_never_raises_on_a_real_case():
    for gid in (0, 1, 5, 8):
        p = WORK / f"case_{gid:02d}" / "invoices.pdf"
        if p.exists():
            cases.parse_invoice_pdf(p)
