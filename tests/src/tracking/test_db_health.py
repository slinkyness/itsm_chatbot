"""src/tracking/db_health.py: the long-format row every view writes (the SQL views need a database
and are checked by staging against it)."""

import polars as pl

from src.tracking import db_health as dh
from tests.conftest import checked


def test_row_fits_the_snapshot_schema_with_empty_text_for_missing_parts():
    rows = [dh.row("runs", "FINISHED", 3, experiment=None, stage=None, status="active")]
    frame = pl.DataFrame(rows, schema=dh.SNAPSHOT_SCHEMA)
    assert frame.row(0) == ("runs", "", "", "FINISHED", "active", 3.0), (
        f"a None experiment or stage must read as '' and the value as a float: got {frame.row(0)}"
    )


def test_packed_estimate_fills_whole_pages():
    violations: list[str] = []
    entry = 100  # bytes: 104 after rounding to 8, plus the 4-byte line pointer
    per_page = (8192 - 40) // (104 + 4)
    with checked(violations, "one_page_holds_per_page_entries"):
        if dh._packed(per_page, entry, 1.0) != 8192:  # pylint: disable=protected-access
            violations.append(f"one_page_holds_per_page_entries: {dh._packed(per_page, entry, 1.0)}")  # pylint: disable=protected-access
    with checked(violations, "one_more_entry_takes_a_page"):
        if dh._packed(per_page + 1, entry, 1.0) != 2 * 8192:  # pylint: disable=protected-access
            violations.append("one_more_entry_takes_a_page: the estimate must round up to whole pages")
    with checked(violations, "lower_fill_needs_more_pages"):
        if dh._packed(10_000, entry, 0.9) <= dh._packed(10_000, entry, 1.0):  # pylint: disable=protected-access
            violations.append("lower_fill_needs_more_pages: an index page at 90 % fill holds fewer entries")
    assert not violations, "\n".join(violations)
