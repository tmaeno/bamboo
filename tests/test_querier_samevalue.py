"""Whether a written value is the one that a row said later (samevalue)."""

from __future__ import annotations

import datetime
from decimal import Decimal
from typing import Optional

import pytest

from bamboo.querier.samevalue import clock_gave, same

AT, SKEW = datetime.datetime(2026, 12, 10, 12), datetime.timedelta(seconds=5)


@pytest.mark.parametrize("said, wrote, got", [
    (None, None, True), (None, "", True), ("a", None, False), ("a", "", False), (None, 0, False), (0, None, False), (0, 0, True),
    ("done", "done", True), ("done", "ready", False), ("done", "done ", None), ("long tex", "long text", None), ("é", "è", None),
    (1, 1, True), (1, 2, False), (1.5, 1.4, None), (1.5, 3, False), (12, "12", True), (12, "13", False), (12, "x", None),
    (10**17, 10**17 + 5, None), (1.5, Decimal("1.5"), True), (1, float("nan"), None), (1, True, None), (True, 1, None), ("a", True, None),
    ("long text", "long tex", None), ("done ", "done", None), ("done  ", "done x", None), (True, True, None), (" done", "done", False),
    ("7", "007", None), ("0.5", ".5", None), ("1000", "1E3", None), ("1000", "999.9", None), ("nan", "inf", None), ("7", "9", False), ("7", "x", False),
    ("2026-12-10T12:00:00", AT, True), ("2026-12-10T12:00:00", AT + datetime.timedelta(seconds=0.4), None),
    ("2026-12-10T12:00:00", AT + datetime.timedelta(seconds=2), False), ("2026-12-10T12:00:00", "2026-12-10 12:00:00", None),
    ("2026-12-10T12:00:00", AT.replace(tzinfo=datetime.timezone.utc), None), ("done", AT, None), (5, AT, None), ("a", ["a"], None),
])  # fmt: skip
def test_it_is_said_only_where_no_type_could_make_it_otherwise(said: object, wrote: object, got: Optional[bool]) -> None:
    assert same(said, wrote) is got


def test_the_clock_s_time_is_another_only_where_it_could_not_have_been_that() -> None:
    def gave(second: float, before: Optional[float] = None) -> Optional[bool]:
        said = (AT + datetime.timedelta(seconds=second)).isoformat()
        return clock_gave(said, AT, None if before is None else AT + datetime.timedelta(seconds=before), SKEW)

    assert gave(6) is None and gave(7) is False  # later than the line
    assert gave(-9000) is None  # it may have waited for the row
    assert gave(-20, before=-10) is False and gave(-15, before=-10) is None
    assert gave(-16, before=-10) is None and gave(-17, before=-10) is False
    assert clock_gave(None, AT, None, SKEW) is False and clock_gave("x", AT, None, SKEW) is None and clock_gave(5, AT, None, SKEW) is None
