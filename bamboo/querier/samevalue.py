"""WHETHER A WRITTEN VALUE IS THE ONE THE ROW SAID LATER (design "any-column", d3): the one place where a value that a line
shows is set against one read from the database.

The column's type is not known here.  So "the same" and "another" are each said only where they are so for every type that
could hold the two, and all else is not known (None): a number may have been rounded and a time cut to its second, a text
cut to its column's length or filled with blanks, and a text may have been turned into a number or a time.
Oracle keeps an empty text as NULL.

Of a time that the database's clock gave, the value is not seen, and the clock is read when the statement begins to
run, which may be long before the line is printed, as it waits for the row.  So it is another only where the value is
later than the line, or earlier than anything the transaction had done before (:func:`clock_gave`)."""

from __future__ import annotations

import datetime
from decimal import Decimal, InvalidOperation
from typing import Optional

from bamboo.querier.laidrows import when

#: what a time and a number may lose on their way into the column, and into what is read of it
_TIME_KEPT, _NUMBER_KEPT = datetime.timedelta(seconds=1), Decimal(1)
_CLOSE = Decimal("1e-9")


def same(said: object, wrote: object) -> Optional[bool]:
    """Whether a column that was set to *wrote* says *said*, as it was read; None where that is not known."""
    if said in (None, "") or wrote in (None, ""):
        return said in (None, "") and wrote in (None, "")
    if isinstance(wrote, datetime.datetime):
        at = when(said) if isinstance(said, str) else None
        if at is None or wrote.tzinfo is not None:
            return None
        return True if at == wrote else None if abs(at - wrote) <= _TIME_KEPT else False
    if isinstance(said, (int, float, Decimal)) or isinstance(wrote, (int, float, Decimal)):
        return _same_number(said, wrote)
    if not isinstance(said, str) or not isinstance(wrote, str):
        return None
    if said == wrote:
        return True
    if when(said) is not None or not (said.isascii() and wrote.isascii()):
        return None
    if _is_number(said) and _is_number(wrote) and _same_number(said, wrote) is not False:
        return None  # the same in a column of numbers, it may be, and another in one of texts
    one, other = said.rstrip(), wrote.rstrip()
    return None if one.startswith(other) or other.startswith(one) else False


def _is_number(text: str) -> bool:
    try:
        Decimal(text)
    except InvalidOperation:
        return False
    return True


def _same_number(said: object, wrote: object) -> Optional[bool]:
    try:
        one, other = Decimal(str(said)), Decimal(str(wrote))
        if not one.is_finite() or not other.is_finite():
            return None
        apart = abs(one - other)
    except InvalidOperation:
        return None
    if apart == 0:
        return True
    return None if apart < _NUMBER_KEPT or apart <= _CLOSE * max(abs(one), abs(other)) else False


def clock_gave(said: object, printed: datetime.datetime, before: Optional[datetime.datetime],
               skew: datetime.timedelta) -> Optional[bool]:  # fmt: skip
    """False where the database's clock surely did not give *said* to a statement whose line was *printed* then and whose
    transaction had printed another line *before*; else None."""
    if said in (None, ""):
        return False
    at = when(said) if isinstance(said, str) else None
    if at is None:
        return None
    late = at > printed + skew + _TIME_KEPT
    return False if late or before is not None and at < before - skew - _TIME_KEPT else None
