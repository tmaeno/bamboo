"""BY THE CURSOR'S LINES ALONE (design "any-column", d3): which statement made a column say V, for a column whose changes no
history keeps.

There is no row of a history to begin V's stay at.  So the lines are read from before the row was made: every write of
the row since is among them, and writtenline says which one made the column say V.

**Two rounds.**  The lines for the row name their transactions, and how each ended stands in a line that does not name
the row.  So these are asked for once the first are had (:meth:`ByLines.more`).  What is not brought back is not known,
and leaves the write as one that may not have been committed.

What a reading by the history shares with this stands here too: when a row was made (:class:`Born`), why a print's lines
may not be all held (:func:`gaps_of`), and the lines of both rounds (:func:`both_rounds`)."""

from __future__ import annotations

import datetime
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Optional, Union

from bamboo.codemap.core.keys import SiteKey
from bamboo.codemap.sql.keys import ColumnKey, TableKey
from bamboo.querier.aims import landing_of
from bamboo.querier.aside import DAY
from bamboo.querier.bringer import BESIDE, Never
from bamboo.querier.heldlines import HeldLines
from bamboo.querier.intake import Question
from bamboo.querier.laidrows import HistoryRows, RawValue
from bamboo.querier.logrecords import RecordLine
from bamboo.querier.pinviews import PinViews
from bamboo.querier.place import printed_text
from bamboo.querier.ran import FILES_HOW, Covered, Expected, PremisePair
from bamboo.querier.stayask import StayAsks, stay_asks
from bamboo.querier.writtenline import Since, Unnamed, WrittenLines, Wrote

BEFORE_THE_CODE = "the row was made before every machine ran the pin's code"
NO_ID = "the row's id is no one text"
NOT_KNOWN_WHEN = "when the row was made is not known"


@dataclass(frozen=True)
class Row:
    """The row a *question* asks about: its *laid* value and the *history*'s rows (laidrows), its *identity* columns and
    their *values* (laidrows.key_values), with what the identity being one row's rests on (*keys*); the fetched row's
    *time* in a column, None where it is not laid or is no time; and when it was *fetched*."""

    question: Question
    laid: RawValue
    history: HistoryRows
    identity: Sequence[ColumnKey]
    values: Any
    keys: Sequence[PremisePair]
    time: Callable[[ColumnKey], Optional[datetime.datetime]]
    fetched: datetime.datetime

    @property
    def id(self) -> Optional[str]:
        """The one text by which the row's id is printed."""
        laid = [self.values.value(column) for column in self.identity]
        return printed_text(laid[0].value) if len(laid) == 1 and laid[0] is not None else None


class Born:
    """When a row was made: at its first row in the history of *attribute*, or at the earliest of the times by the
    database's clock that an INSERT gives its table's columns, where one of these is laid and earlier."""

    def __init__(self, pin: PinViews, attribute: Any) -> None:
        tables = {column.table for column in pin.columns_of(attribute)}
        self._clocked = tuple(dict.fromkeys(
            column for one in pin.writes.writes if one.statement is not None and one.kind == "insert" and one.table in tables
            and one.value.clock == "db" and one.value.offset is None for column in one.columns))  # fmt: skip

    def of(self, row: Row) -> Optional[datetime.datetime]:
        """That time, or one before; None where neither is laid."""
        clocked = [time for column in self._clocked if (time := row.time(column)) is not None]
        return min([*(one.time for one in row.history.rows[:1]), *clocked], default=None)


def gaps_of(pin: PinViews, prints: frozenset[SiteKey], covered: Covered, span: tuple[datetime.datetime, datetime.datetime]
            ) -> tuple[tuple[str, ...], list[PremisePair]]:  # fmt: skip
    """Why a line of one of *prints* in *span* may not be among those held, () where every one is; and what that they are
    rests on."""
    gaps: list[str] = []
    rests: list[PremisePair] = []
    for site in sorted(prints, key=lambda one: (one.span.module.path, one.span.line, one.span.col)):
        landing = landing_of(pin, site)
        why, on = ((f"{FILES_HOW}: none",), ()) if landing is None else Expected.of_print(
            site, landing[0], covered, landing[1]).left_none(span)  # fmt: skip
        gaps += why
        rests += on
    return tuple(dict.fromkeys(gaps)), rests


def ends_asked(written: WrittenLines, row: Row, lines: HeldLines, since: datetime.datetime, end: datetime.datetime) -> StayAsks:
    """The asks for how the transactions of the row's *lines* ended."""
    return stay_asks(written.pin, written.ends_looked_for(lines, since), "", since, end)


def both_rounds(written: WrittenLines, row: Row, asks: StayAsks, read: Mapping[str, RecordLine], since: datetime.datetime,
                end: datetime.datetime) -> HeldLines:  # fmt: skip
    """The lines that *read* holds of *asks* and of those that follow from them (:func:`ends_asked`)."""
    def held(records: Mapping[str, RecordLine]) -> HeldLines:
        return HeldLines(written.pin, records, row.identity, row.values, until=end)

    first = held(asks.answered(read))
    more = ends_asked(written, row, first, since, end).answered(read)
    return held({**asks.answered(read), **more}) if more else first


@dataclass(frozen=True)
class NamedByLines:
    """What the lines say (*written*), by *lines* lines that *asks* brought; *statement*: the one that made the column say
    the value, None where none is named, with all that rests on (*rests*); *since*: the earliest time a line was
    looked for."""

    written: Union[Wrote, Unnamed, str]
    asks: StayAsks
    lines: int
    since: datetime.datetime
    statement: Optional[Any] = None
    rests: tuple[PremisePair, ...] = ()


class ByLines:
    """See the module docstring; one per *attribute* and pin.  *born*: when a row of its class was made; *skew* and
    *stands_from* as byhistory.ByHistory has them."""

    def __init__(self, pin: PinViews, attribute: Any, born: Born, skew: datetime.timedelta,
                 stands_from: datetime.datetime) -> None:  # fmt: skip
        self.pin = pin
        self.written = WrittenLines(pin, attribute)
        self.born = born
        self.skew = skew
        self.stands_from = stands_from

    def asks(self, row: Row, never: Never) -> Union[StayAsks, str]:
        """The first round's asks for *row*, or why there are none; *never*: per value, the writes that can write none of
        it."""
        if self.written.why is not None:
            return self.written.why
        made = self.born.of(row)
        if made is None:
            return NOT_KNOWN_WHEN
        if made - DAY < self.stands_from:
            return BEFORE_THE_CODE
        return NO_ID if row.id is None else stay_asks(self.pin, self.written.looked_for(frozenset(
            never(row.question.value))), row.id, made - DAY, row.fetched + self.skew)  # fmt: skip

    def more(self, row: Row, read: Mapping[str, RecordLine], never: Never) -> Union[StayAsks, str]:
        """The second round's asks, by what the first brought."""
        asks, made = self.asks(row, never), self.born.of(row)
        if isinstance(asks, str) or made is None:
            return str(asks)
        end = row.fetched + self.skew
        lines = HeldLines(self.pin, asks.answered(read), row.identity, row.values, until=end)
        return ends_asked(self.written, row, lines, made - DAY, end)

    def of(self, row: Row, read: Mapping[str, RecordLine], never: Never) -> Union[NamedByLines, str]:
        """What *read*, a case's records of both rounds, say of *row*."""
        asks, made = self.asks(row, never), self.born.of(row)
        if isinstance(asks, str) or made is None:
            return str(asks)
        since, covered = made - DAY, asks.covered(read)
        lines = both_rounds(self.written, row, asks, read, since, row.fetched + self.skew)
        got = self.written.of(row.question.value, lines, Since(made), table_of(row), row.fetched, self.skew, never(
            row.question.value), lambda prints, until: gaps_of(self.pin, prints, covered, (since, until)))  # fmt: skip
        named = NamedByLines(got, asks, len(lines.lines), since)
        return named if not isinstance(got, Wrote) else replace(named, statement=got.statement, rests=tuple(dict.fromkeys(
            (*got.rests, *row.keys, *BESIDE))))  # fmt: skip


def table_of(row: Row) -> Optional[TableKey]:
    """The table the row was read from."""
    return None if row.laid.table is None else TableKey(row.laid.table.lower())
