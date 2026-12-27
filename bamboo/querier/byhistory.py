"""BY THE HISTORY (design 3.15.143): the statement and the run that wrote V, read off the row of the followed history that
begins V's stay and the lines that one round of asks brought (stayask).

V stands on the row since the history's row R (stays.beginning).  The pass that made R is shown by its lines
(stayed.Recorders), and with it the statement that wrote V.  That nothing wrote V since but by leaving such a row is the
premise the history is followed on; the map excepts writes from it, and each of them is asked about for this question
(aside.Asides).  Where all are aside the premise holds here, and V's last write is the one that made R.

Where no pass is shown to have made R, or not by one statement, every statement that writes the attribute is asked
about, and the one left is V's (bringer.Bringers).

**By the cursor's own lines** (writtenline).  Where the class every statement runs through prints what it wrote, the lines
say it themselves: their statement is V's where neither reading above names one, and where one names another, none is.
Nor is one that no line may be of.  And where the lines are of more, the one that the recorder's call names stays, by a
line of its own pass, but not the one left: that no other wrote V is what the lines speak against.

**From when.**  All this reads lines from a day before the row was made: a run of a def may begin before it, and may be
open long after.  The row was made at the history's first row, or at the earliest of the times by the database's clock
that an INSERT gives its table's columns, where one of these is laid and earlier.  And the lines are read as the pin's
prints: where that day before lies before the time since when every machine runs the pin's code, a run of an older one
may have printed something else, and nothing is read.

**What it rests on** is named whole, with the verdicts, a census key's to be read off the stamp (PinViews.judged);
whether that is enough is positive.stand's to say."""

from __future__ import annotations

import datetime
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Optional, Union

from bamboo.codemap.core.keys import SiteKey
from bamboo.codemap.core.view import CENSUS_ASSUMED
from bamboo.codemap.sql.keys import ColumnKey, TableKey
from bamboo.querier import stays
from bamboo.querier.aims import landing_of
from bamboo.querier.aside import DAY, Answer, Asides, ForRow, Stretch
from bamboo.querier.bringer import BESIDE, Bringers, Brought, Never
from bamboo.querier.heldlines import HeldLines
from bamboo.querier.intake import Question
from bamboo.querier.laidrows import HistoryRow, HistoryRows, RawValue
from bamboo.querier.logrecords import RecordLine
from bamboo.querier.pinviews import PinViews
from bamboo.querier.place import printed_text
from bamboo.querier.ran import FILES_HOW, Covered, Expected, PremisePair
from bamboo.querier.stayask import StayAsks, stay_asks
from bamboo.querier.stayed import Recorders, Stayed
from bamboo.querier.targetholds import Wanted
from bamboo.querier.writtenline import NO_PRINT, Since, Unnamed, WrittenLines, Wrote

BEFORE_THE_CODE = "the row was made before every machine ran the pin's code"
NO_ID = "the row's id is no one text"
TWO_NAMED = "the history and the cursor's lines name two statements"
NOT_BORNE_OUT = "the cursor's lines do not bear out the name"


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


@dataclass(frozen=True)
class Named:
    """What the lines say: T-3's answer (*stayed*), the excepted writes away and open (*aside*), the *asks* it was read
    by and how many *lines* they brought.  *statement*: the one that wrote V, None where it is not named; *rests*: all
    that this rests on; *since*: the earliest time a line was looked for.  *brought*: where no call names one, what
    every statement that writes the attribute is said to have done (bringer), or why nothing is."""

    stayed: Stayed
    aside: Answer
    asks: StayAsks
    lines: int
    statement: Optional[Any]
    rests: tuple[PremisePair, ...]
    since: datetime.datetime
    brought: Union[Brought, str, None] = None
    #: what the cursor's lines say of who wrote V, or why nothing; None where *statement* is had without them
    written: Union[Wrote, str, None] = None
    #: whether *statement* is had by these lines alone
    by_line: bool = False


class ByHistory:
    """See the module docstring; one per followed *history* and pin.  *skew*: how far a host's clock may be from the
    database's; *stands_from*: since when every machine that may write the attribute runs the pin's code."""

    def __init__(self, pin: PinViews, history: Any, recorders: Recorders, asides: Asides, bringers: Bringers,
                 skew: datetime.timedelta, stands_from: datetime.datetime) -> None:  # fmt: skip
        self.pin = pin
        self.history = history
        self.recorders = recorders
        self.asides = asides
        self.bringers = bringers
        self.skew = skew
        self.stands_from = stands_from
        self.written = WrittenLines(pin, history.attribute)
        self._looked_for: dict[tuple[frozenset[ColumnKey], frozenset[SiteKey]], tuple[Wanted, ...]] = {}
        tables = {column.table for column in pin.columns_of(history.attribute)}
        self._clocked = tuple(dict.fromkeys(
            column for one in pin.writes.writes if one.statement is not None and one.kind == "insert" and one.table in tables
            and one.value.clock == "db" and one.value.offset is None for column in one.columns))  # fmt: skip

    def _wanted(self, identity: frozenset[ColumnKey], never: frozenset[SiteKey]) -> tuple[Wanted, ...]:
        if (identity, never) not in self._looked_for:
            self._looked_for[identity, never] = (self.asides.looked_for(identity), *self.recorders.looked_for(),
                                                 self.bringers.looked_for(never, identity), *self.written.looked_for())  # fmt: skip
        return self._looked_for[identity, never]

    def asks(self, row: Row, never: Never) -> Union[StayAsks, str]:
        """The asks for *row*, or why there are none; *never*: per value, the writes that can write none of it."""
        begins = self._begins(row)
        if isinstance(begins, str):
            return begins
        since = self._made(row) - DAY
        if since < self.stands_from:
            return BEFORE_THE_CODE
        laid = [row.values.value(column) for column in row.identity]
        text = printed_text(laid[0].value) if len(laid) == 1 and laid[0] is not None else None
        return NO_ID if text is None else stay_asks(
            self.pin, self._wanted(frozenset(row.identity), frozenset(never(row.question.value))), text, since,
            row.fetched + self.skew)  # fmt: skip

    def of(self, row: Row, read: Mapping[str, RecordLine], never: Never) -> Union[Named, str]:
        """What *read*, a case's records, say of *row*; *never*: per value, the writes that can write none of it, each
        with what that rests on."""
        asks, begins = self.asks(row, never), self._begins(row)
        if isinstance(asks, str) or isinstance(begins, str):
            return str(asks)
        made, covered = self._made(row), asks.covered(read)
        lines = HeldLines(self.pin, asks.answered(read), row.identity, row.values, until=row.fetched + self.skew)
        searched: list[PremisePair] = []

        def missing(prints: frozenset[SiteKey], until: datetime.datetime) -> Sequence[str]:
            gaps, on = self._gaps(prints, covered, (made - DAY, until))
            searched.extend(on)
            return gaps

        def wrote(named: Named, other: Optional[tuple[HistoryRow, tuple[PremisePair, ...]]]) -> Named:
            return self._with_written(named, row, begins, lines, other, cannot, lambda prints, until: self._gaps(
                prints, covered, (made - DAY, until)))  # fmt: skip

        cannot = never(row.question.value)
        got = self.recorders.of_row(begins, lines, self.skew, row.keys, ruled_out=cannot, missing=missing)
        by = got.recorded.made
        maker = None if got.recorded.one is None or isinstance(by, str) else (by.by, got.premises)
        known = self.recorders.newest_shown(begins, lines, self.skew, row.keys, missing)
        asked = ForRow(lines, row.keys, covered, begins, self.skew, maker, row.time, self._table(row, got.recorded.one))
        aside = self.asides.of(Stretch(made, row.fetched, None, made) if known is None else Stretch(
            known[0].time, row.fetched, known[1], made), asked, cannot)  # fmt: skip
        # asked for where it is used alone: what it searched stands in what the answer rests on
        other = None if got.recorded.one is not None and self.written.why == NO_PRINT else known if (
            known is None or known[0].value != begins.row.value) else self.recorders.newest_shown(
            begins, lines, self.skew, row.keys, missing, but=begins.row.value)  # fmt: skip
        if got.recorded.one is None:
            brought = self.bringers.of(other, made, row.fetched, asked, never,
                                        lambda: self.recorders.made_after(got, missing))
            if isinstance(brought, Brought) and brought.statement is not None:
                # the row it goes from has a maker by its lines, and that these are every one was searched as well
                return wrote(Named(got, aside, asks, len(lines.lines), brought.statement, tuple(dict.fromkeys(
                    (*brought.rests, *searched))), made - DAY, brought), other)  # fmt: skip
        else:
            brought = None
        holds = self.pin.record_holds(self.history, aside.away)
        # the premise the history is followed on, as it stands for this question
        rests = [(self.history.followed, holds), *(pair for pair in got.premises if pair[0] != self.history.followed),
                 *searched, *aside.rests]  # fmt: skip
        return wrote(Named(got, aside, asks, len(lines.lines), got.recorded.one if holds == CENSUS_ASSUMED else None,
                           tuple(dict.fromkeys(rests)), made - DAY, brought), other)  # fmt: skip

    def _with_written(self, named: Named, row: Row, begins: stays.Beginning, lines: HeldLines,
                      other: Optional[tuple[HistoryRow, tuple[PremisePair, ...]]], cannot: Mapping[SiteKey, Sequence[PremisePair]],
                      missing: Callable[[frozenset[SiteKey], datetime.datetime], tuple[Sequence[str], Sequence[PremisePair]]]
                      ) -> Named:  # fmt: skip
        """*named*, with what the cursor's own lines say of who wrote V (writtenline): its statement where the reading
        by the history names none, and none where the two name two or the lines do not bear the name out (module
        docstring). *other*: the newest row before the stay's whose maker is shown and which says another value."""
        if self.written.why == NO_PRINT:
            return named
        copies = self.recorders.copies
        if copies is not None and begins.n:
            since = Since(begins.rows[begins.n - 1].time, copies)  # the row said it when it was copied
        else:
            since = Since(self._made(row)) if other is None else Since(other[0].time, other[1])
        said_then = copies if copies is not None else named.stayed.premises if named.stayed.recorded.one is not None else None
        got = self.written.of(row.question.value, lines, since, (begins.row.time, said_then), row.fetched, self.skew, cannot,
                              missing, (tuple(by.left), by.rests) if isinstance(by := named.brought, Brought) else None)  # fmt: skip
        if isinstance(got, Unnamed):
            its_call = named.stayed.recorded.one is not None
            if named.statement is None or its_call and named.statement in got.may:
                return replace(named, written=got.why)
            return replace(named, statement=None, written=f"{NOT_BORNE_OUT}: {got.why}")
        if isinstance(got, str) or named.statement == got.statement:
            return replace(named, written=got)
        if named.statement is not None:
            return replace(named, statement=None, written=TWO_NAMED)
        return replace(named, statement=got.statement, written=got, rests=tuple(dict.fromkeys(
            (*got.rests, *row.keys, *BESIDE))), by_line=True)  # fmt: skip

    def _begins(self, row: Row) -> Union[stays.Beginning, str]:
        """The history's row that begins the stay, or why it is not had; its premise is asked for the question."""
        if not row.history.rows:
            return row.history.why or stays.NOT_THE_STAY
        return stays.beginning(row.question, self.history, row.laid, row.history, holds=CENSUS_ASSUMED,
                               born=self._made(row), stands_from=self.stands_from)  # fmt: skip

    def _made(self, row: Row) -> datetime.datetime:
        """When the row was made, or before."""
        clocked = [time for column in self._clocked if (time := row.time(column)) is not None]
        return min([row.history.rows[0].time, *clocked])

    def _table(self, row: Row, one: Any) -> Optional[TableKey]:
        """The table the row was read from, where *one*, the statement that made the stay's row, writes that table alone and
        the history was read from before the row was made; None where one of these is not so."""
        kept = row.history.kept_from
        if one is None or row.laid.table is None or kept is None or kept > self._made(row):
            return None
        table = TableKey(row.laid.table.lower())
        return table if {write.table for write in self.recorders.writes_at(one)} == {table} else None

    def _gaps(self, prints: frozenset[SiteKey], covered: Covered, span: tuple[datetime.datetime, datetime.datetime]
              ) -> tuple[tuple[str, ...], list[PremisePair]]:  # fmt: skip
        """Why a line of one of *prints* in *span* may not be among those held, () where every one is; and what that they
        are rests on."""
        gaps: list[str] = []
        rests: list[PremisePair] = []
        for site in sorted(prints, key=lambda one: (one.span.module.path, one.span.line, one.span.col)):
            landing = landing_of(self.pin, site)
            why, on = ((f"{FILES_HOW}: none",), ()) if landing is None else Expected.of_print(
                site, landing[0], covered, landing[1]).left_none(span)  # fmt: skip
            gaps += why
            rests += on
        return tuple(dict.fromkeys(gaps)), rests
