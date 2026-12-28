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

**At its time.**  What a name goes by has to stand at the time of R.  A pass of the recorder near R does, and so does the run
that says itself that it made R; where a call names the statement, it is by one of these.  A line of the cursor's does
where R's time lies between it and its transaction's end: the transaction holds the row until then.  So the name by the
cursor's lines needs one of its own statement that does, and so does the one left where these lines are read; a pass of
the recorder does not do in its place, as the line of the statement that truly wrote is missing then.  Where the
cursor's lines are not read, the one left needs a pass of the recorder, be it not told which of two near each other
(stays.Match.stands).  Without it lines are missing, and none is named.  Where the code does not surely print either,
nothing is said.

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
from bamboo.querier.aside import DAY, Answer, Asides, ForRow, Stretch
from bamboo.querier.bringer import BESIDE, Bringers, Brought, Never
from bamboo.querier.bylines import (
    BEFORE_THE_CODE,
    NO_ID,
    Born,
    Row,
    both_rounds,
    ends_asked,
    gaps_of,
    table_of,
)
from bamboo.querier.heldlines import HeldLines
from bamboo.querier.laidrows import HistoryRow
from bamboo.querier.logrecords import RecordLine
from bamboo.querier.pinviews import PinViews
from bamboo.querier.place import PremisePair
from bamboo.querier.stayask import StayAsks, stay_asks
from bamboo.querier.stayed import Recorders, Stayed
from bamboo.querier.targetholds import Wanted
from bamboo.querier.writtenline import NO_PRINT, Since, Unnamed, WrittenLines, Wrote

TWO_NAMED = "the history and the cursor's lines name two statements"
NOT_BORNE_OUT = "the cursor's lines do not bear out the name"
#: why a name is not given, though the lines held leave one
NONE_THEN = "no line held stands at the time of the change for the name"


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
    #: why no line at the time of the change bears a name out, or what is not known of the one that does
    then: Optional[str] = None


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
        self.born = Born(pin, history.attribute)

    def _wanted(self, identity: frozenset[ColumnKey], never: frozenset[SiteKey]) -> tuple[Wanted, ...]:
        if (identity, never) not in self._looked_for:
            self._looked_for[identity, never] = (self.asides.looked_for(identity), *self.recorders.looked_for(),
                                                 self.bringers.looked_for(never, identity), *self.written.looked_for(never))  # fmt: skip
        return self._looked_for[identity, never]

    def asks(self, row: Row, never: Never) -> Union[StayAsks, str]:
        """The asks for *row*, or why there are none; *never*: per value, the writes that can write none of it."""
        begins = self._begins(row)
        if isinstance(begins, str):
            return begins
        since = self._made(row) - DAY
        if since < self.stands_from:
            return BEFORE_THE_CODE
        return NO_ID if row.id is None else stay_asks(
            self.pin, self._wanted(frozenset(row.identity), frozenset(never(row.question.value))), row.id, since,
            row.fetched + self.skew)  # fmt: skip

    def more(self, row: Row, read: Mapping[str, RecordLine], never: Never) -> Union[StayAsks, str]:
        """The second round's asks, by what the first brought: how the transactions ended that the cursor's lines name."""
        asks = self.asks(row, never)
        if isinstance(asks, str):
            return asks
        since, end = self._made(row) - DAY, row.fetched + self.skew
        lines = HeldLines(self.pin, asks.answered(read), row.identity, row.values, until=end)
        return ends_asked(self.written, row, lines, since, end)

    def of(self, row: Row, read: Mapping[str, RecordLine], never: Never) -> Union[Named, str]:
        """What *read*, a case's records, say of *row*; *never*: per value, the writes that can write none of it, each
        with what that rests on."""
        asks, begins = self.asks(row, never), self._begins(row)
        if isinstance(asks, str) or isinstance(begins, str):
            return str(asks)
        made, covered = self._made(row), asks.covered(read)
        lines = both_rounds(self.written, row, asks, read, made - DAY, row.fetched + self.skew)
        searched: list[PremisePair] = []

        def missing(prints: frozenset[SiteKey], until: datetime.datetime) -> Sequence[str]:
            gaps, on = gaps_of(self.pin, prints, covered, (made - DAY, until))
            searched.extend(on)
            return gaps

        def wrote(named: Named, other: Optional[tuple[HistoryRow, tuple[PremisePair, ...]]]) -> Named:
            return self._then(self._with_written(named, row, begins, lines, other, cannot, lambda prints, until: gaps_of(
                self.pin, prints, covered, (made - DAY, until))), begins.row)  # fmt: skip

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
        got = self.written.of(row.question.value, lines, since, table_of(row), row.fetched, self.skew, cannot, missing)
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

    def _then(self, named: Named, made: HistoryRow) -> Named:
        """*named*, without its statement where nothing that it goes by stands at the time *made* was (module docstring)."""
        if named.statement is None or named.stayed.recorded.one is not None and not named.by_line:  # its call names it
            return named
        if isinstance(named.written, Wrote):
            span = named.written.at(made.time, stays.made_by(made), self.skew)
            if span is not None:
                return named if span.open is None else replace(named, then=span.open)
        elif not self.recorders.surely_prints or named.stayed.match is not None and named.stayed.match.stands:
            return named
        return replace(named, statement=None, by_line=False, then=NONE_THEN)

    def _begins(self, row: Row) -> Union[stays.Beginning, str]:
        """The history's row that begins the stay, or why it is not had; its premise is asked for the question."""
        if not row.history.rows:
            return row.history.why or stays.NOT_THE_STAY
        return stays.beginning(row.question, self.history, row.laid, row.history, holds=CENSUS_ASSUMED,
                               born=self._made(row), stands_from=self.stands_from)  # fmt: skip

    def _made(self, row: Row) -> datetime.datetime:
        """When the row was made, or before; asked where the history has a row."""
        made = self.born.of(row)
        assert made is not None
        return made

    def _table(self, row: Row, one: Any) -> Optional[TableKey]:
        """The table the row was read from, where *one*, the statement that made the stay's row, writes that table alone and
        the history was read from before the row was made; None where one of these is not so."""
        kept = row.history.kept_from
        if one is None or row.laid.table is None or kept is None or kept > self._made(row):
            return None
        table = table_of(row)
        return table if {write.table for write in self.recorders.writes_at(one)} == {table} else None
