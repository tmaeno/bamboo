"""THE ONE LEFT (design 3.15.146): which statement wrote the value V that a followed column holds, where no call of the
history's recorder is shown to have made the row that begins V's stay.

K is the newest row of the history before that one whose maker is shown by its call and which says another value than V.
Its run changed the row, and held it from before K's time to its commit.  W is the last write of the column before the
row was fetched, so it wrote V.  W ran after K's run had let the row go, or is a later write of that same run: either
way what its run prints past its write, or past its lock, stands after K's time.

So every statement that writes the column is asked: may a run of it have written V from K to the fetch?  It is **away**

- by its value: it can write no V;
- where it puts back what its row held (the map's write_backs);
- as an INSERT: a row of this id was there at K, and another goes in only past a DELETE of it.  Every DELETE of the
  column's tables, by the map's records, is away too, by a line of its runs that is not there;
- by a line that every run of it prints, and that is not there (Asides.no_line);
- by its own lines: no run of it that may have written since K was to write V;
- **by what the row held**: it takes the row only while the column says one of some constants C, and the row never said
  one from K to W.  Asked only of a statement whose runs leave a history row themselves: what such a run found on the
  row was written before its own row, so where that write left one too, it is any of those from K on but the newest, and
  none of these says C.  And every write excepted from the history's word is away, in the ways above, for each value of
  C.  (V's stay may hold rows after R that say V again: then V itself is a value that a run may have found.)

The rest are **left**, each with why; one nobody asked for the lines of is left.  Where one is left it wrote V.  Where
none is, one of the premises is false: that is said, and is no "not known".

**Which run** brought V to the row at R is a line's to say, of the one left, S (design 3.15.147).  S is not excepted
from the history's word, so a run of it that wrote V left a row that says so before its commit; and after every commit
the status a row holds is the one its last history row records.  So R is the row of the run that brought V, which ran
on R's machine.  Every run of S that changed the row prints one of its lines past the write before that can stand (the
aim's telling AFTER), and this one did so from K to the fetch.  Where the asks searched these files over that stretch,
its line is among those held: **the one line there that names the row by the very value S takes it by
(targetholds.row_said) and does not say that no row was changed is its own**.  Two leave it open, or one that may be
such a line, or one that stands at no one print."""

from __future__ import annotations

import datetime
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Optional, Union

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import SiteKey
from bamboo.codemap.core.view import CENSUS_ASSUMED
from bamboo.codemap.sql.keys import ColumnKey
from bamboo.querier.aims import NoAim
from bamboo.querier.aside import (
    UNREAD_LINE,
    Asides,
    ForRow,
    Open,
    Stretch,
    span_of,
)
from bamboo.querier.laidrows import HistoryRow
from bamboo.querier.logrecords import HOST_CLOCKS
from bamboo.querier.ownwrite import takes_by
from bamboo.querier.pinviews import PinViews
from bamboo.querier.place import PremisePair, pairs_of, printed_text
from bamboo.querier.ran import AFTER, MAY_BE_THIS_ROW, THIS_ROW, Expected
from bamboo.querier.stayask import LOG_CLOCK
from bamboo.querier.stayed import Recorders
from bamboo.querier.targetholds import Wanted, row_said

#: why nothing is read
NO_ROW_BEFORE = "no row before the stay's whose maker is shown says another value"
NOT_LISTED = "the statements that write the column are not every one"
#: why a statement is left, beside the reasons of the ways that it was asked by
MAY_BE_NEW = "the row may have been deleted and made anew"
A_RUN_WROTE = "a run of it was to write the value"
#: a line's time beside a history row's
BESIDE: tuple[PremisePair, ...] = ((LOG_CLOCK, CENSUS_ASSUMED), (HOST_CLOCKS, CENSUS_ASSUMED))

#: per value, the statements that can write none of it, each with what that rests on
Never = Callable[[Any], Mapping[SiteKey, Sequence[PremisePair]]]


@dataclass(frozen=True)
class Seen:
    """The run of the one left: the time (*at*) and the *evidence* of its line beside the stay's row, and what that
    *rests* on, beside what the statement's being named does."""

    at: datetime.datetime
    evidence: Any
    rests: tuple[PremisePair, ...]


@dataclass(frozen=True)
class Brought:
    """*statement*: the one left, None where more are or none is; *run*: its run that wrote the value, None where no one
    line shows it; *left*: each statement that may have written the value, with why; *away*: how many are not; *rests*:
    what the statement's being named rests on."""

    statement: Optional[Any]
    run: Optional[Seen]
    left: Mapping[SiteKey, tuple[str, ...]]
    away: int
    rests: tuple[PremisePair, ...]

    @property
    def none_can(self) -> bool:
        """Whether every statement is away, which no true premises allow."""
        return not self.left


class Bringers:
    """See the module docstring; one per attribute and pin.  *recorders* and *asides*: the attribute's."""

    def __init__(self, pin: PinViews, recorders: Recorders, asides: Asides) -> None:
        self.pin = pin
        self.recorders = recorders
        self.asides = asides
        self.columns = frozenset(pin.columns_of(recorders.history.attribute))
        writers = pin.writes.writers_of(recorders.history.attribute)
        self.listed: tuple[PremisePair, ...] = tuple(writers.statements_assumed)
        self.whole = bool(writers.statements_complete) and recorders.listed
        kinds: dict[SiteKey, set[str]] = {}
        for write in writers.writes:
            if write.statement is not None and isinstance(write.site, SiteKey):  # a statement's is
                kinds.setdefault(write.site, set()).add(write.kind)
        self.sites = tuple(sorted(kinds, key=lambda one: (one.span.module.path, one.span.line, one.span.col)))
        self._inserts = frozenset(site for site, held in kinds.items() if held == {"insert"})
        self._deletes = deletes_of(pin, self.columns)

    def looked_for(self, never: Collection[SiteKey], identity: Collection[ColumnKey]) -> Wanted:
        """The prints whose lines this reads of the row whose *identity* columns are these: of every statement but those
        that can write no value asked about (*never*), and of the DELETEs that an INSERT is asked by."""
        sites = [one for one in self.sites if one not in never and one not in self._inserts]
        return self.asides.prints_of([*sites, *(self._deletes or ())], identity)

    def of(self, known: Optional[tuple[HistoryRow, tuple[PremisePair, ...]]], born: datetime.datetime,
           fetched: datetime.datetime, asked: ForRow, never: Never) -> Union[Brought, str]:  # fmt: skip
        """Which statement wrote the value that *asked*'s stay is of.  *known*: K, and what that its maker is shown
        rests on (Recorders.newest_shown); *born*: when the row was made, or before."""
        if known is None:
            return NO_ROW_BEFORE
        if not self.whole:
            return NOT_LISTED
        stretch = Stretch(known[0].time, fetched, known[1], born)
        value = asked.begins.row.value
        plain = replace(asked, maker=None)
        rests: list[PremisePair] = [*known[1], *self.listed]
        left: dict[SiteKey, tuple[str, ...]] = {}
        for site in self.sites:
            said = self._of(site, value, stretch, plain, never(value))
            if isinstance(said, Open) and site not in (self.asides.excepted or frozenset()):
                said = self._by_what_was_held(site, known[0], stretch, plain, never) or said
            if isinstance(said, Open):
                left[site] = said.why
            else:
                rests += said
        statement, run = None, None
        if len(left) == 1:
            (site,) = left
            statement = self.pin.flow.statement_of(site.span)
            run = self._run(site, statement, stretch, plain)
        return Brought(statement, run, left, len(self.sites) - len(left), tuple(dict.fromkeys(rests)))

    # --- one statement, one value ---

    def _of(self, site: SiteKey, value: Any, stretch: Stretch, asked: ForRow,
            never: Mapping[SiteKey, Sequence[PremisePair]]) -> Union[Sequence[PremisePair], Open]:  # fmt: skip
        """What it rests on that no run of the statement wrote *value* in *stretch*, or why one may have."""
        if site in never:
            return never[site]
        if site in self.asides.backs:
            return self.asides.backs[site].premises
        if site in self._inserts:
            return self._not_new(stretch, asked)
        absent = self.asides.no_line(site, stretch, asked)
        if not isinstance(absent, Open):
            return absent
        own = self._by_its_lines(site, value, stretch, asked)
        return absent if own is None else own

    def _not_new(self, stretch: Stretch, asked: ForRow) -> Union[Sequence[PremisePair], Open]:
        """What it rests on that no INSERT made the row in *stretch*, which begins with a row of its history."""
        if self._deletes is None:
            return Open((MAY_BE_NEW,))
        rests: list[PremisePair] = []
        for site in self._deletes:
            absent = self.asides.no_line(site, stretch, asked)
            if isinstance(absent, Open):
                return Open((MAY_BE_NEW, *absent.why))
            rests += absent
        return tuple(rests)

    def _by_its_lines(self, site: SiteKey, value: Any, stretch: Stretch, asked: ForRow
                      ) -> Union[Sequence[PremisePair], Open, None]:  # fmt: skip
        """The statement by its own lines; None where not every run of it prints one that names the row."""
        got = self.asides.own_runs(site, stretch, asked)
        if got is None or isinstance(got, Open):
            return got
        runs, rests = got
        for run in runs:
            said = run.said
            if said is None or said.row is None or said.row and (said.sets is None or said.sets and said.value is None):
                return Open((UNREAD_LINE,))
            if said.row and said.sets and said.value == printed_text(value) and (
                    run.by is None or run.by >= stretch.lo - asked.skew):  # fmt: skip
                return Open((A_RUN_WROTE,))
        return rests

    # --- by what the row held ---

    def _by_what_was_held(self, site: SiteKey, since: HistoryRow, stretch: Stretch, asked: ForRow, never: Never
                          ) -> Optional[Sequence[PremisePair]]:  # fmt: skip
        """What it rests on that the row never held a value on which the statement runs, from K (*since*) to a run of it
        that wrote V; None where that is not shown."""
        got = self._runs_on(site)
        if got is None:
            return None
        values, rests = got
        rows = [one for one in asked.begins.rows if since.time <= one.time <= stretch.hi]
        if values & {printed_text(one.value) for one in rows[:-1]}:  # all but the one it left, the newest at the latest
            return None
        history = self.recorders.history
        for value in sorted(values):
            away: dict[SiteKey, Sequence[PremisePair]] = {}
            cannot = never(value)
            for other in self.asides.excepted or ():
                said = self._of(other, value, stretch, asked, cannot)
                if not isinstance(said, Open):
                    away[other] = said
            if self.pin.record_holds(history, away) != CENSUS_ASSUMED:
                return None
            rests += [(str(history.followed), CENSUS_ASSUMED), *(pair for one in away.values() for pair in one)]
        return tuple(dict.fromkeys(rests))

    def _runs_on(self, site: SiteKey) -> Optional[tuple[set[str], list[PremisePair]]]:
        """The values of the column on which alone a run of the statement changes the row, and what that rests on: every
        text's WHERE asks the column to equal one bind, whatever else, under which constants alone are stored.  None
        where not so."""
        found: set[str] = set()
        rests: list[PremisePair] = []
        for text in self.recorders.texts_at(site):
            took = takes_by(text, self.columns, self.pin.whole_where) if text.op == "update" else None
            fills = self.pin.fills_of(text, took.bind) if took is not None else None
            if took is None or fills is None or not fills.whole:
                return None
            for one in fills.fills:
                filled = self.pin.flow.expr_of(one.value)
                if not isinstance(filled, E.Constant) or not isinstance(filled.value, str):
                    return None
                found.add(filled.value)
            rests += [*took.rests, *fills.premises]
        return (found, rests) if found else None

    # --- the run ---

    def _run(self, site: SiteKey, statement: Any, stretch: Stretch, asked: ForRow) -> Optional[Seen]:
        """The run of the statement that brought the value to the stay's row (module docstring)."""
        aim, excepted = self.asides.aim_of(site), self.asides.excepted
        told = None if isinstance(aim, NoAim) else next((one for one in aim.telling if one.side == AFTER), None)
        if told is None or excepted is None or site in excepted:
            return None
        span = span_of(stretch, asked.skew)
        gaps, on = Expected.of(told, asked.covered).left_none(span)
        _placed, unplaced = asked.lines.for_ran(told.sites, asked.whose)
        if gaps or any(span[0] <= one.at <= span[1] for one in unplaced):
            return None
        found = []
        for one in asked.lines.at(told.sites):
            at = one.record.time
            if at is None or not span[0] <= at <= span[1] or one.record.machine != asked.begins.row.host \
                    or self.recorders.count_said(statement, one) == 0:  # fmt: skip
                continue
            whose, tied = row_said(one.record, one.placed, told.sites, asked.lines.identity, asked.lines.laid,
                                   told.holds, narrowed=one.removed, key_premises=asked.keys)  # fmt: skip
            if whose in (THIS_ROW, MAY_BE_THIS_ROW):
                found.append((whose, at, one.record.token, tied))
        if [whose for whose, *_ in found] != [THIS_ROW]:
            return None
        ((_whose, at, evidence, tied),) = found
        history = self.recorders.history
        its_row = (str(history.followed), CENSUS_ASSUMED)
        return Seen(at, evidence, tuple(dict.fromkeys(
            (*on, *pairs_of(tied), *self.recorders.premises, its_row, *BESIDE))))  # fmt: skip


def deletes_of(pin: PinViews, columns: Collection[ColumnKey]) -> Optional[dict[SiteKey, tuple[Any, ...]]]:
    """The statements that delete a row of a table that keeps one of *columns*, each with its Writes, by the map's
    records; None where one deletes from a table that is not known."""
    tables = {column.table for column in columns}
    found: dict[SiteKey, tuple[Any, ...]] = {}
    for one in pin.writes.writes:
        if one.statement is None or one.kind != "delete" or not isinstance(one.site, SiteKey):  # a statement's is
            continue
        if one.table is None:
            return None
        if one.table in tables:
            found[one.site] = (*found.get(one.site, ()), one)
    return found
