"""THE ONE LEFT (design 3.15.146): which statement wrote the value V that a followed column holds, where no call of the
history's recorder is shown to have made the row that begins V's stay.

K is the newest row of the history before that one whose maker is shown by its call and which says another value than V.
Its run changed the row, and held it from before K's time to its commit.  A statement that takes the row only while the
column says V brought no V, though it may write it again.  W is the last write of the column before the row was fetched
but for those: so it is there, and it wrote V.  W ran after K's run had let the row go, or is a later write of that same
run: either way what its run prints past its write, or past its lock, stands after K's time.

So every statement that writes the column is asked: may a run of it have written V from K to the fetch?  It is **away**

- by its value: it can write no V;
- where it puts back what its row held (the map's write_backs);
- where it runs on V alone, by the constants under the bind by which its WHERE asks the column;
- where a test on its way asks the very value that it writes, and with V there the run goes another way
  (querier.ownvalue, design 3.15.150);
- as an INSERT: a row of this id was there at K, and another goes in only past a DELETE of it.  Every DELETE of the
  column's tables, by the map's records, is away too, by a line of its runs that is not there;
- by a line that every run of it prints, and that is not there (Asides.no_line);
- by its own lines: no run of it that may have written since K was to write V;
- **by what the row held**: it takes the row only while the column says one of some constants C, and the row never said
  one from K to W.  Asked only of a statement whose runs leave a history row themselves: what such a run found on the
  row was written before its own row, so where that write left one too, it is any of those from K on but the newest, and
  none of these says C.  And every write excepted from the history's word is away, in the ways above, for each value of
  C.  (V's stay may hold rows after R that say V again: then V itself is a value that a run may have found.)

  That a write "left one too" is the history's word at a commit: a value that the same run wrote over is in no row.  No
  two statements of one run do so on pin b (counted on its code; to be counted again where the pin moves).

The rest are **left**, each with why; one nobody asked for the lines of is left.  Where one is left it wrote V.  Where
none is, one of the premises is false: that is said, and is no "not known".

**Where more are left, from a later time** (design 3.15.148).  K may be hours before R.  Where none of those left is
excepted, a line L of one of them, S, may show a run X that held the row just before R:

- its print is the next thing after S (PATH.next_after), it is surely of the row by the value S takes it by, and says
  that S changed one row or more;
- it stands on R's machine, surely before the last line that the recorder's pass matched with R printed before its
  INSERT (Recorders.made_after);
- every text of S sets the column.

A write that committed V before X got the row would have left a row that says V before L, and R, the first of the stay,
came after it.  So W is X's own or ran after X.  X's own writes before S were written over by S; so W is S, or stands
after S, and then after L, as does all that a later run prints past its lock.  So every other one left is asked again
from L on, a clock's difference allowed; where each is away, S wrote V.  By what the row held only where S can write none
of the constants it runs on, for it may have found what S wrote, and the excepted ones are still asked from K on.  That X
held the row at that time itself is not said: L may stand up to a clock's difference after it.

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
from bamboo.querier import stays
from bamboo.querier.aims import NoAim, sql_of
from bamboo.querier.aside import (
    UNREAD_LINE,
    Asides,
    ForRow,
    Open,
    Stretch,
    span_of,
)
from bamboo.querier.assumed import ONE_RUN
from bamboo.querier.laidrows import HistoryRow
from bamboo.querier.logrecords import HOST_CLOCKS
from bamboo.querier.ownvalue import OwnValues
from bamboo.querier.ownwrite import takes_by
from bamboo.querier.path import premises_of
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
#: the pass that made the stay's row, with what that rests on, None where it is not shown (Recorders.made_after)
Maker = Callable[[], Optional[tuple[stays.Pass, tuple[PremisePair, ...]]]]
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
    line shows it; *held*: the line by which a run held the row just before the stay's, where the name needed one; *left*:
    each statement that may have written the value, with why; *away*: how many are not; *rests*:
    what the statement's being named rests on."""

    statement: Optional[Any]
    run: Optional[Seen]
    left: Mapping[SiteKey, tuple[str, ...]]
    away: int
    rests: tuple[PremisePair, ...]
    held: Optional[Seen] = None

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
        self._own_values = OwnValues(pin, self.columns)
        self._next: dict[SiteKey, dict[SiteKey, tuple[PremisePair, ...]]] = {}

    def looked_for(self, never: Collection[SiteKey], identity: Collection[ColumnKey]) -> Wanted:
        """The prints whose lines this reads of the row whose *identity* columns are these: of every statement but those
        that can write no value asked about (*never*), and of the DELETEs that an INSERT is asked by."""
        sites = [one for one in self.sites if one not in never and one not in self._inserts]
        return self.asides.prints_of([*sites, *(self._deletes or ())], identity)

    def of(self, known: Optional[tuple[HistoryRow, tuple[PremisePair, ...]]], born: datetime.datetime,
           fetched: datetime.datetime, asked: ForRow, never: Never, maker: Maker) -> Union[Brought, str]:  # fmt: skip
        """Which statement wrote the value that *asked*'s stay is of.  *known*: K, and what that its maker is shown
        rests on (Recorders.newest_shown); *born*: when the row was made, or before; *maker*: the pass that made the
        stay's row, asked for where K leaves more than one."""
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
            if isinstance(said, Open) and (alone := self._on_the_value_alone(site, value)) is not None:
                said = alone
            if isinstance(said, Open) and (own := self._own_values.cannot(self.recorders.texts_at(site), value)) is not None:
                said = own
            if isinstance(said, Open) and site not in (self.asides.excepted or frozenset()):
                said = self._by_what_was_held(site, known[0].time, stretch, plain, never) or said
            if isinstance(said, Open):
                left[site] = said.why
            else:
                rests += said
        statement, run, held = None, None, None
        if len(left) > 1 and (got := self._from_a_later_time(left, value, stretch, plain, never, maker)) is not None:
            site, held, stretch, more = got
            left = {site: left[site]}
            rests += more
        if len(left) == 1:
            (site,) = left
            statement = self.pin.flow.statement_of(site.span)
            run = self._run(site, statement, stretch, plain)
        return Brought(statement, run, left, len(self.sites) - len(left), tuple(dict.fromkeys(rests)), held)

    # --- from a later time ---

    def _from_a_later_time(self, left: Collection[SiteKey], value: Any, since: Stretch, asked: ForRow, never: Never,
                           maker: Maker) -> Optional[tuple[SiteKey, Seen, Stretch, list[PremisePair]]]:  # fmt: skip
        """The one of *left* that wrote V, by a line of its own (module docstring), with that line, the stretch from it to
        the fetch and what the others' being away rests on; None where that is not shown."""
        if self.asides.excepted is None or not self.asides.excepted.isdisjoint(left):
            return None
        made = maker()
        if made is None:
            return None
        by, its = made
        lines = [(one.record.time, (one.record.file, one.record.offset), site, one, rests)
                 for site in left for one, rests in self._lines_next_to(site, asked)]  # fmt: skip
        before = [one for one in lines if stays.surely_before(one[:2], (by.after, by.after_place), asked.skew)]
        if not before:
            return None
        at, _place, wrote, line, on = max(before, key=lambda one: one[:2])
        if at - asked.skew <= since.lo:
            return None  # K says as much
        held = Seen(at, line.record.token, tuple(dict.fromkeys((*on, *its, *stays.IN_ORDER, *BESIDE))))
        stretch = replace(since, lo=at - asked.skew, free=held.rests)
        rests = list(held.rests)
        for site in left:
            if site == wrote:
                continue
            said = self._of(site, value, stretch, asked, never(value))
            if isinstance(said, Open):
                # the row says at that time what the last one surely made by then says, or a later one; K's run held it at K
                begins = max((since.lo, *(one.time for one in asked.begins.rows if stays.made_by(one) <= stretch.lo)))
                said = self._by_what_was_held(site, begins, since, asked, never, beside=wrote) or said
            if isinstance(said, Open):
                return None
            rests += said
        return wrote, held, stretch, rests

    def _lines_next_to(self, site: SiteKey, asked: ForRow) -> list[tuple[Any, tuple[PremisePair, ...]]]:
        """The lines on the machine of the stay's row that a run of the statement printed next after it had changed the
        row, each with what that rests on."""
        aim, statement = self.asides.aim_of(site), self.pin.flow.statement_of(site.span)
        if isinstance(aim, NoAim) or not self.recorders.surely_writes(statement):
            return []
        found = []
        for told in aim.telling:
            near = self._next_to(site, statement) if told.side == AFTER else {}
            for one in asked.lines.at(told.sites & set(near)):
                if one.record.machine != asked.begins.row.host or not one.sites <= set(near) or not (
                        self.recorders.count_said(statement, one)):  # fmt: skip
                    continue
                whose, tied = self._whose(one, told, asked)
                if whose == THIS_ROW:
                    found.append((one, (*told.rests, *(pair for each in one.sites for pair in near[each]), *pairs_of(tied))))
        return found

    def _next_to(self, site: SiteKey, statement: Any) -> Mapping[SiteKey, tuple[PremisePair, ...]]:
        """The prints of the statement's def that stand next after it (PATH.next_after), each with what that rests on."""
        if site not in self._next:
            def_ = self.pin.flow.function_of(statement)
            may_end = None if def_ is None else self.pin.may_end_of(def_)
            found: dict[SiteKey, tuple[PremisePair, ...]] = {}
            if def_ is not None and may_end is not None:  # a def with no record of ends has none that is known
                at = {one: self.pin.flow.statement_of(one.span) for one in self.pin.path.stand_in.prints_of(def_)}
                commits, rollbacks = self.pin.ends_of(def_)
                own, runners = sql_of(self.pin, def_)
                stops = {*(commits or ()), *rollbacks, *may_end, *own}
                for one, to in at.items():
                    closed = self.pin.path.next_after(
                        statement, to, {*stops, *(other for each, other in at.items() if each != one)}, runners)  # fmt: skip
                    if closed is not None:
                        found[one] = (*premises_of(closed), (ONE_RUN, CENSUS_ASSUMED))
            self._next[site] = found
        return self._next[site]

    @staticmethod
    def _whose(line: Any, told: Any, asked: ForRow) -> tuple[str, Any]:
        """Whose row a line at one of the prints of *told* is, by the value that the statement takes its own by."""
        return row_said(line.record, line.placed, told.sites, asked.lines.identity, asked.lines.laid, told.holds,
                        narrowed=line.removed, key_premises=asked.keys)  # fmt: skip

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

    def _on_the_value_alone(self, site: SiteKey, value: Any) -> Optional[Sequence[PremisePair]]:
        """What it rests on that the statement takes the row only while the column says *value*, which it brings to none
        then; None where that is not so."""
        got = self._runs_on(site)
        return got[1] if got is not None and got[0] == {printed_text(value)} else None

    def _by_what_was_held(self, site: SiteKey, since: datetime.datetime, stretch: Stretch, asked: ForRow, never: Never,
                          beside: Optional[SiteKey] = None) -> Optional[Sequence[PremisePair]]:  # fmt: skip
        """What it rests on that the row never held a value on which the statement runs, from the row at *since* to a run
        of it that wrote V; None where that is not shown.  The excepted writes are asked over *stretch*.  *beside*: a
        statement whose value the run may have found with no row that says so, which can write none of these then."""
        got = self._runs_on(site)
        if got is None:
            return None
        values, rests = got
        rows = [one for one in asked.begins.rows if since <= one.time <= stretch.hi]
        if values & {printed_text(one.value) for one in rows[:-1]}:  # all but the one it left, the newest at the latest
            return None
        history = self.recorders.history
        for value in sorted(values):
            away: dict[SiteKey, Sequence[PremisePair]] = {}
            cannot = never(value)
            if beside is not None:
                if beside not in cannot:
                    return None
                rests += cannot[beside]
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
            whose, tied = self._whose(one, told, asked)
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
