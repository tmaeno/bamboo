"""ASIDE (design 3.15.142, C): which of a followed history's **excepted** writes are set aside for one question.

An excepted write (PinViews.excepted) is one whose history row may be missing, or say what the row does not hold.  While
one of them may have written the asked value since the row where the stretch begins, nothing read off the history's rows
stands (PinViews.record_holds).  So each is asked about by itself, over one :class:`Stretch`, and is *away* where it is
shown that no run of it that wrote the value committed there:

- it can write no such value, whatever run it is (*never*, WRITES' answer by the value);
- it puts back the value its row held, read in the same transaction under the row's lock (the map's write_backs): a run
  of it changes nothing;
- a line that every such run prints is not there: RAN's not-seen over the stretch, by what tells of the write
  (aims.Telling), on any side; a line whose id the class of its value does not tell is this row's or another's by the
  very value the write takes its row by (:meth:`Asides._whose`);
- the next thing it does is to call the history's one recorder, whose first line names the row: every pass of the recorder
  that began in the stretch left a history row of its own, so no run of the write left none.  A pass and its row hang
  together by their times (stays.each_left_a_row), so there have to be as many passes as rows.  A row whose own pass is
  not there would stand in for one that is missing: so every pass counts, from a day before the row was there;
- it makes the row, and the row is older (:meth:`Asides._by_birth`): the fetched row holds the time its own INSERT gave
  it, by the database's clock, and that is before the stretch;
- each of its runs prints its **own line** before it, with the value it is to write, and none of them can have written the
  value there (:meth:`Asides._by_its_lines`);
- it writes no row of the table that the fetched row was read from, where the fetch names that table and the maker of the
  stay's row wrote it there, with no row of the value after it in the history (:meth:`Asides._elsewhere`);
- it makes a row under an id that a sequence gives there, and this row's id is older (:meth:`Asides._of_a_new_id`);
- each of its runs on the row is seen to have committed before the history's row before the stay's, which says another
  value (:meth:`Asides._ended_before`): that row is a copy of the object's own, so nothing the run wrote was there by then;
- where the recorder prints nothing, each run that changed the row says in its def's own line from what value to what, and
  none of them can have written the value there (:meth:`Asides._by_its_def`).

The rest stay open, each with why.  A history is taken at its word for the question where none does.

**By its own lines**, updateTask_JEDI.  Every run on the row counts, from a day before the row was there, since its line
stands before it holds the row.  With R the row that begins V's stay and r1 the one before it:

- a line that sets no status, or that of another row, is of no writer of it;
- a run that was to write V and called the recorder left a row of its own.  Before R it is R's maker or its write did not
  stand; after R it had read another value, so V had gone without a row: open;
- one that did not call it is too early where it is seen past its write before r1; up to R it may have begun the stay:
  open; after R, or past the line of R's maker (:meth:`Asides._past_the_maker`), it wrote V over V.  Then V may have
  gone and come back by it, and every excepted write of any other value is asked about too, from R on (*again*);
- a run that was to write another value is of no matter before R.  After R, with V written again, it is such a write: away
  where its line past the commit says that it changed no row.  One with no such line may have committed all the same:
  its process may have been stopped between the two, as JEDI's is several times a day.

V is written again too where the history has another row of V after R, or another excepted write than the one that wrote
the other value wrote V over V: that one is open then as well (:class:`Other`).

**By what its def says it changed**, updateJobStatus (ownrecord; design 3.15.149, B1).  The line stands between the write
and the commit, while the row is held, with how many rows were changed, the value the run had read before (which may be
stale) and the one it wrote.  A run comes to the recorder's call where the two differ:

- one that wrote V and came to the call left a row where it stood: before R there is none, so it did not stand; where it
  is not surely before R's maker, V may have gone;
- one that wrote V and did not come to it may have brought V, where it is not surely past the end of R's maker; past
  that it wrote V over V (*again*);
- one that wrote another value and came to the call is of no matter: after R it did not stand, for no row says it;
- one that wrote another value and did not come to it is of no matter before R's maker, and after it as above."""

from __future__ import annotations

import datetime
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Optional, Union

from bamboo.codemap.core.keys import AttributeKey, SiteKey, StmtKey
from bamboo.codemap.core.view import CENSUS_ASSUMED, ViewError
from bamboo.codemap.panda import view as PV
from bamboo.codemap.sql.keys import ColumnKey, TableKey
from bamboo.querier.aims import (
    EVERY_LINE,
    NO_OTHER_PROCESS,
    Aim,
    NoAim,
    if_raised,
    landing_of,
)
from bamboo.querier.assumed import ONE_RUN
from bamboo.querier.heldlines import Held, HeldLines, Whose
from bamboo.querier.ownrecord import OwnRecords
from bamboo.querier.pinviews import PinViews
from bamboo.querier.place import NOT_COVERED, Tie, pairs_of, printed_text
from bamboo.querier.ran import (
    BEFORE,
    NOT_SEEN,
    OTHER_ROW,
    THIS_ROW,
    UNPLACED_IN_SPAN,
    Covered,
    Expected,
    PremisePair,
    Since,
    ran,
)
from bamboo.querier.stayed import OwnRun, Recorders, Recording
from bamboo.querier.stays import Beginning, Pass, each_left_a_row, surely_before
from bamboo.querier.targetholds import (
    TargetHolds,
    Wanted,
    names_the_row,
    row_taken,
)

DAY, SECOND = datetime.timedelta(days=1), datetime.timedelta(seconds=1)
#: a write's own print: the recorder's call for it, the print, its files by the logger's name, and what it rests on that
#: each line of it holds the row's id
OwnPrint = tuple[Recording, SiteKey, Mapping[str, tuple[Any, ...]], tuple[PremisePair, ...]]
#: why a write is not away
NO_LINE_TELLS = "no line of its runs tells"
A_PASS_WITH_NO_ROW = "a pass of the recorder may have left no history row"
UNREAD_LINE = "an own line of it cannot be read"
MAY_HAVE_BEGUN = "a run of it that left no row may have begun the stay"
WENT_AND_CAME = "a run past the stay's row read another value"
ANOTHER_VALUE = "a run past the stay's row may have written another value"
MAY_BE_ANOTHERS = "a line that may be the recorder's on the row"


@dataclass(frozen=True)
class Stretch:
    """The time a question's excepted writes are asked about: from *lo*, the time of a history row whose maker is known,
    to *hi*, the fetch, both by the database's clock.  *free*: what it rests on that a run held the row at *lo* (ran's),
    None where no maker is known; *born*: when the row was made, or the earliest it is known to have been there, no later
    than *lo*."""

    lo: datetime.datetime
    hi: datetime.datetime
    free: Optional[tuple[PremisePair, ...]]
    born: datetime.datetime


@dataclass(frozen=True)
class ForRow:
    """What the asks brought for the row: its *lines*, what its identity being one row's rests on (*keys*), what was
    searched for them (*covered*), the history's rows with the one that *begins* the stay, and how far a host's clock may be
    from the database's (*skew*).  *maker*: the pass shown to have made that row, with what that rests on; None where
    none is."""

    lines: HeldLines
    keys: Sequence[PremisePair]
    covered: Covered
    begins: Beginning
    skew: datetime.timedelta
    maker: Optional[tuple[Pass, tuple[PremisePair, ...]]] = None
    #: the fetched row's time in a column, None where it is not laid or is no time
    laid: Callable[[ColumnKey], Optional[datetime.datetime]] = lambda _column: None
    #: the table the row was read from at the fetch, where the maker's statement writes that one alone (design 3.15.149,
    #: B3); None where the fetch does not say, or that is not so
    table: Optional[TableKey] = None

    @cached_property
    def whose(self) -> Whose:
        """Whose row each line is."""
        return self.lines.by_class(self.keys)

    @cached_property
    def written_again(self) -> bool:
        """Whether the history has a row of the stay's value after the one that begins the stay."""
        return any(row.value == self.begins.row.value for row in self.begins.rows[self.begins.n + 1:])


@dataclass(frozen=True)
class Answer:
    """*away*: each excepted write set aside, with what that rests on; *open*: each other one, with why."""

    away: Mapping[SiteKey, tuple[PremisePair, ...]]
    open: Mapping[SiteKey, tuple[str, ...]]

    @property
    def rests(self) -> tuple[PremisePair, ...]:
        return tuple(dict.fromkeys(pair for one in self.away.values() for pair in one))


@dataclass(frozen=True)
class Open:
    """*why* a write is not away."""

    why: tuple[str, ...]


@dataclass(frozen=True)
class Again:
    """No run of a write began the stay, by what its own lines *rests* on, and one wrote the value over itself after."""

    rests: tuple[PremisePair, ...]


@dataclass(frozen=True)
class Other:
    """The same, and one was to write another value, which the history does not have: away only where no write, this one or
    another, wrote the asked value after the stay's row."""

    rests: tuple[PremisePair, ...]


class Asides:
    """See the module docstring; one per attribute and pin.  *recorders*: the attribute's (stayed.Recorders), whose history
    is the one; *aim_of*: what to look for of the statement at a site (aims.aim)."""

    def __init__(self, pin: PinViews, attribute: AttributeKey, recorders: Recorders,
                 aim_of: Callable[[SiteKey], Union[Aim, NoAim]]) -> None:  # fmt: skip
        self.pin = pin
        self.recorders = recorders
        self.excepted = pin.excepted(recorders.history)
        self.aim_of = aim_of
        columns = set(pin.columns_of(attribute))
        self.backs = {site: one for (site, column), one in PV.write_backs_of(pin.fragment).items() if column in columns}

    def looked_for(self, identity: Collection[ColumnKey]) -> Wanted:
        """The prints that tell of an excepted write (:meth:`prints_of`); of one that can write no value asked about
        too: where the value was written over itself, every other is asked about."""
        return self.prints_of(self.excepted or (), identity)

    def prints_of(self, sites: Collection[SiteKey], identity: Collection[ColumnKey]) -> Wanted:
        """The prints whose lines tell of a write at one of *sites* and name the row whose *identity* columns are these.
        Of one of which none does so by a value, those that show its binds: many defs print the id under one bind's
        name, so that is asked for only where nothing else tells.  Not of a write that puts back what it read."""
        holds: dict[SiteKey, tuple[TargetHolds, ...]] = {}
        binds: dict[SiteKey, tuple[str, ...]] = {}
        for site in sorted(set(sites) - set(self.backs), key=str):
            rows, aim = self.pin.asked_rows.of(site), self.aim_of(site)
            named = [(print_, one.holds) for one in (() if isinstance(aim, NoAim) else aim.telling) for print_ in one.sites
                     if names_the_row(self.pin.logs.records.get(print_, ()), one.holds, None)]  # fmt: skip
            for print_, held in named:
                holds[print_] = tuple(dict.fromkeys((*holds.get(print_, ()), held)))
            by = tuple(bind for column, bind in rows.columns if column in identity) if rows.whole and rows.unique else ()
            asked = bool(by) and len(by) == len(set(identity))
            if not asked and len(set(identity)) == 1 and not isinstance(aim, NoAim):
                by, asked = aim.binds, bool(aim.binds)  # a text that is not read whole, but for how it takes the row
            for shown in self.pin.bind_prints.of(site) if not named and asked else ():
                binds[shown.print] = tuple(dict.fromkeys((*binds.get(shown.print, ()), *by)))
        return Wanted(holds, binds)

    def of(self, stretch: Stretch, asked: ForRow, never: Mapping[SiteKey, Sequence[PremisePair]]) -> Answer:
        """Each excepted write, away or open, over *stretch*.  *never*: the writes that can write no value asked about,
        each with what that rests on."""
        away: dict[SiteKey, tuple[PremisePair, ...]] = {}
        left: dict[SiteKey, tuple[str, ...]] = {}
        # V was written again after the stay's row: by a write that left a row of it, or, below, by one that left none
        again = asked.written_again
        order = sorted(self.excepted or (), key=lambda one: (one.span.module.path, one.span.line, one.span.col))
        for site in order:
            said = self._of(site, stretch, asked, never)
            again = again or isinstance(said, Again)
            if isinstance(said, Open):
                left[site] = said.why
            else:
                away[site] = tuple(dict.fromkeys(said.rests if isinstance(said, (Again, Other)) else said))
        if again:  # any other value may have stood between, since the stay's row
            # and since the maker's line before it, for the maker itself may have written one after the statement named
            start = min([asked.begins.row.time, *([asked.maker[0].after] if asked.maker else [])])
            since = Stretch(start, stretch.hi, asked.maker[1] if asked.maker else None, stretch.born)
            for site in [one for one in order if one in away]:
                also = self._of(site, since, asked, {}, again=True)
                if isinstance(also, Other):
                    also = Open((ANOTHER_VALUE,))
                if isinstance(also, Open):
                    del away[site]
                    left[site] = also.why
                else:
                    more = also.rests if isinstance(also, Again) else also
                    away[site] = tuple(dict.fromkeys((*away[site], *more)))
        return Answer(away, left)

    def _of(self, site: SiteKey, stretch: Stretch, asked: ForRow, never: Mapping[SiteKey, Sequence[PremisePair]], *,
            again: bool = False) -> Union[Sequence[PremisePair], Open, Again, Other]:  # fmt: skip
        """*again*: *stretch* begins with the stay's own row, and any other value is asked about."""
        if site in never:
            return never[site]
        if site in self.backs:
            return self.backs[site].premises
        for apart in (self._elsewhere, self._of_a_new_id) if asked.table is not None else ():
            rests = apart(site, asked)
            if rests is not None:
                return rests
        absent = self.no_line(site, stretch, asked)
        if not isinstance(absent, Open):
            return absent
        ended = None if again else self._ended_before(site, stretch, asked)
        if ended is not None:
            return ended
        for reading in (self._by_birth, self._by_its_lines, self._by_its_def, self._recorded):
            said = reading(site, stretch, asked)
            if said is not None:
                return said
        return absent

    # --- another table's row, another id's ---

    def _tables_of(self, site: SiteKey) -> frozenset[Optional[TableKey]]:
        return frozenset(one.table for one in self.pin.writes.writes if one.statement is not None and one.site == site)

    def _elsewhere(self, site: SiteKey, asked: ForRow) -> Optional[tuple[PremisePair, ...]]:
        """What it rests on that the write is of no row of the table that the fetched one stood in (B3): the maker wrote the
        value into that table's row, and that is the row fetched.  Between, it can have left the table only by a DELETE
        and come back only by an INSERT into it: one that is excepted is asked about by itself, and any other leaves a
        row in the history.  So None where the history has a row of the value after the stay's: the write may have changed
        the object while it stood in another table."""
        tables = self._tables_of(site)
        if asked.maker is None or asked.written_again or not tables or None in tables or asked.table in tables:
            return None
        return tuple(dict.fromkeys((*asked.keys, *asked.maker[1])))

    def _of_a_new_id(self, site: SiteKey, asked: ForRow) -> Optional[tuple[PremisePair, ...]]:
        """What it rests on that the write made another object's row (B4): an INSERT under an id that a sequence gives there,
        where a history row before the stay's shows this id to be older than the stay.  One id names one object."""
        tables = self._tables_of(site)
        if not asked.begins.n or not tables or not tables <= self.pin.new_ids(site):
            return None
        return tuple(asked.keys)

    # --- the row's birth ---

    def _by_birth(self, site: SiteKey, stretch: Stretch, asked: ForRow) -> Optional[tuple[PremisePair, ...]]:
        """What it rests on that no run of the write made the row in the stretch: it is an INSERT of the row, which gives a
        column the database's time, and the fetched row's is older by a second or more, what the column keeps.  None
        where that is not shown.  Another statement may have given the column an older time since: each one is asked not
        to have done so in the stretch, by its own lines, or by one of its lines that is not there."""
        made = [one for one in self.pin.writes.writes if one.statement is not None and one.site == site]
        if not made or any(one.kind != "insert" for one in made):
            return None
        for one in made:
            attribute = one.attribute if one.attribute is not None else self._kept_in(one.columns)
            if one.value.clock != "db" or one.value.offset is not None or attribute is None:
                continue
            born = next((time for column in one.columns if (time := asked.laid(column)) is not None), None)
            if born is None or born + SECOND > stretch.lo.replace(microsecond=0):
                continue
            rests = self._kept_since(attribute, frozenset(one.columns), stretch, asked)
            if rests is not None:
                return rests
        return None

    def _kept_in(self, columns: Collection[ColumnKey]) -> Optional[AttributeKey]:
        """The one attribute that a class keeps in *columns*; None for none and for more.  An INSERT written out beside the
        class, getTasksToRefine_JEDI's, names its columns alone."""
        kept = {self.pin.columns.attribute_of(column, written=True) for column in columns}
        return kept.pop() if len(kept) == 1 else None

    def _kept_since(self, attribute: AttributeKey, columns: frozenset[ColumnKey], stretch: Stretch, asked: ForRow
                    ) -> Optional[tuple[PremisePair, ...]]:  # fmt: skip
        """What it rests on that no statement gave the row another time in *attribute* over *stretch* than the INSERT that
        made it; None where one may have.  The map's writers of an attribute are the statements that write a column of
        its name: where its *columns* are named otherwise, some would be missing, and nothing is said (R2244)."""
        if {column.column for column in columns} != {attribute.name.lower()}:
            return None
        writers = self.pin.writes.writers_of(attribute)
        rests: list[PremisePair] = list(writers.statements_assumed)
        if not writers.statements_complete:
            return None
        for site in dict.fromkeys(one.site for one in writers.writes if one.statement is not None and one.kind != "insert"):
            assert isinstance(site, SiteKey)  # a statement's
            absent = self.no_line(site, stretch, asked)
            more = self._never_sets(site, columns, stretch, asked) if isinstance(absent, Open) else tuple(absent)
            if more is None:
                return None
            rests += more
        return tuple(rests)

    def _never_sets(self, site: SiteKey, columns: frozenset[ColumnKey], stretch: Stretch, asked: ForRow
                    ) -> Optional[tuple[PremisePair, ...]]:  # fmt: skip
        """What it rests on that no run of the write on the row, from a day before the row was there to the fetch, was to
        set one of *columns*, by its own lines; None where one was, or that is not shown."""
        got = self.own_runs(site, stretch, asked)
        if got is None or isinstance(got, Open) or any(run.said is None or run.said.row is not False and not (
                columns.isdisjoint(column for column, _time in run.said.times)) for run in got[0]):  # fmt: skip
            return None
        return got[1]

    # --- its own lines ---

    def own_runs(self, site: SiteKey, stretch: Stretch, asked: ForRow
                 ) -> Union[tuple[list[OwnRun], tuple[PremisePair, ...]], Open, None]:  # fmt: skip
        """Every run of the write that its own line shows, on whatever row, from a day before the row was there to the
        fetch, with what that these are every one of the row's rests on; why they may not be; None where not every run
        of it prints one that names the row."""
        told = self._own_print(site, asked)
        if told is None:
            return None
        gaps, on = self._whole(told, stretch, asked)
        if gaps:
            return Open(gaps)
        runs, more = self.recorders.own_runs(told[0], asked.lines, asked.keys, asked.skew)
        return runs, (*on, *more)

    def _by_its_lines(self, site: SiteKey, stretch: Stretch, asked: ForRow
                      ) -> Union[tuple[PremisePair, ...], Open, Again, Other, None]:  # fmt: skip
        """What its own lines say of the write (module docstring); None where not every run of it prints one that names
        the row."""
        got = self.own_runs(site, stretch, asked)
        if got is None or isinstance(got, Open):
            return got
        runs, rests = got
        begins, skew = asked.begins, asked.skew
        value, row = printed_text(begins.row.value), begins.row.time
        before = (begins.rows[begins.n - 1].time if begins.n else stretch.born) - skew
        again, others = False, []
        for run in runs:
            said = run.said
            if said is None or said.row is None or said.row and (said.sets is None or said.sets and said.value is None):
                return Open((UNREAD_LINE,))
            if not said.row or not said.sets:
                continue
            if said.value != value:
                if run.by is None or run.by >= row - skew:
                    others.append(run)
            elif run.called:
                if run.at >= row - skew and (asked.maker is None or run.place not in asked.maker[0].places):
                    return Open((WENT_AND_CAME,))
            elif run.by is None or run.by >= before:
                if run.at <= row + skew and not self._past_the_maker(run, asked):
                    return Open((MAY_HAVE_BEGUN,))
                again = True
        if not all(run.rows == 0 for run in others):
            return Open((ANOTHER_VALUE,)) if again else Other(rests)
        return Again(rests) if again else rests

    def _by_its_def(self, site: SiteKey, stretch: Stretch, asked: ForRow
                    ) -> Union[tuple[PremisePair, ...], Open, Again, Other, None]:  # fmt: skip
        """The same by the line in which the write's def says what it changed, where the recorder prints nothing
        (ownrecord; design 3.15.149, B1); None where it says no such thing, or the maker of the stay's row is not known."""
        statement = self.pin.flow.statement_of(site.span)
        own = self.recorders.says_itself(statement)
        if own is None or asked.maker is None:
            return None
        landing = landing_of(self.pin, own.says)
        commits, rollbacks = self.pin.ends_of(own.one.target.def_)
        ends = (*(commits or ()), *(self.pin.may_end_of(own.one.target.def_) or ()))
        raised = if_raised(self.pin, statement, self.recorders.writes_at(statement), ends, rollbacks)
        if landing is None or raised is None:
            return None
        begins, skew, maker = asked.begins, asked.skew, asked.maker[0]
        assert maker.by is not None  # a run that says itself that it recorded is seen to its end
        since = begins.rows[begins.n - 1].time if begins.n else stretch.born - DAY
        span = since - skew, stretch.hi + skew
        gaps, on = Expected.of_print(own.says, landing[0], asked.covered, (
            *landing[1], *NO_OTHER_PROCESS, *EVERY_LINE, (ONE_RUN, CENSUS_ASSUMED), *raised)).left_none(span)  # fmt: skip
        _placed, unplaced = asked.lines.for_ran((), asked.whose)
        if gaps or any(span[0] <= one.at <= span[1] for one in unplaced):
            return Open(gaps or (UNPLACED_IN_SPAN,))
        runs, its = OwnRecords(self.pin).writes(own, asked.lines, asked.keys)
        value, again, others = printed_text(begins.row.value), False, False
        rests = [*on, *its, *asked.maker[1], *own.rests]
        for run in runs:
            if run.at < span[0] or run.rows == "0":
                continue
            if run.rows is None or run.old is None or run.new is None:
                return Open((UNREAD_LINE,))
            # each holds the row from its write to its commit, and prints its line between the two: so a line before the
            # maker's is of a write before the maker's, and one past the maker's end is of a write past its commit
            here, at = run.host == begins.row.host, (run.at, run.place)
            if here and run.place in maker.places:
                continue
            before = surely_before(at, (maker.after, maker.after_place if here else None), skew)
            after = surely_before((maker.by, maker.by_place if here else None), at, skew)
            if run.new == value:
                if run.recorded and not before:
                    return Open((WENT_AND_CAME,))
                if not run.recorded and not after:
                    return Open((MAY_HAVE_BEGUN,))
                again = again or after
            elif not run.recorded and not before:
                others = True
        if others:
            return Open((ANOTHER_VALUE,)) if again else Other(tuple(dict.fromkeys(rests)))
        return Again(tuple(dict.fromkeys(rests))) if again else tuple(dict.fromkeys(rests))

    @staticmethod
    def _past_the_maker(run: OwnRun, asked: ForRow) -> bool:
        """Whether *run* wrote after the stay's row was made (design 3.15.145): the maker printed its line past the
        recorder's call once the row was in the history, and the run printed its own, which stands before its write on
        every way, surely after that line, on the row's machine.  The maker's write holds the row until its commit, so
        the run's found V there.  That the two are of two transactions is one-run-a-connection's to say."""
        if asked.maker is None or run.host != asked.begins.row.host:
            return False
        by, _rests = asked.maker
        return by.by is not None and surely_before((by.by, by.by_place), (run.at, run.place), asked.skew)

    @staticmethod
    def _whole(told: OwnPrint, stretch: Stretch, asked: ForRow) -> tuple[tuple[str, ...], tuple[PremisePair, ...]]:
        """Why not every own line from a day before the row was there to the fetch is shown to be among those read, ()
        where each is; and what that rests on.  A line that holds the id and stands at no print may be one."""
        _call, print_, landing, rests = told
        span = _since(stretch), stretch.hi + asked.skew
        gaps, on = Expected.of_print(print_, landing, asked.covered, rests).left_none(span)
        _placed, unplaced = asked.lines.for_ran((), asked.whose)
        loose = (UNPLACED_IN_SPAN,) if any(span[0] <= one.at <= span[1] for one in unplaced) else ()
        return (*gaps, *loose), on

    def _own_print(self, site: SiteKey, asked: ForRow) -> Optional[OwnPrint]:
        """The call of the recorder that the write's def makes for it, the print that shows its binds before it on every
        way, that print's files, and what it rests on that every line of it, of a run on the row, holds the row's id: every
        text the run may execute asks its rows by the columns that alone name one, each equal to a bind, the asked id's
        among them.  None where not so."""
        statement = self.pin.flow.statement_of(site.span)
        call = next((one for one in self.recorders.recordings if one.statements == (statement,)), None)
        if call is None:
            return None
        rows = self.pin.asked_rows.of(site)
        if not rows.whole or not rows.unique or not set(asked.lines.identity) <= {column for column, _bind in rows.columns}:
            return None
        before = self.pin.path.must_show(statement).before
        for shown in self.pin.bind_prints.of(site):
            landing = landing_of(self.pin, shown.print) if shown.print in before else None
            if landing is not None:
                return call, shown.print, landing[0], (*rows.premises, *landing[1], *NO_OTHER_PROCESS, *EVERY_LINE)
        return None

    # --- a line of its runs is not there ---

    def no_line(self, site: SiteKey, stretch: Stretch, asked: ForRow) -> Union[Sequence[PremisePair], Open]:
        aim = self.aim_of(site)
        if isinstance(aim, NoAim):
            return Open((aim.why,))
        if not aim.telling:
            return Open((NO_LINE_TELLS,))
        span, first = span_of(stretch, asked.skew), _since(stretch)
        others: list[PremisePair] = []
        placed, unplaced = asked.lines.for_ran(aim.prints, self._whose(aim, asked, (first, span[1]), others))
        # a run that makes the row begins before it is there, and is looked for from a day before
        got = ran(span, since=Since(first, stretch.born), may_create=False, before=aim.before,
                  reached_by=aim.reached_by, placed=placed, unplaced=unplaced, free=stretch.free,
                  expected=[Expected.of(one, asked.covered) for one in aim.telling])  # fmt: skip
        if got.answer != NOT_SEEN:
            return Open(got.reasons or (got.answer,))
        return tuple(dict.fromkeys((*got.premises, *others)))

    @staticmethod
    def _whose(aim: Aim, asked: ForRow, span: tuple[datetime.datetime, datetime.datetime],
               others: list[PremisePair], past: Collection[SiteKey] = ()) -> Whose:  # fmt: skip
        """Whose row each line is for the write of *aim*: by the class of the value it prints, and where that finds no hole
        that holds the id, by the value the write takes its row by, at a print that tells of it (targetholds.row_taken).
        A line read as another row's within *span* is one that an absence is read past: what that rests on goes to
        *others*.  *past*: prints of its def beside those, which show that same value and tell of no absence."""
        holds = {print_: one.holds for one in aim.telling for print_ in (*one.sites, *past)}

        def whose(line: Held) -> tuple[str, Tie]:
            said = asked.whose(line)
            if said[0] != NOT_COVERED or len(line.sites) != 1:
                return said
            (site,) = line.sites
            if site not in holds:
                return said
            got = row_taken(line.record, line.placed, asked.lines.identity, asked.lines.laid, holds[site], taken=aim.taken_rests,
                            narrowed=line.removed, key_premises=asked.keys)  # fmt: skip
            if got is None:
                return said
            assert line.record.time is not None  # HeldLines holds no other
            if got[0] == OTHER_ROW and site not in past and span[0] <= line.record.time <= span[1]:
                others.extend(pairs_of(got[1]))
            return got

        return whose

    # --- each of its runs ended before the row before the stay's ---

    def _ended_before(self, site: SiteKey, stretch: Stretch, asked: ForRow) -> Optional[tuple[PremisePair, ...]]:
        """What it rests on that every run of the write on the row had committed before r1, the history's row before the
        stay's, was made (design 3.15.153); None where that is not shown.  The recorder copies the object's own row, so
        r1 says what it held then, and that is not V.

        Every run is seen by a line it prints before the write, all of which are read, from a day before the row was there;
        and each of these is followed in its file, before the next, by a line past the commit, which is surely older than
        r1.  That such a line is **there** is all that is asked of it: where none is, the run failed, or its line was not
        asked for, and nothing is said."""
        begins, aim, copies = asked.begins, self.aim_of(site), [one.copied_by for one in self.recorders.recordings]
        if not begins.n or isinstance(aim, NoAim) or not copies or None in copies or not self.recorders.one_recorder:
            return None
        before = begins.rows[begins.n - 1]
        first = next((one for one in aim.telling if one.side == BEFORE), None)
        if first is None or before.value is None or self.pin.path.in_a_loop(aim.statement):
            return None
        past = {one for one in aim.committed if names_the_row(self.pin.logs.records.get(one, ()), first.holds, None)}
        span = _since(stretch), stretch.hi + asked.skew
        gaps, on = Expected.of(first, asked.covered).left_none(span)
        rests = [*on, *begins.premises, *self.recorders.premises, *aim.committed_rests]
        whose = self._whose(aim, asked, span, rests, past)
        _placed, unplaced = asked.lines.for_ran(first.sites, whose)
        if gaps or any(span[0] <= one.at <= span[1] for one in unplaced):
            return None
        files: dict[tuple[str, str], list[tuple[int, bool, datetime.datetime]]] = {}
        for line in asked.lines.at(first.sites | past):
            row, tied = whose(line)
            starts = not line.sites.isdisjoint(first.sites)
            if row != THIS_ROW or len(line.sites) != 1:
                if starts and row != OTHER_ROW:
                    return None
                continue
            assert line.record.time is not None  # HeldLines holds no other
            rests += pairs_of(tied)
            files.setdefault((line.record.machine, line.record.file), []).append((line.record.offset, starts, line.record.time))
        for held in files.values():
            held.sort()
            for n, (_offset, starts, _time) in enumerate(held):
                _place, another, ended = held[n + 1] if n + 1 < len(held) else (0, True, before.time)
                if starts and (another or ended >= before.time - asked.skew):
                    return None
        return tuple(dict.fromkeys(rests))

    # --- each of its runs is recorded ---

    def _recorded(self, site: SiteKey, stretch: Stretch, asked: ForRow) -> Union[Sequence[PremisePair], Open, None]:
        """None where a run that changed the row does not surely come to the recorder's call for it next, or a row of the
        history may have been put there by another than the recorder."""
        statement = self.pin.flow.statement_of(site.span)
        said = next((said for one in self.recorders.recordings if one.statements == (statement,)
                     and (said := self._first_line(one, statement)) is not None), None)  # fmt: skip
        if said is None or not self.recorders.one_recorder:
            return None
        print_, landing, rests = said
        span = _since(stretch), stretch.hi + asked.skew
        gaps, on = Expected.of_print(print_, landing, asked.covered, rests).left_none(span)
        if gaps:
            return Open(gaps)
        _placed, unplaced = asked.lines.for_ran({print_}, asked.whose)
        held = self.recorders.own_passes(asked.lines, asked.keys)
        if held is None or any(span[0] <= one.at <= span[1] for one in unplaced):
            return Open((MAY_BE_ANOTHERS,))
        passes, its = held
        for host, found in passes.items():
            rows = [one for one in asked.begins.rows if one.host == host and one.time <= stretch.hi]
            if not each_left_a_row(rows, found, asked.skew, span_of(stretch, asked.skew)):
                return Open((A_PASS_WITH_NO_ROW,))
        return tuple(dict.fromkeys((*on, *its, *self.recorders.premises)))

    def _first_line(self, call: Recording, statement: StmtKey
                    ) -> Optional[tuple[SiteKey, Mapping[str, tuple[Any, ...]], tuple[PremisePair, ...]]]:  # fmt: skip
        """The recorder's first print, which names the row, its files, and what it rests on that every run of
        *statement* that changed the row prints it; None where that is not shown.  That the run comes to the call
        (PATH.after) is that the recorder runs: a call of a method by its name, on an object whose class has no hook for
        a name it lacks, handed a name that is bound."""
        if call.same_row is None:
            return None
        commits, rollbacks = self.pin.ends_of(call.target.def_)
        may_end = self.pin.may_end_of(call.target.def_)
        if may_end is None:  # as aims reads them: a def with no record of ends has none that is known
            return None
        ends = (*(commits or ()), *may_end)
        try:
            taken = PV.arms_where_changed(self.pin.flow, statement, one_row=True)
            if taken is None or not self.pin.path.after(statement, [call.target.statement], taken=taken, commits=ends,
                                                        rollbacks=rollbacks):  # fmt: skip
                return None
        except ViewError:  # arms no way takes together
            return None
        raised = if_raised(self.pin, statement, self.recorders.writes_at(statement), ends, rollbacks)
        if raised is None:
            return None
        for own in self.recorders.own_targets:
            if own.statement not in {one.at for one in call.inserts} or own.holds is None:
                continue
            for site in sorted(own.before, key=lambda one: (one.span.line, one.span.col)):
                landing = landing_of(self.pin, site)
                if landing is not None and names_the_row(self.pin.logs.records.get(site, ()), own.holds, None) \
                        and self.pin.path.comes_first(site):  # fmt: skip
                    return site, landing[0], (*call.same_row, *landing[1], *NO_OTHER_PROCESS, *EVERY_LINE, *raised)
        return None


def span_of(stretch: Stretch, skew: datetime.timedelta) -> tuple[datetime.datetime, datetime.datetime]:
    """*stretch* by a host's clock."""
    return stretch.lo - skew, stretch.hi + skew


def _since(stretch: Stretch) -> datetime.datetime:
    """From when a line of a run on the row is looked for: a day before the row was there, since it may stand before that."""
    return stretch.born - DAY
