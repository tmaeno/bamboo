"""ASIDE (design 3.15.142, C): which of a followed history's **excepted** writes are set aside for one question.

An excepted write (PinViews.excepted) is one whose history row may be missing, or say what the row does not hold.  While
one of them may have written the asked value since the row where the stretch begins, nothing read off the history's rows
stands (PinViews.record_holds).  So each is asked about by itself, over one :class:`Stretch`, and is *away* where it is
shown that no run of it that wrote the value committed there:

- it can write no such value, whatever run it is (*never*, WRITES' answer by the value);
- it puts back the value its row held, read in the same transaction under the row's lock (the map's write_backs): a run
  of it changes nothing;
- a line that every such run prints is not there: RAN's not-seen over the stretch, by what tells of the write
  (aims.Telling), on any side;
- the next thing it does is to call the history's recorder, whose first line names the row: every such line in the
  stretch has a history row of its own, so no run of it left none.  The rows are those of the stretch, and the lines
  those that a row of it may have, so no row is there to spare: a line whose own row lies outside stays without one.

The rest stay open, each with why.  A history is taken at its word for the question where none does."""

from __future__ import annotations

import datetime
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional, Union

from bamboo.codemap.core.keys import AttributeKey, SiteKey, StmtKey
from bamboo.codemap.core.view import ViewError
from bamboo.codemap.panda import view as PV
from bamboo.querier.aims import (
    EVERY_LINE,
    NO_OTHER_PROCESS,
    Aim,
    NoAim,
    landing_of,
)
from bamboo.querier.heldlines import Held, HeldLines, Whose
from bamboo.querier.laidrows import HistoryRow
from bamboo.querier.pinviews import PinViews
from bamboo.querier.ran import (
    NOT_SEEN,
    THIS_ROW,
    CoverageLike,
    Expected,
    FileAsked,
    PremisePair,
    Since,
    ran,
)
from bamboo.querier.stayed import Recorders, Recording
from bamboo.querier.targetholds import names_the_row

DAY = datetime.timedelta(days=1)
#: how long before its row the recorder's first line may stand, beside what the clocks may differ by
TO_ITS_ROW = datetime.timedelta(seconds=1)
#: why a write is not away
NO_LINE_TELLS = "no line of its runs tells"
A_START_WITH_NO_ROW = "a line of the recorder's has no history row"
MAY_BE_ANOTHERS = "a line that may be the recorder's on the row"


@dataclass(frozen=True)
class Stretch:
    """The time a question's excepted writes are asked about: from *lo*, the time of a history row whose maker is known,
    to *hi*, the fetch, both by the database's clock.  *free*: what it rests on that a run held the row at *lo* (ran's),
    None where no maker is known; *born*: the earliest the row is known to have been there."""

    lo: datetime.datetime
    hi: datetime.datetime
    free: Optional[tuple[PremisePair, ...]]
    born: datetime.datetime


@dataclass(frozen=True)
class ForRow:
    """What the asks brought for the row: its *lines*, *whose* row each is, the *coverage* of each file over them, the
    history's *rows*, and how far a host's clock may be from the database's (*skew*)."""

    lines: HeldLines
    whose: Whose
    coverage: Mapping[str, Sequence[CoverageLike]]
    rows: tuple[HistoryRow, ...]
    skew: datetime.timedelta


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


class Asides:
    """See the module docstring; one per attribute and pin.  *recorders*: the attribute's (stayed.Recorders), whose history
    is the one; *aim_of*: what to look for of the statement at a site (aims.aim)."""

    def __init__(self, pin: PinViews, attribute: AttributeKey, recorders: Recorders,
                 aim_of: Callable[[SiteKey], Union[Aim, NoAim]]) -> None:  # fmt: skip
        self.pin = pin
        self.recorders = recorders
        self.excepted = pin.excepted(recorders.history)
        self._aim_of = aim_of
        columns = set(pin.columns_of(attribute))
        self._backs = {site: one for (site, column), one in PV.write_backs_of(pin.fragment).items() if column in columns}

    def of(self, stretch: Stretch, asked: ForRow, never: Mapping[SiteKey, Sequence[PremisePair]]) -> Answer:
        """Each excepted write, away or open, over *stretch*.  *never*: the writes that can write no value asked about,
        each with what that rests on."""
        away: dict[SiteKey, tuple[PremisePair, ...]] = {}
        left: dict[SiteKey, tuple[str, ...]] = {}
        for site in sorted(self.excepted or (), key=lambda one: (one.span.module.path, one.span.line, one.span.col)):
            said = self._of(site, stretch, asked, never)
            if isinstance(said, Open):
                left[site] = said.why
            else:
                away[site] = tuple(dict.fromkeys(said))
        return Answer(away, left)

    def _of(self, site: SiteKey, stretch: Stretch, asked: ForRow, never: Mapping[SiteKey, Sequence[PremisePair]]
            ) -> Union[Sequence[PremisePair], Open]:  # fmt: skip
        if site in never:
            return never[site]
        if site in self._backs:
            return self._backs[site].premises
        absent = self._no_line(site, stretch, asked)
        if not isinstance(absent, Open):
            return absent
        recorded = self._recorded(site, stretch, asked)
        return absent if recorded is None else recorded

    # --- a line of its runs is not there ---

    def _no_line(self, site: SiteKey, stretch: Stretch, asked: ForRow) -> Union[Sequence[PremisePair], Open]:
        aim = self._aim_of(site)
        if isinstance(aim, NoAim):
            return Open((aim.why,))
        if not aim.telling:
            return Open((NO_LINE_TELLS,))
        placed, unplaced = asked.lines.for_ran(aim.prints, asked.whose)
        span, first = _span(stretch, asked.skew), min(stretch.born - DAY, stretch.lo - asked.skew)
        # a run that makes the row begins before it is there, and is looked for from a day before
        got = ran(span, since=Since(first, stretch.born), may_create=False, before=aim.before,
                  reached_by=aim.reached_by, placed=placed, unplaced=unplaced, free=stretch.free,
                  expected=[Expected.of(one, asked.coverage) for one in aim.telling])  # fmt: skip
        return got.premises if got.answer == NOT_SEEN else Open(got.reasons or (got.answer,))

    # --- each of its runs is recorded ---

    def _recorded(self, site: SiteKey, stretch: Stretch, asked: ForRow) -> Union[Sequence[PremisePair], Open, None]:
        """None where a run that changed the row does not surely come to the recorder's call for it next."""
        statement = self.pin.flow.statement_of(site.span)
        said = next((said for one in self.recorders.recordings if one.statements == (statement,)
                     and (said := self._first_line(one, statement)) is not None), None)  # fmt: skip
        if said is None:
            return None
        print_, landing, rests = said
        span = stretch.lo - asked.skew - TO_ITS_ROW, stretch.hi + asked.skew
        gaps, on = Expected({print_: {name: tuple(FileAsked(one.file, tuple(one.landing), asked.coverage.get(one.file))
                                                  for one in files) for name, files in landing.items()}},
                            rests).left_none(span)  # fmt: skip
        if gaps:
            return Open(gaps)
        starts = [one for one in asked.lines.at({print_}) if span[0] <= _time(one) <= span[1]]
        _placed, unplaced = asked.lines.for_ran({print_}, asked.whose)
        if any(span[0] <= one.at <= span[1] for one in unplaced) or any(
                asked.whose(one)[0] != THIS_ROW for one in starts):  # fmt: skip
            return Open((MAY_BE_ANOTHERS,))
        for host in {one.record.machine for one in starts}:
            rows = sorted(one.time for one in asked.rows if one.host == host and stretch.lo <= one.time <= stretch.hi)
            if not _paired(sorted(_time(one) for one in starts if one.record.machine == host), rows, asked.skew):
                return Open((A_START_WITH_NO_ROW,))
        return on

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
        try:
            taken = PV.arms_where_changed(self.pin.flow, statement, one_row=True)
            if taken is None or not self.pin.path.after(statement, [call.target.statement], taken=taken,
                                                        commits=(*(commits or ()), *may_end),
                                                        rollbacks=rollbacks):  # fmt: skip
                return None
        except ViewError:  # arms no way takes together
            return None
        for own in self.recorders.own_targets:
            if own.statement not in {one.at for one in call.inserts} or own.holds is None:
                continue
            for site in sorted(own.before, key=lambda one: (one.span.line, one.span.col)):
                landing = landing_of(self.pin, site)
                if landing is not None and names_the_row(self.pin.logs.records.get(site, ()), own.holds, None) \
                        and self.pin.path.comes_first(site):  # fmt: skip
                    return site, landing[0], (*call.same_row, *landing[1], *NO_OTHER_PROCESS, *EVERY_LINE)
        return None


def _span(stretch: Stretch, skew: datetime.timedelta) -> tuple[datetime.datetime, datetime.datetime]:
    return stretch.lo - skew, stretch.hi + skew


def _time(one: Held) -> datetime.datetime:
    assert one.record.time is not None  # HeldLines holds no other
    return one.record.time


def _paired(starts: Sequence[datetime.datetime], rows: Sequence[datetime.datetime], skew: datetime.timedelta) -> bool:
    """Whether each of *starts* has a row of its own, both in time order: no further from it than the clocks differ, and
    past it by what may lie between the two."""
    left = iter(rows)
    return all(any(start - skew <= row <= start + TO_ITS_ROW + skew for row in left) for start in starts)
