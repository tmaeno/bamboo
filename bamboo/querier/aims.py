"""What to look for of a candidate statement (design 3.15.131, (b)): the prints of its def that say whether a run of it
came, reached the statement and committed, by the views of the pin.

An ``Aim`` holds the statement where it runs, and of its def the prints every way to it passes (PATH.must_show), those
no run prints without it completing (PATH.reached_by), and those after a commit of the same run (PATH.committed_by, the
commits by the map's transactions record, none of them past a rollback or a call that may end the transaction), with
what these rest on.  A def with no such record gives no committed print: a run seen there may have been rolled back.

A candidate gives none where the statement does not run where it stands:

- ``ELSEWHERE``: one of its texts is put aside to run later, or the map says where its run is.  Its prints say that it
  was put aside, and nothing of its run.
- ``NO_DEF``: it stands in no def, so no way leads to it.

One with no print before it has an Aim all the same: that nothing can be looked for is RAN's to say.

A print **tells** (``Telling``, design 3.15.139) where a line of it that is not there says that no run of the target
passed for the row: its line is surely in a file, whichever of its names the logger had (the map's
LogFiles.surely_in), and surely names the row the target takes (targetholds.names_the_row).  It stands on one *side* of
the target (design 3.15.142):

- ``BEFORE``: every way to the target passes it.  A run may have printed it long before it wrote.
- ``LOCKED``: the same, and past a statement by which the run holds the row to its end (a SELECT .. FOR UPDATE that
  takes it by the very value the target does, and skips no locked row; PATH.past_lock), with no other SQL from there to
  the target.
- ``AFTER``: every way a run takes from the target where it changed the row passes it, or one of several, before its
  write can stand (PATH.after, along the map's arms_where_changed).

A line of the last two comes after the run holds the row, so after the commit of every run that held it before; and
where the run itself changed the row more than once, after all it did to it before the target.  For that the target
takes its rows by one value alone: every row an UPDATE or a DELETE changes has the identity equal to one bind, whatever
else the WHERE asks (ownwrite.takes_by), or an INSERT gives it one, and one name stands under that bind at every run
(targetholds.filled_by).  What such an absence rests on besides goes with it: that no process outside the services the
landing speaks of runs the target, by hand (rows-written-by-corpus) or as MCP (mcp-dated); that a line written is still
there, and that the machines asked are every one (assumed.LINES_KEPT and MACHINES_LISTED, which the contract lists from
a day on).  On the last two sides also that no other run uses the run's connection meanwhile (ONE_RUN).  On the side
``AFTER``, where a run in which the target itself raised may go on to a commit, that such a statement did nothing
(RAISED_DID_NOTHING): it passed no print.  Where those words do not speak of the target, no print tells there."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import (
    Any,
    Collection,
    Iterable,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Union,
)

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import DefKey, SiteKey, StmtKey
from bamboo.codemap.core.view import CENSUS_ASSUMED, FlowView, ViewError
from bamboo.codemap.panda.view import arms_where_changed
from bamboo.codemap.sql.keys import ColumnKey, TableKey
from bamboo.querier.assumed import (
    LINES_KEPT,
    MACHINES_LISTED,
    ONE_RUN,
    RAISED_DID_NOTHING,
    RAISED_TABLES,
)
from bamboo.querier.driver import Statement
from bamboo.querier.ownwrite import takes_by
from bamboo.querier.path import Path, premises_of
from bamboo.querier.place import PremisePair
from bamboo.querier.ran import AFTER, BEFORE, LOCKED
from bamboo.querier.targetholds import Filled, TargetHolds, filled_by, names_the_row

ELSEWHERE, NO_DEF = "it runs elsewhere", "it stands in no def"
#: a lock that passes over a row another run holds is none
_SKIPS = re.compile(r"\bskip\s+locked\b", re.IGNORECASE)


#: what every absence of a line of a print that tells rests on, beside the print's own naming and landing
NO_OTHER_PROCESS: tuple[PremisePair, ...] = (("rows-written-by-corpus", CENSUS_ASSUMED), ("mcp-dated", None))
EVERY_LINE: tuple[PremisePair, ...] = ((LINES_KEPT, CENSUS_ASSUMED), (MACHINES_LISTED, CENSUS_ASSUMED))
#: that a run whose write raised left no change: PATH.after says nothing of it (Path.may_stand_raised); and that an
#: execute does no more than hand its statement to the database, so that nothing of the corpus raises after it
RAISED: tuple[PremisePair, ...] = ((RAISED_DID_NOTHING, CENSUS_ASSUMED), *premises_of(("runner_runs_only_sql",)))


class PinLike(Protocol):
    """pinviews.PinViews, as far as it is read here."""

    @property
    def flow(self) -> FlowView: ...
    @property
    def path(self) -> Path: ...
    @property
    def writes(self) -> Any: ...
    def ends_of(self, def_: DefKey) -> tuple[Optional[list[Any]], list[Any]]: ...
    def may_end_of(self, def_: DefKey) -> Optional[list[Any]]: ...
    def whole_where(self, statement: Any) -> Optional[tuple[tuple[str, str], ...]]: ...
    @property
    def fills_of(self) -> Any: ...
    @property
    def files_of(self) -> Any: ...
    @property
    def logs(self) -> Any: ...
    @property
    def bind_prints(self) -> Any: ...
    @property
    def tables(self) -> Sequence[Any]: ...


@dataclass(frozen=True)
class Telling:
    """What tells on one *side* of the target (module docstring): one print, or several of which each run passes one,
    each with its files by the logger's name, one entry for each name it may have (*files*); whose *holds* says of a
    line that it names the target's row; and what an absence of all their lines *rests* on beside each file's landing
    and what the asks searched."""

    files: Mapping[SiteKey, Mapping[str, tuple[Any, ...]]]
    holds: TargetHolds
    rests: tuple[PremisePair, ...]
    side: str = BEFORE

    @property
    def sites(self) -> frozenset[SiteKey]:
        return frozenset(self.files)


@dataclass(frozen=True)
class Aim:
    """What to look for of the candidate at *site* (module docstring)."""

    site: Any
    statement: StmtKey
    def_: DefKey
    before: tuple[SiteKey, ...]
    reached_by: tuple[SiteKey, ...]
    committed: tuple[SiteKey, ...]
    #: what a line at one of *committed* rests on, to show that the statement's write stood (PATH.committed_by)
    committed_rests: tuple[PremisePair, ...] = ()
    #: the prints whose missing lines say that no run of the statement passed for the row, or none that changed it
    telling: tuple[Telling, ...] = ()
    #: the binds that the statement takes its row by, one for each of its texts, whatever else a text asks
    binds: tuple[str, ...] = ()
    #: what it rests on that the statement takes its row by the value that the *telling* prints' holds look for
    taken_rests: tuple[PremisePair, ...] = ()

    @property
    def prints(self) -> frozenset[SiteKey]:
        """Every print to look for."""
        return frozenset((*self.before, *self.reached_by, *self.committed, *(
            site for one in self.telling for site in one.sites)))  # fmt: skip


@dataclass(frozen=True)
class NoAim:
    """The candidate at *site* has none, and *why*."""

    site: Any
    why: str


def aim(pin: PinLike, candidate: Statement, identity: Collection[ColumnKey] = ()) -> Union[Aim, NoAim]:
    """What to look for of *candidate* (module docstring); *identity*: the columns that alone name the asked row, one of
    each table that keeps it.  None given, no print tells."""
    for write in candidate.writes:
        text = pin.writes.statements[write.statement]
        if write.runs_at is not None or text.deferred is not None or text.queued is not None:
            return NoAim(candidate.site, ELSEWHERE)
    statement = pin.flow.statement_of(getattr(candidate.site, "span", candidate.site))
    def_ = pin.flow.function_of(statement)
    if def_ is None:
        return NoAim(candidate.site, NO_DEF)
    commits, rollbacks = pin.ends_of(def_)
    may_end = pin.may_end_of(def_)
    path = pin.path
    committed, rests = path.committed_by(statement, commits or (),
                                         None if may_end is None else (*rollbacks, *may_end))  # fmt: skip
    before = tuple(path.must_show(statement).before)
    ends = _Ends(tuple(commits or ()), tuple(rollbacks), None if may_end is None else tuple(may_end))
    taken = _taken(pin, candidate, identity) if identity else None
    return Aim(candidate.site, statement, def_, before, path.reached_by(statement), committed, premises_of(rests),
               () if taken is None else tuple(_telling(pin, candidate, statement, def_, before, identity, ends, taken[0])),
               *(((), ()) if taken is None else (taken[1], taken[0].rests)))  # fmt: skip


@dataclass(frozen=True)
class _Ends:
    """A def's own commits and rollbacks, and its statements with a call that may end the transaction below it, None
    where they are not known."""

    commits: tuple[StmtKey, ...]
    rollbacks: tuple[StmtKey, ...]
    may_end: Optional[tuple[StmtKey, ...]]


def _telling(pin: PinLike, candidate: Statement, statement: StmtKey, def_: DefKey, before: Collection[SiteKey],
             identity: Collection[ColumnKey], ends: _Ends, taken: Filled) -> list[Telling]:  # fmt: skip
    """What tells of *statement*, which takes its row by the value *taken*, on each side (module docstring)."""
    holds = TargetHolds(pin.flow, statement, taken.value, only=taken.only)
    # a print of the target's own binds shows the row it takes, whatever fills them: each of its texts takes it by one
    own = {one.print for one in pin.bind_prints.of(candidate.site) if one.text is not None}
    named = {site: landing for site in dict.fromkeys((*before, *pin.path.stand_in.prints_of(def_)))
             if (landing := landing_of(pin, site)) is not None
             and (site in own or names_the_row(pin.logs.records.get(site, ()), holds, None))}  # fmt: skip

    def telling(side: str, *sites: SiteKey, rests: Sequence[PremisePair] = ()) -> Telling:
        landing = (pair for site in sites for pair in named[site][1])
        every = dict.fromkeys((*taken.rests, *rests, *landing, *NO_OTHER_PROCESS, *EVERY_LINE))
        return Telling({site: named[site][0] for site in sites}, holds, tuple(every), side)

    found = [telling(BEFORE, site) for site in before if site in named]
    if ends.may_end is None:
        return found
    at = {site: pin.flow.statement_of(site.span) for site in named}
    if locks := _locks(pin, def_, holds, identity):
        every_end = (*ends.commits, *ends.rollbacks, *ends.may_end)
        runs, runners = sql_of(pin, def_)
        for site in (one for one in before if one in named):
            quiet = pin.path.past_lock(statement, at[site], locks, every_end, runs, runners)
            found += [telling(LOCKED, site, rests=(*premises_of(quiet), (ONE_RUN, CENSUS_ASSUMED)))] if quiet is not None else []
    past = _past(pin, statement, at, ends, _one_row(pin, candidate))
    if not past:
        return found
    raised = if_raised(pin, statement, candidate.writes, (*ends.commits, *ends.may_end), ends.rollbacks)
    return found if raised is None else [*found, telling(AFTER, *past, rests=((ONE_RUN, CENSUS_ASSUMED), *raised))]


def if_raised(pin: PinLike, statement: StmtKey, writes: Iterable[Any], commits: Collection[StmtKey],
              rollbacks: Collection[StmtKey]) -> Optional[tuple[PremisePair, ...]]:  # fmt: skip
    """What PATH.after's word on *statement* rests on for a run in which it raised itself (design 3.15.147): nothing where
    its change is rolled back then; else that it did nothing, where its *writes* are what that speaks of, those of an
    ``execute`` on the tables named there; None for any other, of which nothing is said."""
    if not pin.path.may_stand_raised(statement, commits, rollbacks):
        return ()
    runs = {(one.site, one.table) for one in writes if one.statement is not None}
    covered = all(_is_execute(pin, site) and table is not None and table.name in RAISED_TABLES for site, table in runs)
    return RAISED if runs and covered else None


def _is_execute(pin: PinLike, site: Any) -> bool:
    call = pin.flow.expr_of(getattr(site, "span", site))
    return isinstance(call, E.Call) and isinstance(call.func, E.Attribute) and call.func.attr == "execute"


Landing = tuple[Mapping[str, tuple[Any, ...]], tuple[PremisePair, ...]]


def landing_of(pin: PinLike, site: SiteKey) -> Optional[Landing]:
    """The files the line of the print at *site* is surely in, by each name its logger may have, and what that rests on;
    None where one name's is not known."""
    answer = pin.files_of(site)
    files = answer.surely_in if answer is not None else None
    if not files:
        return None
    by_file = {one.file: one for one in answer.files}
    return {name: tuple(by_file[one] for one in each) for name, each in files.items()}, tuple(answer.premises)


def _one_row(pin: PinLike, candidate: Statement) -> bool:
    """Whether *candidate*, which takes its rows by a column that alone names the asked object (:func:`_taken`), changes one
    row at most, whichever of its texts runs: where that column is the whole identity of each table it writes.  A table
    with none by its DDL, an archive's, may hold the object in several rows."""
    keyed = {TableKey(table.name.lower()) for table in pin.tables if table.identity}
    return all(write.table in keyed for write in candidate.writes)


def _past(pin: PinLike, statement: StmtKey, at: Mapping[SiteKey, StmtKey], ends: _Ends, one_row: bool
          ) -> tuple[SiteKey, ...]:  # fmt: skip
    """The prints that tell together after *statement*, none of them more than it takes; () where not even all do.
    *one_row*: whether the target changes one row at most (:func:`_one_row`), so that a count of rows that is not one is
    none."""
    assert ends.may_end is not None
    commits = (*ends.commits, *ends.may_end)

    def shown(sites: Collection[SiteKey]) -> bool:
        try:
            taken = arms_where_changed(pin.flow, statement, one_row=one_row)
            return taken is not None and pin.path.after(
                statement, [at[site] for site in sites], commits=commits, rollbacks=ends.rollbacks, taken=taken)
        except ViewError:  # arms no way takes together, or a statement that runs no SQL by itself
            return False

    left = sorted(at, key=lambda site: (site.span.line, site.span.col))
    if not shown(left):
        return ()
    for site in reversed(tuple(left)):  # the first stays where one of several is enough
        rest = [one for one in left if one != site]
        left = rest if shown(rest) else left
    return tuple(left)


def sql_of(pin: PinLike, def_: DefKey) -> tuple[list[StmtKey], set[DefKey]]:
    """The statements of *def_* that run SQL, and every def with one that does."""
    own: list[StmtKey] = []
    runners: set[DefKey] = set()
    for at in dict.fromkeys(pin.flow.statement_of(key.site.span) for key in pin.writes.statements):
        scope = pin.flow.function_of(at)
        if scope is not None:
            runners.add(scope)
        if scope == def_:
            own.append(at)
    return own, runners


def _locks(pin: PinLike, def_: DefKey, holds: TargetHolds, identity: Collection[ColumnKey]) -> list[StmtKey]:
    """The statements of *def_* by which a run holds the very row the target of *holds* takes: every text each may run
    is
    a SELECT .. FOR UPDATE by the identity, under whose bind stands the target's own value, and skips no locked row."""
    texts: dict[StmtKey, list[Any]] = {}
    for key, text in pin.writes.statements.items():
        at = pin.flow.statement_of(key.site.span)
        if pin.flow.function_of(at) == def_:
            texts.setdefault(at, []).append(text)
    found = []
    for at, held in texts.items():
        binds: list[tuple[Sequence[PremisePair], Any]] = []
        for text in held:
            picked = takes_by(text, identity, pin.whole_where) if text.for_update else None
            if picked is None or _SKIPS.search(text.text) or text.deferred is not None or text.queued is not None:
                break
            binds.append((picked.rests, pin.fills_of(text, picked.bind)))
        else:
            got = filled_by(pin.flow, binds)
            if got is not None and got.only and got.value == holds.value and all(
                    holds.same_at(pin.flow.statement_of(one.value)) for _rests, fills in binds for one in fills.fills):
                found.append(at)
    return found


def _taken(pin: PinLike, candidate: Statement, identity: Collection[ColumnKey]
           ) -> Optional[tuple[Filled, tuple[str, ...]]]:  # fmt: skip
    """The value *candidate* takes its rows by, whichever of its texts runs, and the binds it stands under; None where one
    takes a row by more."""
    binds: list[tuple[tuple[PremisePair, ...], Any]] = []
    names: list[str] = []
    for key in dict.fromkeys(write.statement for write in candidate.writes):
        text = pin.writes.statements[key]
        bind: Optional[str] = None
        rests: tuple[PremisePair, ...] = ()
        if text.op == "insert":
            given = {write.value.bind for write in pin.writes.writes if write.statement == key
                     and any(column in identity for column in write.columns)}  # fmt: skip
            bind = next(iter(given)) if len(given) == 1 else None
        elif (picked := takes_by(text, identity, pin.whole_where)) is not None:
            bind, rests = picked.bind, picked.rests
        if bind is None:
            return None
        try:
            binds.append((rests, pin.fills_of(text, bind)))
        except ValueError:  # a bind the text has only in a repeated part, or not at all (BindFills.of)
            return None
        names.append(bind)
    filled = filled_by(pin.flow, binds)
    return None if filled is None else (filled, tuple(dict.fromkeys(names)))

