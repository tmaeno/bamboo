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

A before-print **tells** (``Telling``, design 3.15.139) where a line of it that is not there says that no run of the
target passed for the row: its line is surely in a file, whichever of its names the logger had (the map's
LogFiles.surely_in), and surely names the row the target takes (targetholds.names_the_row).  For that the target takes
its rows by one value alone: every row an UPDATE or a DELETE changes has the identity equal to one bind, whatever else
the WHERE asks (ownwrite.takes_by), or an INSERT gives it one, and one name stands under that bind at every run
(targetholds.filled_by).  What such an absence rests on besides goes with it: that no process outside the services the
landing speaks of runs the target, by hand (rows-written-by-corpus) or as MCP (mcp-dated); that a line written is still
there, and that the machines asked are every one (two keys no contract lists yet, so that a claim on them is
withheld)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Collection, Mapping, Optional, Protocol, Union

from bamboo.codemap.core.keys import DefKey, SiteKey, StmtKey
from bamboo.codemap.core.view import CENSUS_ASSUMED, FlowView
from bamboo.codemap.sql.keys import ColumnKey
from bamboo.querier.driver import Statement
from bamboo.querier.ownwrite import takes_by
from bamboo.querier.path import Path, premises_of
from bamboo.querier.place import PremisePair
from bamboo.querier.targetholds import Filled, TargetHolds, filled_by, names_the_row

ELSEWHERE, NO_DEF = "it runs elsewhere", "it stands in no def"


#: a line written is still in its file, or in the one a rotation made of it; the machines asked are every one that runs
#: the services (design 3.15.139: no contract lists them yet)
LINES_KEPT, MACHINES_LISTED = "log-lines-not-lost", "log-machines-listed"
#: what every absence of a line of a print that tells rests on, beside the print's own naming and landing
NO_OTHER_PROCESS: tuple[PremisePair, ...] = (("rows-written-by-corpus", CENSUS_ASSUMED), ("mcp-dated", None))
EVERY_LINE: tuple[PremisePair, ...] = ((LINES_KEPT, CENSUS_ASSUMED), (MACHINES_LISTED, CENSUS_ASSUMED))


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


@dataclass(frozen=True)
class Telling:
    """A before-print at *site* that tells (module docstring): its *files* by the logger's name, one entry for each name
    it may have, whose *holds* says of a line that it names the target's row; and what an absence of such a line
    *rests* on beside each file's landing and what the asks searched."""

    site: SiteKey
    files: Mapping[str, tuple[Any, ...]]
    holds: TargetHolds
    rests: tuple[PremisePair, ...]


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
    #: those of *before* whose missing line says that no run of the statement passed for the row
    telling: tuple[Telling, ...] = ()

    @property
    def prints(self) -> frozenset[SiteKey]:
        """Every print to look for."""
        return frozenset((*self.before, *self.reached_by, *self.committed))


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
    return Aim(candidate.site, statement, def_, before, path.reached_by(statement), committed, premises_of(rests),
               tuple(_telling(pin, candidate, statement, before, identity)))  # fmt: skip


def _telling(pin: PinLike, candidate: Statement, statement: StmtKey, before: Collection[SiteKey],
             identity: Collection[ColumnKey]) -> list[Telling]:  # fmt: skip
    """Those of *before* that tell (module docstring)."""
    taken = _taken(pin, candidate, identity) if before and identity else None
    if taken is None:
        return []
    holds = TargetHolds(pin.flow, statement, taken.value, only=taken.only)
    found = []
    for site in before:
        answer = pin.files_of(site)
        files = answer.surely_in if answer is not None else None
        if files and names_the_row(pin.logs.records.get(site, ()), holds, None):
            by_file = {one.file: one for one in answer.files}
            of_name = {name: tuple(by_file[one] for one in each) for name, each in files.items()}
            rests = (*taken.rests, *answer.premises, *NO_OTHER_PROCESS, *EVERY_LINE)
            found.append(Telling(site, of_name, holds, rests))
    return found


def _taken(pin: PinLike, candidate: Statement, identity: Collection[ColumnKey]) -> Optional[Filled]:
    """The value *candidate* takes its rows by, whichever of its texts runs; None where one takes a row by more."""
    binds: list[tuple[tuple[PremisePair, ...], Any]] = []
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
    return filled_by(pin.flow, binds)

