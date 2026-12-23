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

One with no print before it has an Aim all the same: that nothing can be looked for is RAN's to say."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Protocol, Union

from bamboo.codemap.core.keys import DefKey, SiteKey, StmtKey
from bamboo.codemap.core.view import FlowView
from bamboo.querier.driver import Statement
from bamboo.querier.path import Path, premises_of
from bamboo.querier.place import PremisePair

ELSEWHERE, NO_DEF = "it runs elsewhere", "it stands in no def"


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

    @property
    def prints(self) -> frozenset[SiteKey]:
        """Every print to look for."""
        return frozenset((*self.before, *self.reached_by, *self.committed))


@dataclass(frozen=True)
class NoAim:
    """The candidate at *site* has none, and *why*."""

    site: Any
    why: str


def aim(pin: PinLike, candidate: Statement) -> Union[Aim, NoAim]:
    """What to look for of *candidate* (module docstring)."""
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
    return Aim(candidate.site, statement, def_, tuple(path.must_show(statement).before), path.reached_by(statement),
               committed, premises_of(rests))  # fmt: skip

