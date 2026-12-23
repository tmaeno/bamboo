"""OWN TIME (design 3.15.142, draft 6): which statements of a def a line that shows the binds of its write says to have
run, by the time the def takes for itself.

``updateTask_JEDI`` takes the time once and stores it in the object it flushes, and beside a flag it stores the same name
as another column, on some ways only::

    timeNow = naive_utcnow()
    taskSpec.modificationTime = timeNow
    ...
        if statusInDB != taskSpec.status:
            taskSpec.stateChangeTime = timeNow
            statusUpdated = True

The write sets the columns that changed, and the line before it prints them.  A line that gives both columns one time, to
the microsecond, is of a run that passed the second store: its **mark**.

**What the code has to say** (:meth:`OwnTimes.of`), for a write S of a def and a store x of it that S flushes:

- x stores a name N as column c.  N is bound once, before x and S on every way, by a call that is handed nothing;
- no other statement of the corpus gives c such a value: every other store of it takes a constant, or what another object
  held.  That every store is known is the map's to say, with what it rests on;
- on every way from where N is bound to S the def stores a column m of the same object, each time N itself, or N less or
  more a constant, which is not N.

**What the line has to say** (:meth:`OwnTimes.taken`): it sets c and m to one time, with a fraction of a second.

A time from elsewhere may stand in the object, a row's, a copy's, an earlier run's; the two may even be equal there.  It
is older than the run, and that the time shown was taken in this very run is for its lines to say (stayed)."""

from __future__ import annotations

import datetime
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import DefKey, SiteKey, Span, StmtKey
from bamboo.codemap.core.view import CENSUS_HOLDS
from bamboo.codemap.sql.keys import ColumnKey
from bamboo.querier.place import PremisePair

if TYPE_CHECKING:
    from bamboo.querier.pinviews import PinViews


@dataclass(frozen=True)
class OwnTime:
    """*mark* stores the def's own time as *column*, which stands as *beside* on every way; *rests*: what it rests on that
    the stores are every one."""

    mark: StmtKey
    column: ColumnKey
    beside: ColumnKey
    rests: tuple[PremisePair, ...]


def shown_at(one: OwnTime, written: Mapping[ColumnKey, Any]) -> Optional[datetime.datetime]:
    """The time a line that sets the columns *written* shows the run to have taken; None where it shows none."""
    mine, other = written.get(one.column), written.get(one.beside)
    return mine if isinstance(mine, datetime.datetime) and mine.microsecond and mine == other else None


class OwnTimes:
    """See the module docstring; one per pin."""

    def __init__(self, pin: PinViews) -> None:
        self.pin = pin
        self._stores: Optional[dict[Any, list[Any]]] = None
        self._of: dict[SiteKey, tuple[OwnTime, ...]] = {}

    def of(self, run: SiteKey) -> tuple[OwnTime, ...]:
        """The marks of the write at *run*."""
        if run not in self._of:
            self._of[run] = tuple(self._read(run))
        return self._of[run]

    def _read(self, run: SiteKey) -> list[OwnTime]:
        flow = self.pin.flow
        write = flow.statement_of(run.span)
        def_ = flow.function_of(write)
        flushed = [one for one in self._stores_of(def_) if any(entry.statement.site == run for entry in one.persisted_by)]
        by_attribute: dict[Any, list[Any]] = {}
        for one in flushed:
            by_attribute.setdefault(one.attribute, []).append(one)
        found = []
        for attribute, (mark, *_more) in by_attribute.items():
            taken = self._own_name(mark)
            rests = self._only_store(attribute, mark) if taken is not None else None
            if taken is None or rests is None:
                continue
            for other, stores in by_attribute.items():
                if other != attribute and self._on_every_way(taken, stores, write):
                    (column,), (beside,) = self.pin.columns_of(attribute)[:1], self.pin.columns_of(other)[:1]
                    found.append(OwnTime(self._statement(mark), column, beside, rests))
        return found

    def _statement(self, one: Any) -> StmtKey:
        return self.pin.flow.statement_of(getattr(one.site, "span", one.site))

    def _stores_of(self, def_: Optional[DefKey]) -> list[Any]:
        """The stores of attributes in *def_*, by name too."""
        if self._stores is None:
            self._stores = {}
            for one in self.pin.writes.writes:
                if one.statement is None and one.attribute is not None:
                    self._stores.setdefault(one.scope, []).append(one)
        return self._stores.get(def_, []) if def_ is not None else []

    def _own_name(self, mark: Any) -> Optional[StmtKey]:
        """Where the name *mark* stores is bound: once, by a call that is handed nothing; None where not so.  That it is
        on every way to the write is said by the stores that read it there (:meth:`_on_every_way`)."""
        value = mark.value.value
        if mark.kind != "assign" or not isinstance(value, E.Name) or len(value.bindings) != 1:
            return None
        bound, given = value.bindings[0].stmt, self._bound_to(value)
        if not isinstance(given, E.Call) or given.args or given.keywords:
            return None
        return bound

    def _only_store(self, attribute: Any, mark: Any) -> Optional[tuple[PremisePair, ...]]:
        """What it rests on that no other store of the corpus gives *attribute* a time of its own; None where one may."""
        writers = self.pin.writes.writers_of(attribute)
        others = [one for one in writers.writes if one.statement is None and one.site != mark.site]
        if not writers.complete or not all(self._from_elsewhere(one.value.value) for one in others):
            return None
        return (*((key, CENSUS_HOLDS) for key in writers.premises), *writers.assumed)

    def _from_elsewhere(self, value: Any) -> bool:
        """Whether *value* is a constant, or what another object held: ``getattr`` of it, or a name bound to one."""
        said = self._bound_to(value) if isinstance(value, E.Name) and len(value.bindings) == 1 else value
        return isinstance(said, E.Constant) or isinstance(said, E.Call) and isinstance(said.func, E.Name) and (
            said.func.id == "getattr" and not said.func.bindings)  # fmt: skip

    def _bound_to(self, name: E.Name) -> Optional[Any]:
        """The expression whose value the one binding of *name* gives it; None where that is not one."""
        at = self.pin.flow.value_of(name.bindings[0])
        return self.pin.flow.expr_of(at) if isinstance(at, Span) else None

    def _on_every_way(self, taken: StmtKey, stores: Collection[Any], write: StmtKey) -> bool:
        """Whether on every way to *write* one of *stores* runs, each of which stores the name bound at *taken* or that
        name and a constant more or less, and one the name itself."""
        said = [_said_of(one.value.value, taken) for one in stores]
        return all(one is not None for one in said) and True in said and self.pin.flow.must_pass(
            [self._statement(one) for one in stores], to=write, region=self.pin.flow.function_of(write))  # fmt: skip


def _said_of(value: Any, taken: StmtKey) -> Optional[bool]:
    """Whether *value* is the name bound at *taken*, by that binding alone; False where it is that name and a constant
    more or less; None where it is neither."""
    if isinstance(value, E.Name):
        return True if [one.stmt for one in value.bindings] == [taken] else None
    if isinstance(value, E.BinOp) and _said_of(value.left, taken) and _constant_step(value.right):
        return False
    return None


def _constant_step(value: Any) -> bool:
    """Whether *value* is a ``timedelta`` of one number that is not zero."""
    name = value.func if isinstance(value, E.Call) else None
    if not (isinstance(name, E.Attribute) and name.attr == "timedelta" or isinstance(name, E.Name) and name.id == "timedelta"):
        return False
    given = [*value.args, *(one.value for one in value.keywords)]
    return len(given) == 1 and isinstance(given[0], E.Constant) and isinstance(given[0].value, (int, float)) and bool(
        given[0].value)  # fmt: skip
