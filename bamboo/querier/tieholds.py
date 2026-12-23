"""P-d2's condition (1), composed from the map's views (design 3.15.75; the querier's holds design d1 with R1233; spec
v0.45.17 11.3 class_of): whether every way of a placed hole's value ends at an identity column of the asked row's
table, with no stop -- the function DRIVER hands to place.tie() as ``holds``.

Two depths, no more (R1213, R1216, R1233):

- depth 0, at the hole: an ``x.a`` whose ``x`` class_of answers (annotation, self, construction, an annotated call's
  local) with the table's rows_of class itself;
- depth 1, through the callers: a hole ``x`` or ``x.a`` whose ``x`` ends, on every ORIGIN way and with no stop, at the
  maker def's own parameter p; the def's callers_of complete (after the held premises' drops, which the map's list
  names); every caller hands p by a written argument (``filled``), ``y.a`` for a hole ``x`` or ``y`` for a hole
  ``x.a``, whose ``y`` class_of answers with the rows_of class, the attribute on the same identity column.

At either depth the answer must name the rows_of class itself, a class name unique among the corpus's classes
(R1233 2; a subclass of it ties nothing, counted); the attribute must be the column by R0's own pairing
(laidrows.identity_column); and every read change on the attribute must be a none-as-NULL hook (spec v0.45.17: a
subclass or a non-plain binding of it, or an unread hook, ties nothing).  A held hole returns the premises it rests
on as (key, verdict) pairs (design 3.15.94): the class answers' (annotation-holds, self-is-its-class,
subclasses-in-corpus) as class_of gives them, verdict "assumed"; and at depth 1 the callers list's held premises at
verdict None.  Those are premise_facts keys (mcp-dated; a lift's bound premises), which the stated-fact path judges, so
no producer verdict is read for them (R1536 1).  With them go the closing rules by which a call of the def's name is no
caller (Callers.closed_by; path.premises_of).  Each key comes once, in order of first appearance; the same key with two
verdicts raises :class:`VerdictConflict` (place.py's), never a silent first-wins (R1536 2).  ORIGIN's ways carry no
premise of their own, and rest on none.  Depth 2 and more is not followed: a caller handing p by its own parameter is a
named no.
:meth:`TieHolds.explain` says why a hole is not held, for the measure; ``__call__`` is the HoldsFn place.tie() reads,
and gives Held's pairs as they are, which tie() unions into Tie.verdicts (design 3.15.96).

The map's views are handed in (DRIVER builds them on the case's pin): a ClassIndex, a FlowView (statement_of,
arguments_at, expr_of), the dump's Sites (callers_of), the querier's Origin (sources_of_name) and the TableRecords.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Protocol, Sequence

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.view import (
    CLASS_HOOK,
    CLASS_NONE_AS_NULL,
    ClassAnswer,
    NotAClass,
    ViewError,
)
from bamboo.querier.laidrows import TableRecordLike, identity_column
from bamboo.querier.origin import END_PARAMETER
from bamboo.querier.path import premises_of
from bamboo.querier.place import Placed, PremisePair, VerdictConflict

#: core.classes' ReadChange kind and form P-d2 ties through (the map's names, published through core.view, R1239)
HOOK, NONE_AS_NULL = CLASS_HOOK, CLASS_NONE_AS_NULL
#: arguments_at's how for an argument the call writes
FILLED = "filled"

NO_TABLE = "no table record with a rows_of class"
NOT_UNIQUE = "the rows_of class name is not unique in the corpus"
HOLE_FORM = "the hole's value is no x or x.a"
NOT_A_CLASS = "class_of: "
ANOTHER_CLASS = "the answer names another class"
NOT_THE_COLUMN = "the attribute is not this identity column"
READ_CHANGES = "a read change other than a none-as-NULL hook"
WAYS = "ORIGIN: the name does not end only at the maker def's parameter"
CALLERS_INCOMPLETE = "callers_of is not complete"
NO_CALLER = "the def has no caller"
ARGUMENT = "a caller's argument is not written as the form needs"
ARGUMENTS_UNREAD = "a caller's arguments could not be read"


#: A premise key with its verdict: "assumed" from class_of, None for a premise_facts key (judged by the facts).
Pair = PremisePair


@dataclass(frozen=True)
class Held:
    depth: int
    premises: tuple[Pair, ...]


@dataclass(frozen=True)
class NotHeld:
    """Why a hole does not hold the column: *depth* the last depth tried (None before any), *reason* one of the
    constants above, *detail* a free note for the measure (a class answer's reason, the other class's name)."""

    depth: int | None
    reason: str
    detail: str = ""


class ClassIndexLike(Protocol):
    """core/classes.py ClassIndex: of(name) and read_changes(answer, attr) (spec v0.45.17 11.3)."""

    def of(self, name: E.Name) -> ClassAnswer | NotAClass: ...

    def read_changes(self, answer: ClassAnswer, attr: str) -> Sequence[Any]: ...


class ViewLike(Protocol):
    """core/flowview.py FlowView: statement_of, arguments_at, expr_of."""

    def statement_of(self, span: Any) -> Any: ...

    def arguments_at(self, site: Any, def_: Any, via: str = ..., *, launched: bool = ...) -> Mapping[str, Any]: ...

    def expr_of(self, span: Any) -> Any: ...


class SitesLike(Protocol):
    """core/view.py Sites: callers_of(def) -> Callers(calls, complete, stops, premises)."""

    def callers_of(self, key: Any) -> Any: ...


class OriginLike(Protocol):
    """bamboo/querier/origin.py Origin.sources_of_name(name, at) -> Sources(ways, stops)."""

    def sources_of_name(self, name: str, at: Any) -> Any: ...


def hole_expr(placed: Placed, hole: Any) -> Any:
    """The value of the template's hole *hole* names (its region's top-level holes, counted from 0), or None."""
    template = placed.template
    region = (getattr(template, "prefix", ()) if hole.in_prefix else
              getattr(template, "suffix", ()) if getattr(hole, "in_suffix", False) else
              getattr(template, "parts", ()))
    holes = [part for part in region or () if isinstance(part, E.Hole)]
    return holes[hole.index].value if 0 <= hole.index < len(holes) else None


def _union(*groups: Iterable[Pair]) -> tuple[Pair, ...]:
    """Every (key, verdict) pair of *groups*, each key once, in order of first appearance (within a group too).  An
    equal pair again is skipped; the same key with another verdict raises :class:`VerdictConflict`."""
    out: dict[str, Optional[str]] = {}
    for group in groups:
        for key, verdict in group:
            if key not in out:
                out[key] = verdict
            elif out[key] != verdict:
                raise VerdictConflict(f"premise {key!r} handed as {out[key]!r} and as {verdict!r}")
    return tuple(out.items())


class TieHolds:
    """Condition (1) over the map's views (module docstring); one per case pin."""

    def __init__(self, classes: ClassIndexLike, view: ViewLike, sites: SitesLike, origin: OriginLike,
                 tables: Iterable[TableRecordLike], class_names: Mapping[str, int]) -> None:
        self.classes = classes
        self.view = view
        self.sites = sites
        self.origin = origin
        self.tables = {t.name.lower(): t for t in tables}
        #: corpus class name -> how many classes carry it (the index's DefRecords of kind class, by name)
        self.class_names = class_names

    def __call__(self, placed: Placed, hole: Any, column: Any, /) -> tuple[Pair, ...] | None:
        got = self.explain(placed, hole, column)
        return got.premises if isinstance(got, Held) else None

    def explain(self, placed: Placed, hole: Any, column: Any) -> Held | NotHeld:
        table = self.tables.get(str(column.table.name).lower())
        if table is None or not table.rows_of:
            return NotHeld(None, NO_TABLE)
        if self.class_names.get(table.rows_of, 0) != 1:
            return NotHeld(None, NOT_UNIQUE, table.rows_of)
        value = hole_expr(placed, hole)
        if isinstance(value, E.Attribute) and isinstance(value.value, E.Name):
            first = self.classes.of(value.value)
            if isinstance(first, ClassAnswer):
                return self._check(first, value.attr, table, column, 0, ())
            return self._depth1(placed, hole, value.value.id, value.attr, table, column, first)
        if isinstance(value, E.Name):
            return self._depth1(placed, hole, value.id, None, table, column, None)
        return NotHeld(None, HOLE_FORM, type(value).__name__)

    def _check(self, answer: ClassAnswer, attr: str, table: TableRecordLike, column: Any, depth: int,
               more: Iterable[Pair]) -> Held | NotHeld:
        named = answer.named.qualname
        if named != table.rows_of:
            return NotHeld(depth, ANOTHER_CLASS, named)
        found = identity_column(table, attr)
        if found is None or found.lower() != str(column.column).lower():
            return NotHeld(depth, NOT_THE_COLUMN, attr)
        changes = self.classes.read_changes(answer, attr)
        if any(change.kind != HOOK or change.form != NONE_AS_NULL for change in changes):
            return NotHeld(depth, READ_CHANGES, ", ".join(f"{c.kind}:{c.form}" for c in changes))
        return Held(depth, _union(answer.premises, more))

    def _maker_statement(self, placed: Placed, hole: Any) -> Any:
        """Where the hole's value is read: the Logger's maker call for a prefix hole, the print's site otherwise."""
        if hole.in_prefix:
            logger = placed.handed if isinstance(placed.print.key.logger, int) else placed.print.key.logger
            return self.view.statement_of(logger.span)
        return self.view.statement_of(placed.print.key.site.span)

    def _depth1(self, placed: Placed, hole: Any, name: str, attr: str | None, table: TableRecordLike, column: Any,
                first: NotAClass | None) -> Held | NotHeld:
        """Through the callers: *attr* None for a hole ``x`` (each caller hands ``y.a``), else the hole's attribute
        (each caller hands ``y``)."""
        got = self.origin.sources_of_name(name, self._maker_statement(placed, hole))
        ends = {(way.end.def_, way.end.parameter) for way in got.ways}
        if got.stops or not got.ways or len(ends) != 1 or any(way.end.kind != END_PARAMETER or way.through
                                                                 for way in got.ways):  # fmt: skip
            detail = (NOT_A_CLASS + first.reason) if first is not None else ""
            return NotHeld(1, WAYS, detail)
        ((def_, parameter),) = ends
        callers = self.sites.callers_of(def_)
        if not callers.complete:
            return NotHeld(1, CALLERS_INCOMPLETE, "; ".join(callers.stops))
        if not callers.calls:
            return NotHeld(1, NO_CALLER)
        premises: list[Pair] = []
        for caller in callers.calls:
            try:
                args = self.view.arguments_at(caller.site.site, def_, caller.via, launched=caller.launched)
            except ViewError as error:  # the view's own refusal: a named no, never a guess (any other error raises)
                return NotHeld(1, ARGUMENTS_UNREAD, type(error).__name__)
            arg = args.get(parameter)
            if arg is None or arg.how != FILLED or arg.expr is None:
                return NotHeld(1, ARGUMENT, getattr(arg, "how", "missing"))
            handed = self.view.expr_of(arg.expr)
            if attr is None:
                if not (isinstance(handed, E.Attribute) and isinstance(handed.value, E.Name)):
                    return NotHeld(1, ARGUMENT, type(handed).__name__)
                base, read = handed.value, handed.attr
            else:
                if not isinstance(handed, E.Name):
                    return NotHeld(1, ARGUMENT, type(handed).__name__)
                base, read = handed, attr
            answer = self.classes.of(base)
            if not isinstance(answer, ClassAnswer):
                return NotHeld(1, NOT_A_CLASS + answer.reason, answer.detail)
            checked = self._check(answer, read, table, column, 1, ())
            if isinstance(checked, NotHeld):
                return checked
            premises += list(checked.premises)
        # the callers list's held premises are premise_facts keys: verdict None, the stated-fact path judges them
        return Held(1, _union(premises, (*((key, None) for key in callers.premises), *premises_of(callers.closed_by))))
