"""Rule (i) of design 3.15.123 / 3.15.126: whether a hole of a placed line holds the very value a target takes the asked
row by.  A line is a pass on a row only where it does: a def may update one row and only read another, and print the id
of either, and a value of the row's class (tieholds.TieHolds) may be another object's.

The target is a call that records or a statement that writes; its value is the expression it takes the row's identity
by: what the call hands as the id (FlowView.arguments_at), or what fills the bind its key condition compares with the
identity column.  ``TargetHolds`` is place.tie()'s ``holds`` for that one target, so the tie says "this line names the
target's row", and place.tie compares the text with the asked row's id as it does for every tie.

A hole's value is the target's where both are the same name, or name and attribute, and the same bindings of the name
reach both, and none of them can run again between the two, within one turn of the innermost loop that holds both,
else the def (the next turn is another row's).

For ``x.a`` that is not all: something the def runs in between may store the attribute, or hand the object to code that
is not read.  That is not looked for here, so such a line never says more than that it may name the row, *sure* False.

Every other form, ``int(x)`` among them, holds nothing.  A hole of a mark is read where its Logger was made, any other
where its print stands.

``row_said`` is whose row a line is for the target (ran.Placement.row): this one's where every print it may come from
surely names it, and may be this one's where one of the target's own prints names it and either is not sure.

``row_taken`` says more of a line of one of the target's own prints (design 3.15.151, A): whether it is
of a run on this row or on another, by the value the target takes its row by, with what that value's being it rests on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Collection, Iterable, Mapping, Optional, Sequence

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import StmtKey
from bamboo.codemap.core.view import FlowView, ViewError
from bamboo.querier.logrecords import Record
from bamboo.querier.path import leads
from bamboo.querier.place import Placed, PremisePair, Tie, printed_text, tie
from bamboo.querier.ran import MAY_BE_THIS_ROW, OTHER_ROW, THIS_ROW
from bamboo.querier.tieholds import hole_expr

_LOOP_BODIES = frozenset({"for-body", "while-body"})


@dataclass(frozen=True)
class Value:
    """A name, or a name's attribute, with the bindings of the name that reach the read."""

    name: str
    attribute: Optional[str]
    bindings: frozenset[Any]


def value_of(expr: Any) -> Optional[Value]:
    """*expr* as a :class:`Value`; None for any other form, and for a name no binding reaches."""
    base, attribute = (expr.value, expr.attr) if isinstance(expr, E.Attribute) else (expr, None)
    if not isinstance(base, E.Name) or not base.bindings:
        return None
    return Value(base.id, attribute, frozenset(base.bindings))


@dataclass(frozen=True)
class Filled:
    """The one *value* that stands under the binds a target takes its row by, *only* where it is so whichever text runs
    and whatever ways lead there, and what that *rests* on."""

    value: Value
    only: bool
    rests: tuple[PremisePair, ...] = ()


def filled_by(view: FlowView, binds: Iterable[tuple[Sequence[PremisePair], Any]]) -> Optional[Filled]:
    """What fills *binds*, one for each text the target may run: with what taking the row by it rests on, the map's
    answer on what may stand there (PinViews.fills_of), None where there is none.  None where one is not known whole,
    is filled by no one name, or two texts take theirs by two.  A constant beside the name (a way that stores one over
    it) leaves the name, and *only* False."""
    values: set[Value] = set()
    only = True
    rests: list[PremisePair] = []
    for taken, got in binds:
        if got is None or not got.whole:
            return None
        read = [view.expr_of(one.value) for one in got.fills]
        named = {value for one in read if (value := value_of(one)) is not None}
        if not named or any(value_of(one) is None and not isinstance(one, E.Constant) for one in read):
            return None
        values |= named
        only = only and all(value_of(one) is not None for one in read)
        rests += [*taken, *got.premises]
    return Filled(next(iter(values)), only, tuple(dict.fromkeys(rests))) if len(values) == 1 else None


@dataclass(frozen=True)
class _Hole:
    """A hole of a template, by its region and its place there (core.texts' HoleKey, as :func:`hole_expr` reads it)."""

    in_prefix: bool
    in_suffix: bool
    index: int


def names_the_row(prints: Sequence[Any], holds: TargetHolds, column: Any) -> bool:
    """Whether every line of a log call names the row *holds*' target takes, surely: each of *prints*, the records of
    the call (one for each logger and template), has a hole that holds the target's value (design 3.15.139).  A value of
    the row's class is not enough: it may be another object's id, and a run on this row would be read as one on that."""
    return holds.sure and shows_the_value(prints, holds, column)


def shows_the_value(prints: Sequence[Any], holds: TargetHolds, column: Any) -> bool:
    """Whether every line of a log call shows the value *holds*' target takes its row by."""
    return bool(prints) and all(value_holes(one, holds, column) for one in prints)


def value_holes(print_: Any, holds: TargetHolds, column: Any) -> list[E.Hole]:
    """The holes in which every line of the record *print_* of a log call shows the value *holds*' target takes its row
    by.  Where that is an object's attribute, it is the row's while nothing stores another there."""
    # as a line of it would be placed, with nothing read off the line
    line = Placed(print_, None, {}, 0, "", template=print_.template)
    found = [one for one in _holes(line.template) if holds(line, one, column) is not None]
    return [_region(line.template, one)[one.index] for one in found]


@dataclass(frozen=True)
class Wanted:
    """Prints whose lines a reading wants together (design 3.15.143): of each, the values by which its lines show the
    row's id (*holds*), and the names of the binds that hold it where they show a statement's (*binds*).  *needed*:
    whether the reading is of no use without them.  *plain*: prints that name no row, wanted by their constant text.
    *texts*: of a print, more texts that a line wanted of it may hold in place of the row's id."""

    holds: Mapping[Any, tuple[TargetHolds, ...]]
    binds: Mapping[Any, tuple[str, ...]]
    needed: bool = True
    plain: frozenset[Any] = frozenset()
    texts: Mapping[Any, tuple[str, ...]] = field(default_factory=dict)


def _region(template: Any, hole: _Hole) -> list[E.Hole]:
    region = template.prefix if hole.in_prefix else template.suffix if hole.in_suffix else template.parts
    return [part for part in region or () if isinstance(part, E.Hole)]


def _holes(template: Any) -> list[_Hole]:
    regions = ((True, False, template.prefix), (False, False, template.parts), (False, True, template.suffix))
    return [_Hole(prefix, suffix, index) for prefix, suffix, region in regions
            for index in range(sum(isinstance(part, E.Hole) for part in region or ()))]  # fmt: skip


class TargetHolds:
    """place.tie()'s ``holds`` for one *target* statement and the *value* it takes the row by (module docstring).
    *only*: whether the target takes every row by that value; where it may take one by another, as by a constant that is
    stored over it on some way, a line that names the value may name a row it did not take."""

    def __init__(self, view: FlowView, target: StmtKey, value: Value, *, only: bool) -> None:
        self.view = view
        self.target = target
        self.value = value
        self.def_ = view.function_of(target)
        #: whether a line that names the value surely names the target's row (module docstring)
        self.sure = only and value.attribute is None

    def __call__(self, placed: Placed, hole: Any, column: Any, /) -> Optional[tuple[PremisePair, ...]]:
        if self.def_ is None or value_of(hole_expr(placed, hole)) != self.value:
            return None
        read = self._read_at(placed, hole)
        return () if read is not None and self._one_value(read) else None

    def same_at(self, stmt: StmtKey) -> bool:
        """Whether the value's name, read at *stmt* of the target's def by the same bindings, holds there what it holds
        at the target."""
        return self.view.function_of(stmt) == self.def_ and self._one_value(stmt)

    def _read_at(self, placed: Placed, hole: Any) -> Optional[StmtKey]:
        """The statement of the target's def that reads the hole's value; None where it is another def's."""
        key = placed.print.key
        site = (placed.handed if isinstance(key.logger, int) else key.logger) if hole.in_prefix else key.site
        try:
            read = self.view.statement_of(site.span)
            return read if self.view.function_of(read) == self.def_ else None
        except (AttributeError, ViewError):
            return None

    def _loops(self, stmt: StmtKey) -> list[StmtKey]:
        return [arm.key.stmt for arm in self.view.arms_of(stmt) if arm.kind in _LOOP_BODIES]

    def _one_value(self, read: StmtKey) -> bool:
        """No binding of the name can run between *read* and the target, whichever comes first, in one turn.  A loop that
        binds the name and holds one of the two alone binds it again on a way between them that no statement shows: past
        the loop the name holds its last turn's value, and inside it any turn's.  A name that ``:=`` or ``except .. as``
        binds is bound at no statement, and the flow says nothing of where one runs: it is not read.  Nor is a name that
        one of the two statements binds itself, ``tid = record(tid)``: it reads the name before it binds it."""
        if any(one.stmt in (read, self.target) or self.view.statement_of(one.stmt) != one.stmt
               for one in self.value.bindings):  # fmt: skip
            return False
        mine, its = self._loops(self.target), self._loops(read)
        shared = [loop for loop in mine if loop in its]
        turn = shared[-1] if shared else None
        if any((one.stmt in mine) != (one.stmt in its) for one in self.value.bindings):
            return False
        bound = [one.stmt for one in self.value.bindings if one.stmt != turn]
        return not any(leads(self.view, start, one, turn) and leads(self.view, one, to, turn)
                       for start, to in ((read, self.target), (self.target, read)) for one in bound)  # fmt: skip


def row_said(rec: Record, placements: Sequence[Placed], own: Collection[Any], identity: Sequence[Any], laid: Any,
             holds: TargetHolds, *, narrowed: Sequence[PremisePair],
             key_premises: Sequence[PremisePair]) -> tuple[str, Tie]:  # fmt: skip
    """Whose row *rec* is for the target of *holds*, with the tie that says so (its premises are the line's): THIS_ROW,
    MAY_BE_THIS_ROW, or why it is neither.  *own*: the print sites of the target's def looked for; *narrowed*: what
    dropping the other prints rests on (place.tie), handed by name so that no caller leaves it out unseen."""
    every = tie(rec, placements, identity, laid, holds, narrowed=narrowed, key_premises=key_premises)
    if every.tied:
        return THIS_ROW if holds.sure else MAY_BE_THIS_ROW, every
    for one in placements:
        if one.print.key.site in own:
            alone = tie(rec, [one], identity, laid, holds, narrowed=narrowed, key_premises=key_premises)
            if alone.tied:
                return MAY_BE_THIS_ROW, alone
    return str(every.why), every


@dataclass(frozen=True)
class _Read:
    """The text of the id that a line shows, in the place of a laid value (laidrows.Laid)."""

    value: Any


class _ReadRow:
    """The row that a line names, as :func:`place.tie` asks a laid one (laidrows.KeyValues)."""

    def __init__(self, id_: str) -> None:
        self._id = _Read(id_)

    def value(self, _column: Any) -> _Read:
        return self._id


def row_taken(rec: Record, placements: Sequence[Placed], identity: Sequence[Any], laid: Any, holds: TargetHolds, *,
              taken: Sequence[PremisePair], narrowed: Sequence[PremisePair],
              key_premises: Sequence[PremisePair]) -> Optional[tuple[str, Tie]]:  # fmt: skip
    """Whose row a line of one of the target's own prints is, by the value the target takes its row by: THIS_ROW or
    OTHER_ROW, with the tie that says so, which rests on *taken* besides (Filled.rests: that this value stands under the
    target's bind, and that the target takes its row by that bind).  None where it is neither for sure: the value is not
    the target's at every run or on every way (TargetHolds.sure), the row has more than one identity column, or not every
    placement shows the value, in one same text.

    Another row's is a whole number that is not this one's.  A text of another form is not read, nor one that holds this
    row's id as a part of it, nor a line that was cut: its number may go on past the cut."""
    if not holds.sure or len(identity) != 1 or not placements:
        return None
    (column,) = identity

    def held(placed: Placed, hole: Any, asked: Any, /) -> Optional[tuple[PremisePair, ...]]:
        return None if holds(placed, hole, asked) is None else tuple(taken)

    shown = {text for one in placements for hole, text in one.captures.items()
             if hole in one.sole and holds(one, hole, column) is not None}  # fmt: skip
    got = laid.value(column)
    mine = None if got is None else printed_text(got.value)
    if len(shown) != 1 or mine is None:
        return None
    (text,) = shown
    row: Any = laid
    if text != mine:
        whole = text.isascii() and text.isdigit() and not text.startswith("0")  # as an int's text is
        if rec.cut or mine in text or not isinstance(got.value, int) or not whole:
            return None
        row = _ReadRow(text)
    said = tie(rec, placements, identity, row, held, narrowed=narrowed, key_premises=key_premises)
    return (THIS_ROW if text == mine else OTHER_ROW, said) if said.tied else None
