"""The lines that may have put the value the row shows, narrowed by the code's own conditions held against the row.

A test is told from the row where all it reads is there, and from what its arms put into other columns: an arm that puts
what the row does not show was not taken.  What cannot be told leaves the line in, and so does a value of today: that
only marks it.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from typing import Any, NamedTuple, Optional

from .between import between, makes_things
from .calls import DefKey
from .line import NO_THING, Line
from .place import Place
from .rows import Rows
from .source import ancestors, block, def_of, parent, targets

#: How far up the calls of a def are looked at.
DEEP = 3


class Left(NamedTuple):
    place: Place
    line: Optional[
        Line
    ]  #: None where the line puts the column in a way that is not read
    statement: Any


class Out(NamedTuple):
    place: Place
    why: str


class Narrowed(NamedTuple):
    left: list[Left]
    out: list[Out]
    against_today: dict[
        tuple[str, int], str
    ]  #: of the lines left, those that do not fit what is today's, and why


def narrow(
    rows: Rows, column: str, places: Sequence[Place], writer: Optional[DefKey]
) -> Narrowed:
    left, out = _narrow(rows, column, places, writer)
    rows.today = True
    try:
        _, against = _narrow(rows, column, [one.place for one in left], writer)
    finally:
        rows.today = False
    return Narrowed(left, out, {one.place.at: one.why for one in against})


def _narrow(
    rows: Rows, column: str, places: Sequence[Place], writer: Optional[DefKey]
) -> tuple[list[Left], list[Out]]:
    kept: list[Left] = []
    out: list[Out] = []
    for place in places:
        one = look(rows, column, place, writer)
        why = _not_come_to(one) if one.line else None
        if why:
            out.append(Out(place, why))
        else:
            kept.append(one)
    left = []
    for one in kept:
        why = _put_over(one, kept, column) or _another_constant(one, kept, rows, column)
        if why:
            out.append(Out(one.place, why))
        else:
            left.append(one)
    return left, out


def look(rows: Rows, column: str, place: Place, writer: Optional[DefKey]) -> Left:
    """The place with what can be told at its line."""
    statement = rows.pin.statement(place.path, place.line)
    into = [
        t
        for t in targets(statement)
        if isinstance(t, ast.Attribute) and t.attr.lower() == column
    ]
    k = rows.pin.calls.at(place.path, place.line)
    if not into or k is None:
        return Left(place, None, None)
    thing = ast.unparse(into[0].value)
    may_come = between(rows.pin, k, writer, place.entity, thing) if writer else None
    return Left(
        place, Line(rows, place.path, place.line, thing, may_come, writer), statement
    )


def _on_today(line: Line) -> str:
    return " on values of today" if line.on_today else ""


def _not_come_to(one: Left) -> Optional[str]:
    """Why the line did not run, as the tests round it and the arms it stands in are told by the row."""
    line: Any = one.line
    makes = makes_things(line.pin, line.k)
    for q, held, _, n in ancestors(one.statement, line.d):
        line.on_today = False
        if isinstance(q, ast.If) and n is not q.test:
            told = line.told(q.test, q.lineno)
            if told is not None and told != (held == "body"):
                return f"line {q.lineno} ({ast.unparse(q.test)[:60]}) is {told}{_on_today(line)}"
            line.on_today = False
        here = block(q, held)
        if (
            here is not None
            and isinstance(n, ast.stmt)
            and makes
            and line.did_not_run(here, n)
        ):
            return f"{line.why}{_on_today(line)}"
    return _not_called(line.rows, line.k)


def _not_called(
    rows: Rows, k: DefKey, deep: int = 0, seen: tuple[DefKey, ...] = ()
) -> Optional[str]:
    """Why no call of this def can have been come to, as the tests round each call are told by the row; None where one may
    have."""
    callers = rows.pin.calls.callers.get(k, [])
    if not callers or deep > DEEP:
        return None
    first = None
    for by, at in callers:
        if by == k or by in seen:
            continue
        statement = rows.pin.statement(by.path, at)
        d = def_of(statement)
        if d is None:
            return None
        why = _call_not_come_to(rows, k, by, at, statement, d) or _not_called(
            rows, by, deep + 1, (*seen, k)
        )
        if not why:
            return None
        first = first or why
    return first


def _call_not_come_to(
    rows: Rows, k: DefKey, by: DefKey, at: int, statement: Any, d: Any
) -> Optional[str]:
    line = Line(rows, by.path, at, NO_THING, frozenset())
    for q, held, _, n in ancestors(statement, d):
        if isinstance(q, ast.If) and n is not q.test:
            line.on_today = False
            told = line.told(q.test, q.lineno)
            if told is not None and told != (held == "body"):
                test = ast.unparse(q.test)[:60]
                needs = f"{k.last} is only called where line {q.lineno} ({test}) is {held == 'body'}"
                return f"{needs} (told{_on_today(line)})" if line.on_today else needs
    return None


def hangs_on_itself(statement: Any, column: str) -> bool:
    """A line that hangs on what the column held: it goes with the one before."""
    return isinstance(statement, ast.AugAssign) or any(
        isinstance(z, ast.Attribute)
        and isinstance(z.ctx, ast.Load)
        and z.attr.lower() == column
        for z in ast.walk(statement.value)
    )


def _later(one: Left, kept: Sequence[Left]) -> list[Left]:
    return [
        other
        for other in kept
        if one.line
        and other.line
        and other.line.d is one.line.d
        and other.statement.lineno > one.statement.lineno
    ]


def _put_over(one: Left, kept: Sequence[Left], column: str) -> Optional[str]:
    """A line that surely runs after another, and does not hang on it, puts over it."""
    for other in _later(one, kept):
        line: Any = other.line
        if line.thing == one.line.thing and not hangs_on_itself(other.statement, column):  # type: ignore[union-attr]
            if _surely_after(line, other.statement, one.statement):
                return f"line {other.place.line} puts over it"
    return None


def _another_constant(
    one: Left, kept: Sequence[Left], rows: Rows, column: str
) -> Optional[str]:
    constant = one.place.constant
    if (
        not one.line
        or not constant
        or constant[0] != "="
        or rows.fits(column, constant[1])
    ):
        return None
    if any(hangs_on_itself(other.statement, column) for other in _later(one, kept)):
        return None
    return f"puts {constant[1]!r}"


#: What the thing may outlive the end of.
_MAY_END_EARLY = (ast.With, ast.Try, ast.Match, ast.match_case)
_MAY_NOT_RUN = (
    ast.For,
    ast.While,
    ast.Try,
    ast.ExceptHandler,
    ast.With,
    ast.match_case,
)


def _surely_after(line: Line, after: Any, first: Any) -> bool:
    """Whether the statement *after* ran whenever *first* did, and before the row was written."""
    for q, held, _, n in ancestors(after, line.d):
        here = block(q, held)
        if here is not None and any(
            z is first for x in here if x is not n for z in ast.walk(x)
        ):
            return (
                not _in_what_may_end(q, line.d)
                and _comes_out(line, first, q, n)
                and _goes_down(line, n, after)
            )
        if isinstance(q, _MAY_NOT_RUN):
            return False
        if isinstance(q, ast.If) and line.told(q.test, q.lineno) != (held == "body"):
            return False
    return False


def _in_what_may_end(q: Any, d: Any) -> bool:
    """In a try, with or match, here or further out."""
    while q is not None:
        if isinstance(q, (ast.With, ast.Match, ast.Try)):
            return True
        if q is d:
            return False
        q = parent(q)
    return False


def _comes_out(line: Line, first: Any, top: Any, until: Any) -> bool:
    """From *first* out to the block of *until*, nothing may leave."""
    for q, held, _, n in ancestors(first, None):
        if isinstance(q, _MAY_END_EARLY):
            return False
        here = block(q, held)
        if here is not None and isinstance(n, ast.stmt):
            for one in here[here.index(n) + 1 :]:
                if one is until or one.lineno >= until.lineno:
                    break
                if line.may_leave(one):
                    return False
        if q is top:
            return True
    return False


def _goes_down(line: Line, top: Any, after: Any) -> bool:
    """From *top* down to *after*, nothing may leave."""
    for q, held, _, n in ancestors(after, top):
        here = block(q, held)
        if here is not None and isinstance(n, ast.stmt):
            if any(line.may_leave(one) for one in here[: here.index(n)]):
                return False
    return True
