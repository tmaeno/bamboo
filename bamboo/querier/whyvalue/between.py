"""What may be put into a thing after the line's def has run and before the statement writes the row."""

from __future__ import annotations

import ast
from collections import defaultdict
from typing import Any, Optional

from .calls import DefKey
from .panda import JOB, TASK
from .pin import Pin
from .source import above_of, called_name, nodes, parent

#: Builtins that are handed the thing and keep nothing of it.
_ONLY_LOOKS = ("setattr", "getattr", "hasattr", "str", "len", "id", "isinstance")
NEW, COPY = "new", "copy"


def between(
    pin: Pin, k: DefKey, writer: DefKey, entity: str, thing: str
) -> Optional[frozenset[str]]:
    """The columns that may be put by every def that a common caller can come to, the one of the statement too.

    The line's own def counts as well (it may run again on the same thing), but for a thing that it made itself, and where
    the statement stands in it: each run ends with its own print, and the one asked about is of one run.  None where the
    map does not know how the one comes to the other: nothing of what the row shows is then held against the line.
    """
    found: Optional[frozenset[str]] = pin.once(
        ("between", k, writer, entity, thing),
        lambda: _between(pin, k, writer, entity, thing),
    )
    return found


def _between(
    pin: Pin, k: DefKey, writer: DefKey, entity: str, thing: str
) -> Optional[frozenset[str]]:
    calls = pin.calls
    common = calls.above(k) & calls.above(writer)
    if not common:
        return None
    columns: set[str] = set()
    for to in {to for u in common for to in calls.reach(u)} | _plugged(pin):
        if to == k and (k == writer or thing in _made_here(pin, k)):
            continue
        columns |= _puts_on_it(pin, to, writer, entity, to in calls.above(k))
    return frozenset(columns)


def _plugged(pin: Pin) -> frozenset[DefKey]:
    """Every def that is come to only from methods that the map knows no caller of (they are picked at run time by a name):
    they may stand between any two."""

    def made() -> frozenset[DefKey]:
        calls = pin.calls
        starts = {
            u for to in calls.puts for u in calls.above(to) if calls.unseen_start(u)
        }
        return frozenset(
            to for u in starts for to in calls.reach(u) if to in calls.puts
        )

    found: frozenset[DefKey] = pin.once(("plugged",), made)
    return found


def _made_here(pin: Pin, k: DefKey) -> dict[str, str]:
    """name -> new or copy, of the names of this def that only ever hold a thing made in it"""
    found: dict[str, str] = pin.once(
        ("made here", k), lambda: _makes(pin.calls.node(k))
    )
    return found


def _makes(d: Optional[ast.FunctionDef]) -> dict[str, str]:
    if d is None:
        return {}
    held: dict[str, set[Optional[str]]] = defaultdict(set)
    for a in ast.walk(d.args):
        if isinstance(a, ast.arg):
            held[a.arg].add(None)
    for n in nodes(d):
        if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            over = parent(n)
            made = isinstance(over, (ast.Assign, ast.AnnAssign)) and isinstance(
                over.value, ast.Call
            )
            name = called_name(over.value) if made else None  # type: ignore[union-attr, arg-type]
            new = name in (JOB.spec, TASK.spec)
            held[n.id].add(
                NEW if new else COPY if name in ("copy", "deepcopy") else None
            )
        elif (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "setattr"
        ):
            # a new one that is filled from another is a copy
            if (
                len(n.args) == 3
                and isinstance(n.args[0], ast.Name)
                and not isinstance(n.args[2], ast.Constant)
            ):
                held[n.args[0].id].add(COPY)
        elif (
            isinstance(n, ast.Attribute)
            and n.attr in ("__dict__", "__setstate__")
            and isinstance(n.value, ast.Name)
        ):
            held[n.value.id].add(COPY)
    return {
        name: COPY if COPY in how else NEW
        for name, how in held.items()
        if None not in how and how
    }


def _puts_on_it(
    pin: Pin, k: DefKey, writer: DefKey, entity: str, leads_to_line: bool
) -> frozenset[str]:
    """The columns that this def may put on the thing that is written.  What it puts on a thing made new in it does not
    count, unless the def is on the way to the line asked about; on a copy, only where the copy can come to the
    statement."""
    key = ("puts on it", k, writer, entity, leads_to_line)
    found: frozenset[str] = pin.once(
        key, lambda: _find_puts(pin, k, writer, entity, leads_to_line)
    )
    return found


def _find_puts(
    pin: Pin, k: DefKey, writer: DefKey, entity: str, leads_to_line: bool
) -> frozenset[str]:
    d, made = pin.calls.node(k), _made_here(pin, k)
    counts: dict[int, set[bool]] = defaultdict(set)
    for n in nodes(d) if d is not None else ():
        into: Any = None
        if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store):
            into = n.value
        elif (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "setattr"
            and n.args
        ):
            into = n.args[0]
        if into is None:
            continue
        name = into.id if isinstance(into, ast.Name) else None
        how = made.get(name) if name else None
        may = how is None or leads_to_line
        if not may and how == COPY and name:
            may = k == writer or writer in pin.calls.reach(k) or _goes_out(pin, k, name)
        counts[n.lineno].add(may)  # type: ignore[attr-defined]
    return frozenset(
        p.column
        for p in pin.calls.puts.get(k, ())
        if p.entity == entity and (p.line not in counts or True in counts[p.line])
    )


def _goes_out(pin: Pin, k: DefKey, name: str, seen: tuple[Any, ...] = ()) -> bool:
    """Whether others may have the thing under this name: it is used here, or in a def that is handed it, in any other way
    than to read or put its columns, or to hand it to a def that is known."""
    d = pin.calls.node(k)
    if d is None or (k, name) in seen:
        return d is None
    for n in ast.walk(d):
        if not (
            isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)
        ):
            continue
        over: Any
        over, held, _ = above_of(n)
        if isinstance(over, ast.Attribute) and not over.attr.startswith("__"):
            continue
        if isinstance(over, (ast.Compare, ast.FormattedValue)):
            continue
        by_name = over.arg if isinstance(over, ast.keyword) else None
        if isinstance(over, ast.keyword):
            if by_name is None:
                return True
            over, held = parent(over), "keywords"
        if not isinstance(over, ast.Call) or held == "func":
            return True
        if called_name(over) in _ONLY_LOOKS and over.args and over.args[0] is n:
            continue
        to = pin.calls.called_by(k, over)
        if not to or any(isinstance(a, ast.Starred) for a in over.args):
            return True
        for one in to:
            into = by_name or _argument(pin, one, over, n)
            if into is None or _goes_out(pin, one, into, (*seen, (k, name))):
                return True
    return False


def _argument(pin: Pin, k: DefKey, call: ast.Call, n: ast.Name) -> Optional[str]:
    """What the def calls that which is handed here."""
    d = pin.calls.node(k)
    if d is None:
        return None
    has = [a.arg for a in d.args.args]
    place = call.args.index(n) + int(pin.calls.first_argument_is_python_s(call, has))
    return has[place] if place < len(has) else None


def makes_things(pin: Pin, k: DefKey) -> bool:
    """Whether the def makes, or copies, a thing it then fills."""
    d = next(
        (
            n
            for n in nodes(pin.source.tree(k.path))
            if isinstance(n, ast.FunctionDef) and n.name == k.last
        ),
        None,
    )
    return d is not None and any(
        isinstance(n, ast.Call)
        and ast.unparse(n.func) in (JOB.spec, "copy.copy", "copy.deepcopy")
        for n in nodes(d)
    )
