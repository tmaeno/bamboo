"""Which column of a class's rows says when the row was made (:attr:`TableRecord.creation`): off the Writes and the
stores into their runs' dicts (M9 stage 4a), where it was read off the old map's KeyFroms.

An attribute is one where some Write of it makes a row, and every one that is read puts the time now, with nothing added,
and changes no row that is there.  A Write of it is

- a store on an object of the class (``job.creationTime = naive_utcnow()``): it makes a row where an INSERT writes the
  object after it (Write.persisted_by), and changes one where any other statement does.  What the class itself does to
  its fields as it is made, copied or unpickled (Write.role) is no such store;
- a statement's own value for the column, in a table that holds the class's rows: the database's clock, or a bind by
  every store that may fill it (:class:`~bamboo.codemap.panda.bindfills.BindFills`).

Two values are not read and count neither for nor against: a bind that no store fills, which has what the object held
(``varMap = job.valuesMap()``) and the stores on it say; and what an INSERT's text does not show (``INSERT INTO t VALUES
(..)`` with the columns of a row read before, ``INSERT INTO t SELECT ..``): a copy has the time its own row was made,
which is no later.  A value that any other statement's text does not show counts against: it changes a row that is
there.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any, Optional

from bamboo.codemap.core import values
from bamboo.codemap.core.keys import DefKey, SiteKey, Span
from bamboo.codemap.panda.bindfills import BindFills
from bamboo.codemap.panda.writes import Write


def created(writes: Iterable[Write], rows_of: Mapping[str, str], classes: Mapping[str, Iterable[str]],
            fills: BindFills) -> dict[str, list[str]]:  # fmt: skip
    """``{class: [Class.attribute, ..]}`` for the classes of *rows_of* (a table, lowered: the class whose rows it
    holds), of their attributes in *classes*."""
    asked = {(cls, name.lower()): name for cls in set(rows_of.values()) if cls for name in classes.get(cls, ())}
    by: dict[tuple[str, str], list[Write]] = defaultdict(list)
    for one in writes:
        if one.attribute is not None:
            owner = one.attribute.owner
            if one.role is None and isinstance(owner, DefKey) and one.attribute.name is not None:
                by[owner.qualname, one.attribute.name.lower()].append(one)
        else:
            for column in one.columns:
                by[rows_of.get(column.table.name.lower(), ""), column.column.lower()].append(one)
    found: dict[str, list[str]] = {}
    for (cls, lowered), name in sorted(asked.items()):
        said = [_says(one, fills) for one in by.get((cls, lowered), ())]
        if True in said and False not in said:
            found.setdefault(cls, []).append(f"{cls}.{name}")
    return {cls: sorted(names) for cls, names in found.items()}


def _says(write: Write, fills: BindFills) -> Optional[bool]:
    """Whether *write* makes a row and puts the time now: False where it puts another value or changes a row, None
    where it does neither that is read."""
    if write.attribute is not None:
        ops = {held.op for one in write.persisted_by if (held := fills.statement(one.statement)) is not None}
        if not _stores_now(write, fills) or ops - {"insert"}:
            return False
        return True if ops else None
    now = _sets_now(write, fills)
    if now is None:
        return None if write.kind in ("insert", "copy") or write.value.bind is not None else False
    return now and write.kind == "insert"


def _stores_now(write: Write, fills: BindFills) -> bool:
    if write.value.clock is not None:
        return write.value.offset is None
    if isinstance(write.site, SiteKey):
        return False  # setattr, and what else is no assignment
    stmt = fills.flow._stmt(write.site)
    value = stmt.value if isinstance(stmt, (ast.Assign, ast.AnnAssign)) else None
    return value is not None and _now(value, write.site, fills)


def _sets_now(write: Write, fills: BindFills) -> Optional[bool]:
    """Whether the statement's value for the column is the time now; None where it is not read."""
    value = write.value
    if value.clock is not None:
        return value.offset is None
    if value.kind == "literal":
        return False
    statement = fills.statement(write.statement) if value.bind is not None and write.statement is not None else None
    if statement is None or value.bind is None:
        return None
    stores = fills.of(statement, value.bind).fills
    at = fills.flow.statement_of(statement.key.site.span)
    return all(_now(fills.flow._expr(one.value), at, fills) for one in stores) if stores else None


def _now(value: ast.expr, at: Span, fills: BindFills) -> bool:
    """Whether *value*, in the function that holds *at*, is a clock with nothing added."""
    def_: Any = fills.flow.function_of(at)
    if def_ is None:
        return False
    said = values.stated(value, fills.flow.node_of(def_))
    return values.is_clock(said.base) and said.offset == 0
