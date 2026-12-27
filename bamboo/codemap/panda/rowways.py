"""The ways of a value that end at a column of a row a run read, for panda.readback's write-backs.

``original_task_spec.status`` stored under a bind is what the row held where the object was packed from a SELECT of that
column and nothing set the attribute since.  :meth:`RowWays.of` reads it off the code alone (:func:`fills.row_fills`),
with no record of the read sites or of the object graph, and says it as the value reader of panda.heldfrom does:

- a :data:`KEY_ROWS` way for each run whose row may be the one: the run's place, ``table.column``, the call it came back
  through and the ``return`` it left that by;
- one :data:`KEY_PARAMETER` way where the value is what the def was handed: who asks reads the callers itself.

A closed list: None where any write that comes to the read is something else, where anything on the way may change the
attribute in place, and where the row's columns are not read:

- a name takes the item of its place, a plain column;
- an object's attribute takes the column of its own name: the class's ``pack`` pairs its attribute list with the row and
  stores each value unchanged (panda.fillrecords), for every class the object may be of, and every text of the run
  selects that list, in order.  What sets such a class's attributes from outside the defs read is the instance-stores
  census's, which the Fill records say; it is not asked here.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Sequence
from typing import Any, Optional

from bamboo.codemap.core import pathcond
from bamboo.codemap.core.models import KEY_PARAMETER, KEY_ROWS, HeldSource
from bamboo.codemap.panda import changes, fillrecords, fills, heldfrom, objects
from bamboo.codemap.sql import text as sqltext


class RowWays:
    """The answers over the corpus's calls (core.calls.Calls).  *texts*: every text of the run that a call of a file
    makes, off the Statements, their columns filled in; none where the run is not wholly read."""

    def __init__(self, calls: Any, texts: Callable[[str, ast.Call], Sequence[str]]) -> None:
        self.calls, self.texts = calls, texts

    def of(self, expr: ast.expr, file: str, func: ast.FunctionDef | ast.AsyncFunctionDef) -> Optional[list[HeldSource]]:
        """The ways of *expr*, a name or one attribute of a name, read where its parent links place it in *func*."""
        chain = fills._chain(expr)
        if chain is None:
            return None
        name, attributes = chain
        held = fills.row_fills(self.calls, file, func, expr, callers=False)
        if not held.fills:
            return self._handed(held, expr, file, func, name, attributes)
        if held.others or any(one.changes for one in held.fills):
            return None
        ways: dict[tuple[str, str, tuple[str, ...], tuple[str, ...]], HeldSource] = {}
        for one in held.fills:
            columns = self._columns(one, attributes[0] if attributes else None)
            if columns is None or any(hop.way != fills.HOP_DOWN for hop in one.route):
                return None
            route = tuple(f"{hop.site.file}:{hop.site.call.lineno}" for hop in one.route)
            files = [*(hop.site.file for hop in one.route[1:]), one.file]
            # a call between them that hands no row on has its return here and no file: which return is whose is not told
            paired = zip(files, one.returns, strict=True) if len(files) == len(one.returns) else ()
            chosen = tuple(f"{at}:{given.lineno}" for at, given in paired)
            fetching = pathcond.enclosing_function(one.fetch)
            if fetching is None:
                return None
            owner = heldfrom.owner_of(one.file, fetching)
            for line, column in columns:
                ways[f"{owner}@{line}", column, route, chosen] = HeldSource(
                    kind=KEY_ROWS, name=f"rows:{owner}@{line}", column=column, route=list(route), chosen=list(chosen)
                )
        return list(ways.values())

    def _handed(self, held: fills.RowHeld, expr: ast.expr, file: str, func: ast.FunctionDef | ast.AsyncFunctionDef,
                name: str, attributes: tuple[str, ...]) -> Optional[list[HeldSource]]:  # fmt: skip
        """The one way of a value that is as the def was handed it."""
        root = expr.value if isinstance(expr, ast.Attribute) else expr
        if [one.kind for one in held.others] != [fills.OTHER_ENTRY] or not objects.is_parameter(func, name) or (
                not isinstance(root, ast.Name) or fills._bindings_at(func, root) != [func.args]):  # fmt: skip
            return None  # the entry of another name, one that this one was bound to, among them
        steps = [f".{one}" for one in attributes]
        statement = fills._statement(expr)
        if steps and any(one.key in (steps[0], changes.EVERY) for one in changes.object_changes(
                self.calls, file, func, name, func.args, statement)):  # fmt: skip
            return None
        return [HeldSource(kind=KEY_PARAMETER, name=name, steps=steps)]

    def _columns(self, fill: fills.Fill, attribute: Optional[str]) -> Optional[list[tuple[int, str]]]:
        """The line of each run whose row *fill* may take, with the ``table.column`` it takes of it."""
        listed = self._listed(fill) if attribute is not None else None
        if not fill.reads or (attribute is not None and (listed is None or attribute.lower() not in listed)):
            return None
        found: dict[tuple[int, str], None] = {}
        for read in fill.reads:
            texts = self.texts(fill.file, read.run.call)
            if not texts:
                return None
            for text in texts:
                items = sqltext.select_items(text) or ()
                if listed is not None and [one.column for one in items] != listed:
                    return None
                column = attribute.lower() if attribute is not None else read.column
                held = [one for one in items if column and one.column == column]
                if len(held) != 1 or not held[0].table:
                    return None
                found[read.run.call.lineno, f"{held[0].table}.{column}"] = None
        return list(found)

    def _listed(self, fill: fills.Fill) -> Optional[list[str]]:
        """The attributes, lowered and in order, that the ``pack`` call of *fill* takes a row for, each stored as it came
        and read as it was stored; None where a class the object may be of is not read so."""
        call = fill.site.value if isinstance(fill.site, ast.Expr) else None
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "pack"
                and isinstance(call.func.value, ast.Name)):  # fmt: skip
            return None
        func = pathcond.enclosing_function(call)
        if func is None:
            return None
        found, how = fillrecords._class_of(self.calls, fill.file, func, call.func.value, call.lineno)
        if found is None:
            return None
        lists = set()
        for chain in fillrecords._chains(self.calls, found, how):
            pack = fillrecords._pack_of(chain)
            names = fillrecords._class_constant(chain, pack[0]) if pack is not None else None
            if pack is None or names is None or pack[1] != fillrecords._RAW_STORE:
                return None
            lowered = tuple(one.lower() for one in names)
            if fillrecords._data_descriptor(self.calls.types, chain, set(lowered)) or any(
                    heldfrom._class_binds(cls, "__getattribute__") for _file, cls in chain):  # fmt: skip
                return None
            lists.add(lowered)
        return list(lists.pop()) if len(lists) == 1 else None
