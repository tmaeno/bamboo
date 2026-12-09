"""Transitional stand-ins behind the sql layer's statement runs, for step 9's 7.5 increment (tmaeno 2026-12-09, the
map's design x13_cx/p224/design.md c913c940: Q3 and the P1 addition Q4).  Each reads today's code in place of a spec
part not built yet, and goes when that part lands, behind the same call:

- :meth:`SqlStandIns.texts_at` -- the texts a call runs, each with the stretches it was assembled from and the
  statements that carried each: today's ``sql.every_rendering`` (or the covering ``sql.executions`` past its cap).
  Replaced by the evaluator (spec 7.6).  A text that is one literal is not read here: the sql layer reads it through
  the core views (:func:`one_literal`).
- :meth:`SqlStandIns.attribute_of` -- the attribute a column holds: today's ``SpecAttributor``.  Replaced by spec
  1.4's ``SpecColumn`` / ``attribute_of``.
- :meth:`SqlStandIns.settle` -- the values one expression states: today's ``values.handed`` over the resolver,
  without the callers (*calls* ``None``) -- a parameter's callers are the rebuilt views' (``arguments_at``).  Replaced
  by the evaluator (spec 7.6).

None of what these give is put in the statement record (spec v0.25 / v0.26): the record holds places in its text.
"""

from __future__ import annotations

import ast
from typing import Any, Callable, NamedTuple, Optional, Union

from bamboo.codemap.core import values
from bamboo.codemap.core.corpus import DefIndex, span_of
from bamboo.codemap.core.keys import AttributeKey, DefKey, Module, Span, StmtKey
from bamboo.codemap.panda import sql
from bamboo.codemap.panda.attribution import SpecAttributor
from bamboo.codemap.sql.keys import ColumnKey


class Build(NamedTuple):
    """One text a call runs, as the texts stand-in reads it."""

    #: The text as the SQL reading takes it (``sql.Execution.reading``).
    reading: str
    #: ``(start, end, span)``: each stretch of *reading* and where the Python source wrote it
    #: (None for a parameter's entry or a hole).
    pieces: tuple[tuple[int, int, Optional[Span]], ...]
    #: The statements of the run's function that carried a stretch on its way to the run.
    via: tuple[StmtKey, ...]


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.Module)


def _enclosing(node: ast.AST) -> Optional[ast.AST]:
    current = getattr(node, "parent", None)
    while current is not None and not isinstance(current, _SCOPES):
        current = getattr(current, "parent", None)
    return current


def _statement(node: ast.AST) -> Optional[ast.stmt]:
    current: Optional[ast.AST] = node
    while current is not None and not isinstance(current, ast.stmt):
        current = getattr(current, "parent", None)
    return current if isinstance(current, ast.stmt) else None


class SqlStandIns:
    """The three stand-ins over one build's corpus: see the module."""

    def __init__(
        self,
        index: DefIndex,
        attributor: SpecAttributor,
        resolve: Callable[..., Any],
        attributes: Optional[Callable[[str, ast.AST, ast.Attribute], Optional[list[str]]]] = None,
    ) -> None:
        self.index = index
        self.attributor = attributor
        self._settle = values.handed(resolve, None, attributes)
        self._classes: dict[str, list[DefKey]] = {}
        for key in index.records:
            if isinstance(key, DefKey) and "." not in key.qualname:
                self._classes.setdefault(key.qualname, []).append(key)

    # --- the subject hook (spec 1.4's attribute_of) ---

    def attribute_of(self, column: ColumnKey) -> Optional[AttributeKey]:
        """The spec attribute *column* holds, as today's SpecAttributor reads it; None where no spec class holds its
        table, the class does not declare it, or the class's name is not one definition of the corpus."""
        spec = self.attributor.class_for_table(column.table.name)
        if spec is None:
            return None
        lowered = column.column.lower()
        attribute = next((one for one in self.attributor.declared_attributes(spec) if one.lower() == lowered), None)
        owners = self._classes.get(spec, [])
        if attribute is None or len(owners) != 1:
            return None
        return AttributeKey(owners[0], attribute)

    # --- the texts a call runs (the evaluator's, 7.6) ---

    def texts_at(self, func: ast.AST, call: ast.Call, module: Module) -> tuple[list[Build], bool]:
        """The texts the call runs, and whether they are every one (today's ``sql.every_rendering``) or, past its cap,
        the covering set (``sql.executions``)."""
        drawn = sql.every_rendering(func, call.lineno)  # type: ignore[arg-type]
        if drawn is not None:
            return [
                self._build(sql.reading_text(one.text, one.holes), one.text, one.pieces, func, module) for one in drawn
            ], True
        runs = [one for one in sql.executions(func) if one.call is call]  # type: ignore[arg-type]
        return [self._build(one.reading, one.sql, one.pieces, func, module) for one in runs], False

    def _build(self, reading: str, text: str, pieces: tuple, func: ast.AST, module: Module) -> Build:
        found: list[tuple[int, int, Optional[Span]]] = []
        via: dict[StmtKey, None] = {}
        cursor = 0
        for start, end, way in pieces:
            stretch = text[start:end]
            at = start if reading == text else reading.find(stretch, cursor)
            written = way[0] if way else None
            span = span_of(module, written) if isinstance(written, ast.AST) and hasattr(written, "lineno") else None
            if at >= 0:
                found.append((at, at + len(stretch), span))
                cursor = at + len(stretch)
            for step in way:
                if not isinstance(step, ast.AST) or not hasattr(step, "lineno"):
                    continue
                statement = _statement(step)
                if statement is not None and _enclosing(statement) is func:
                    via[span_of(module, statement)] = None
        return Build(reading, tuple(found), tuple(via))

    # --- the values one expression states (the evaluator's, 7.6) ---

    def settle(self, expression: ast.expr, func: ast.AST, file: str) -> list[values.Handed]:
        """What *expression* states where *func* evaluates it: today's ``values.handed`` over the resolver, with no
        callers -- a parameter's values are the rebuilt ``arguments_at``'s."""
        return list(self._settle(expression, func, file) or [])


_Func = Union[ast.FunctionDef, ast.AsyncFunctionDef]


class Listed(NamedTuple):
    """One IN list the hand-in names: the list filling its placeholder, and the statement making the placeholder (the
    helper's call, or the store of a list numbered by hand) -- the line today's seed names where no write of the bind
    map fills it (``sql.bound_values``)."""

    values: Span
    site: Span


class InLists:
    """panda's IN-list hand-in, beside the runner names: today's ``sql.in_lists``, read on the build's own trees once
    per function.  :meth:`spans` gives the placeholders of the function holding a statement; :meth:`maps` the keys an
    update of one list's values map writes (FlowView's ``mapping_keys`` hook, spec v0.28).  Replaced by panda's own
    reading of its helper."""

    def __init__(self, types: Any, index: DefIndex) -> None:
        self.types = types
        self.index = index
        self._funcs: dict[str, list[_Func]] = {}
        self._names: dict[str, dict[tuple[int, int], str]] = {}
        self._lists: dict[tuple[str, int, int], list[Any]] = {}
        self._spans: dict[tuple[str, int, int], dict[str, Listed]] = {}
        self._maps: dict[tuple[Span, Span], Optional[dict[object, Optional[Span]]]] = {}

    def _holder(self, path: str, line: int) -> Optional[tuple[tuple[str, int, int], _Func]]:
        """The innermost function holding *line* of the module at *path*, with its place."""
        funcs = self._funcs.get(path)
        if funcs is None:
            tree = self.types.tree(path)
            funcs = self._funcs[path] = (
                []
                if tree is None
                else [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
            )
        holders = [node for node in funcs if node.lineno <= line <= (node.end_lineno or node.lineno)]
        if not holders:
            return None
        func = max(holders, key=lambda node: node.lineno)
        return (path, func.lineno, func.col_offset), func

    def _listed(self, place: tuple[str, int, int], func: ast.AST) -> list[Any]:
        """The lists *func* reads -- its names or its values map: ``sql.in_lists`` gives every list the module imports
        as well, and two of them one prefix spells alike share one placeholder where *func* reads only one (today's
        ``_told_apart`` respells them only where both are read)."""
        listed = self._lists.get(place)
        if listed is None:
            read = {node.id for node in ast.walk(func) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
            listed = self._lists[place] = [
                one for one in sql.in_lists(func).values() if one.names in read or one.values_map in read
            ]
        return listed

    def spans(self, at: Span) -> dict[str, Listed]:
        """The IN-list placeholders of the function holding *at*: each placeholder bind, the Span of the list filling
        it and of the statement making it, in whichever module declares them."""
        held = self._holder(at.module.path, at.line)
        if held is None:
            return {}
        place, func = held
        found = self._spans.get(place)
        if found is None:
            found = {}
            for listed in self._listed(place, func):
                module = self.index.module_at(self.types.file_of(listed.values) or at.module.path)
                made = self.index.module_at(self.types.file_of(listed.site) or at.module.path)
                if isinstance(module, Module) and isinstance(made, Module):
                    found[listed.bind] = Listed(span_of(module, listed.values), span_of(made, listed.site))
            self._spans[place] = found
        return found

    def maps(self, statement: Span, mapping: Span) -> Optional[dict[object, Optional[Span]]]:
        """The keys of the mapping an update hands (``var_map.update(names_map)``), where it is the values map of an
        IN list the function holding the update builds: the placeholder, and the list filling it.  None for any other
        mapping."""
        key = (statement, mapping)
        if key in self._maps:
            return self._maps[key]
        found = self._maps[key] = self._read_map(statement, mapping)
        return found

    def _read_map(self, statement: Span, mapping: Span) -> Optional[dict[object, Optional[Span]]]:
        held = self._holder(statement.module.path, statement.line)
        if held is None:
            return None
        place, func = held
        names = self._names.get(statement.module.path)
        if names is None:
            names = {}
            tree = self.types.tree(statement.module.path)
            for node in ast.walk(tree) if tree is not None else ():
                if isinstance(node, ast.Name):
                    names.setdefault((node.lineno, node.col_offset), node.id)
            self._names[statement.module.path] = names
        name = names.get((mapping.line, mapping.col))
        if name is None:
            return None
        found: dict[object, Optional[Span]] = {}
        for listed in self._listed(place, func):
            if listed.values_map == name:
                file = self.types.file_of(listed.values) or statement.module.path
                module = self.index.module_at(file)
                found[listed.bind] = span_of(module, listed.values) if isinstance(module, Module) else None
        return found or None
