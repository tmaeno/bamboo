"""Transitional stand-ins behind the spec's interface, for step 9's increment (i) (tmaeno 2026-12-08; the map's
design x13_cx/p223/inc1/map_design.md, section 2b).  Each reads a record of today's dump in place of a spec record
not built yet, and goes when that record lands, behind the same call:

- :meth:`StandIn.prints_of` -- the print sites of a def, from today's ``function_prints`` rows.  Replaced by
  ``PrintSite`` (spec 11.1).
- :meth:`StandIn.write_holders` -- the functions holding a write: a junction branch's line (a writer arm) or a
  table's INSERT / UPDATE / DELETE (``EntityNode.created_by`` / ``updated_by`` / ``deleted_by``).  Replaced by
  ``Write`` (11.1) and ``writers_of`` (11.3).

"A callee reaching one" is the reader's to compose (``closure`` meets :meth:`StandIn.write_holders`), as exitkeeps'
``_reaching`` does over today's callers.
"""

from __future__ import annotations

import ast
from typing import Iterable, Optional

from bamboo.codemap.core.calls import def_name
from bamboo.codemap.core.corpus import DefIndex
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import DefKey, SiteKey, Span

_STATEMENTS = (ast.stmt,)


class StandIn:
    """The two stand-ins over one reader's :class:`FlowView` and today's records.

    *prints*: ``(file, the def's first line, [the print statements' lines])`` per function, as a
    ``FunctionPrintsNode`` gives them (``owner``'s file, ``anchor.line_start``, ``statements[].line``).  *branch_lines*:
    ``(file, line)`` of each junction branch's write (``Branch.line`` and ``other_lines``).  *table_writers*: the
    ``file::name`` owners ``EntityNode.created_by`` / ``updated_by`` / ``deleted_by`` name, the name as
    :func:`bamboo.codemap.core.calls.def_name` spells it (the bare name where the module defines one function of it)."""

    def __init__(
        self,
        view: FlowView,
        prints: Iterable[tuple[str, int, Iterable[int]]],
        branch_lines: Iterable[tuple[str, int]],
        table_writers: Iterable[str],
    ) -> None:
        self.view = view
        self._prints: dict[tuple[str, int], list[int]] = {}
        for file, line, lines in prints:
            self._prints.setdefault((file, line), []).extend(lines)
        self._branch_lines = list(branch_lines)
        self._table_writers = list(table_writers)
        self._holders: Optional[set[DefKey]] = None
        #: The (file, line) of print rows whose line holds more than one statement with a call: the stand-in took the
        #: first such call by column (a class (b) candidate for level 1, c1_plan.md).
        self.ambiguous: set[tuple[str, int]] = set()

    @classmethod
    def of_fragment(cls, view: FlowView, fragment) -> "StandIn":
        """The stand-ins over a loaded dump fragment (today's ``MapFragment``)."""
        prints = [
            (node.owner.partition("::")[0], node.anchor.line_start, [one.line for one in node.statements])
            for node in fragment.function_prints
            if node.anchor is not None
        ]
        lines = [
            (junction.owner.partition("::")[0], line)
            for junction in fragment.junctions
            for branch in junction.branches
            for line in [branch.line, *branch.other_lines]
            if line is not None
        ]
        writers = [
            owner
            for entity in fragment.entities
            for owner in (*entity.created_by, *entity.updated_by, *entity.deleted_by)
        ]
        return cls(view, prints, lines, writers)

    @property
    def index(self) -> DefIndex:
        return self.view.index

    def prints_of(self, def_: DefKey) -> list[SiteKey]:
        """The print sites of *def_*, in source order: for each print row's line, one call -- of the innermost
        statements holding the line, the one that is a call (``log.info(...)``), else the first call starting on the
        line, by column.  The row gives a line, not a column; a line with more than one statement holding a call is
        kept in :attr:`ambiguous`.  A reader finds the site's statement by its span
        (:meth:`~bamboo.codemap.core.flowview.FlowView.statement_of`), one rule with must_pass's ``to_ran``; on a
        line with one statement it is the statement today's exitkeeps reads the row by
        (``mustprints._statement_at``)."""
        record = self.index.records.get(def_)
        if record is None:
            return []
        lines = self._prints.get((def_.module.path, record.span.line), [])
        func = self.view.node_of(def_)
        found: list[SiteKey] = []
        for line in sorted(set(lines)):
            calls = _calls_at(func, line)
            if not calls:
                continue
            if len(calls) > 1:
                self.ambiguous.add((def_.module.path, line))
            call = calls[0]
            end = (call.end_lineno or call.lineno, call.end_col_offset or 0)
            span = Span(def_.module, call.lineno, call.col_offset, *end)
            found.append(SiteKey(span, "call"))
        return found

    def write_holders(self) -> set[DefKey]:
        """The functions holding a writer arm (a junction branch's line) or a table's write (the entity owners)."""
        if self._holders is None:
            found: set[DefKey] = set()
            for file, line in self._branch_lines:
                scope = self.index.def_at(file, line)
                if isinstance(scope, DefKey):
                    found.add(scope)
            named = set(self._table_writers)
            for key, record in self.index.records.items():
                if record.kind == "function" and f"{key.module.path}::{def_name(self.view.node_of(key))}" in named:
                    found.add(key)
            self._holders = found
        return set(self._holders)


def _calls_at(func: ast.AST, line: int) -> list[ast.Call]:
    """One call per innermost statement of *func* holding *line* (no other statement of them inside it): the
    statement's own call where it is an expression statement of one, else its first call starting on *line*; the
    expression statements' calls first, then by column."""
    holding = [
        node
        for node in ast.walk(func)
        if node is not func
        and isinstance(node, _STATEMENTS)
        and node.lineno <= line <= (node.end_lineno or node.lineno)
    ]
    inner = [node for node in holding if not any(other is not node and _within(other, node) for other in holding)]
    found: list[tuple[int, int, ast.Call]] = []
    for statement in inner:
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
            found.append((0, statement.value.col_offset, statement.value))
            continue
        first = min(
            (node for node in ast.walk(statement) if isinstance(node, ast.Call) and node.lineno == line),
            key=lambda node: node.col_offset,
            default=None,
        )
        if first is not None:
            found.append((1, first.col_offset, first))
    return [call for _, _, call in sorted(found, key=lambda one: (one[0], one[1]))]


def _within(inner: ast.AST, outer: ast.AST) -> bool:
    return any(node is inner for node in ast.walk(outer) if node is not outer)

