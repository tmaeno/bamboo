"""Transitional stand-ins behind the spec's interface, for step 9's increment (i) (tmaeno 2026-12-08; the map's
design x13_cx/p223/inc1/map_design.md, section 2b).  Each reads a record of today's dump in place of a spec record
not built yet, and goes when that record lands, behind the same call:

- :meth:`StandIn.prints_of` -- the print sites of a def, from today's ``function_prints`` rows.  Replaced by
  ``PrintSite`` (spec 11.1).
- :meth:`StandIn.write_holders` -- the functions holding a write: an arm (v0.45.18: a function the build's
  ``FunctionArms`` gives an arm, where it writes a row -- :mod:`bamboo.codemap.panda.arms`; before, a junction
  branch's line) or a table's INSERT / UPDATE / DELETE (``EntityNode.created_by`` / ``updated_by`` /
  ``deleted_by``).  Replaced by ``Write`` (11.1) and ``writers_of`` (11.3).

"A callee reaching one" is the reader's to compose (``closure`` meets :meth:`StandIn.write_holders`), as exitkeeps'
``_reaching`` does over the same arms (one rule for exitkeeps' callees and a reader's: R1256 1, R1297).
"""

from __future__ import annotations

import ast
from typing import Iterable, Optional

from bamboo.codemap.core.calls import def_name
from bamboo.codemap.core.corpus import DefIndex
from bamboo.codemap.core.flowview import FlowView, ViewError
from bamboo.codemap.core.keys import DefKey, SiteKey, Span

_STATEMENTS = (ast.stmt,)

#: The keys-schema versions whose dumps carry ``MapFragment.function_arms`` in v0.45.18's meaning: the only fragments
#: :meth:`StandIn.of_fragment` gives arm holders for (R1297 2).  A KEYS move adds its version here on purpose (a test
#: holds models.KEYS_SCHEMA in it).
ARM_HOLDERS_KEYS = ("0.45.18", "0.45.21", "0.45.22", "0.45.23", "0.45.24", "0.45.25", "0.45.26", "0.45.27",
                    "0.45.28", "0.45.29", "0.45.30", "0.45.31", "0.45.32",
                    "0.45.33", "0.45.34", "0.45.35", "0.45.36", "0.45.37", "0.45.38",
                    "0.45.39", "0.45.41", "0.45.42", "0.45.43", "0.45.45", "0.45.46",
                    "0.45.47", "0.45.48", "0.45.49", "0.45.50", "0.45.51", "0.45.52", "0.45.53", "0.45.54", "0.45.55", "0.45.56", "0.45.57")  # fmt: skip


class StandIn:
    """The two stand-ins over one reader's :class:`FlowView` and today's records.

    *prints*: ``(file, the def's first line, [the print statements' lines])`` per function, as a
    ``FunctionPrintsNode`` gives them (``owner``'s file, ``anchor.line_start``, ``statements[].line``).  *arm_holders*:
    the ``file::name`` owners of the functions holding an arm (``FunctionArms.owner`` with an arm), or None where
    they are not known -- :meth:`write_holders` then refuses.  *table_writers*: the ``file::name`` owners
    ``EntityNode.created_by`` / ``updated_by`` / ``deleted_by`` name.  Both name as
    :func:`bamboo.codemap.core.calls.def_name` spells it (the bare name where the module defines one function of it)."""

    def __init__(
        self,
        view: FlowView,
        prints: Iterable[tuple[str, int, Iterable[int]]],
        arm_holders: Optional[Iterable[str]],
        table_writers: Iterable[str],
    ) -> None:
        self.view = view
        self._prints: dict[tuple[str, int], list[int]] = {}
        for file, line, lines in prints:
            self._prints.setdefault((file, line), []).extend(lines)
        self._arm_holders = None if arm_holders is None else list(arm_holders)
        self._table_writers = list(table_writers)
        self._holders: Optional[set[DefKey]] = None
        #: The (file, line) of print rows whose line holds more than one statement with a call: the stand-in took the
        #: first such call by column (a class (b) candidate for level 1, c1_plan.md).
        self.ambiguous: set[tuple[str, int]] = set()

    @classmethod
    def of_fragment(cls, view: FlowView, fragment) -> "StandIn":
        """The stand-ins over a loaded dump fragment (today's ``MapFragment``).  The arm holders are the build's
        answer, never recomputed here: the owners of ``function_arms`` entries with an arm -- only on a fragment whose
        ``keys_schema`` is one of :data:`ARM_HOLDERS_KEYS`; on any other (an older dump, an unstamped one) they are
        not known, and :meth:`write_holders` refuses rather than answer from junction branch lines or with nothing
        (R1297 2)."""
        prints = [
            (node.owner.partition("::")[0], node.anchor.line_start, [one.line for one in node.statements])
            for node in fragment.function_prints
            if node.anchor is not None
        ]
        holders = (
            [one.owner for one in fragment.function_arms if one.arms]
            if getattr(fragment, "keys_schema", "") in ARM_HOLDERS_KEYS
            else None
        )
        writers = [
            owner
            for entity in fragment.entities
            for owner in (*entity.created_by, *entity.updated_by, *entity.deleted_by)
        ]
        return cls(view, prints, holders, writers)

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
        """The functions holding an arm (the build's FunctionArms, v0.45.18) or a table's write (the entity owners).
        Raises :class:`ViewError` where the arm holders are not known (:meth:`of_fragment` on a fragment of another
        keys schema): an empty set would read as "no callee writes"."""
        if self._arm_holders is None:
            raise ViewError(
                "write_holders: the arm holders are not known -- a fragment whose keys_schema is not one of "
                f"{ARM_HOLDERS_KEYS} carries no FunctionArms in their meaning (R1297 2)"
            )
        if self._holders is None:
            found: set[DefKey] = set()
            named = set(self._arm_holders) | set(self._table_writers)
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

