"""ORIGIN, increment (ii): what each route of calls into a def hands the parameters a statement's run reads --
RunCall / RunHanded composed from the map's views alone.

The querier's design draft 3.10, B.9 ORIGIN ("params_of, arguments_at, returns_of and ENTRY's Chain: a parameter's
sources in its callers"), as increment (ii)'s design builds it (querier-inc2-design.md draft 3, a32aa575, section 4).
The rules are today's (``codemap/panda/runs.py`` ``_routes_handing`` / ``_written``, ``codemap/core/calls.py``
``route_constant`` / ``bound_again`` / ``bound_on_route``), each step on a view:

- ``constant`` (today's route_constant): a constant handed at the route's first call (``constant_value``); else a
  display, as today's Displayed (``display_shape``) -- a display of constants too, as today; else a parameter the
  caller forwards, read on outward (what the outer def binds it again to where it does).  A parameter left to its
  default holds the default (today's ``bind``).
- ``bound_again``: a binding of the parameter but its own that the route's constants do not rule out
  (``ruled_out``), or a ``del``.
- ``bound`` (today's bound_on_route): the one binding the constants leave, with a value (``value_of``, as Python
  binds it: tmaeno's Q-D), above the statement, held by ``if``s alone (``parent``), and reached along the arms the
  constants take (``arms_taken``, ``values_along``).  value_of reads ``name: T = e`` and each target of
  ``a = b = e`` as binding ``e``; today's builder says UNSET there: a level-1 (a).  A ``:=`` binding is not held by
  ifs alone (its key is no statement of the def), so it is UNSET, as today (draft 3.2).
- ``written`` (today's _written): walked out along the route through each forwarded parameter; the default's text
  where the call leaves it (or a spread leaves it unsaid, as today's ``filled`` reads it), else the handed
  expression's text, ``literal`` where it is a constant.
- ``ruled_out``: the map's stand-in, on the constants the handed values give.

Callees: :class:`~bamboo.querier.entry.Entry` (B.8's routes), 8.3's ``bindings_of`` / ``stmts_of`` / ``parent``,
11.3's ``params_of`` / ``arguments_at`` / ``constant_value`` / ``value_of`` / ``values_along``, and the map's
stand-ins ``expr_facts``, ``display_shape``, ``params_tested``, ``ruled_out`` and ``arms_taken``.  No source is read
here (B.15 rule 6).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from bamboo.codemap.core.keys import DefKey, Span
from bamboo.codemap.core.view import UNSET, ArmsInconsistent, ValueStop
from bamboo.querier.entry import (
    ARG_DEFAULT,
    ARG_UNKNOWN,
    KIND_CONSTANT,
    KIND_NAME,
    Entry,
    spell,
)

#: RunHanded.how, the record's spelling (codemap models' HANDED_*)
LITERAL = "literal"
EXPRESSION = "expression"
DEFAULT = "default"
UNKNOWN = "unknown"
BOUND = "bound again"
#: what a print statement's routes are kept for (today's attach_print_handed)
KEPT_FOR_PRINTS = (LITERAL, DEFAULT, BOUND)
#: value_of's stop for a deleted name
STOP_DELETED = "deleted"
#: stmts_of's type of an ``if``
IF = "If"


@dataclass(frozen=True)
class Handed:
    """RunHanded: what a route hands one parameter."""

    parameter: str
    value: str = ""
    how: str = UNKNOWN
    at: str = ""


@dataclass(frozen=True)
class RunCall:
    """RunCall: one route into the def, what it hands the parameters read, and whether its constants rule the run
    out."""

    at: str
    chain: tuple[str, ...]
    handed: tuple[Handed, ...] = field(default_factory=tuple)
    ruled_out: bool = False


class Origin:
    """ORIGIN's handed values over the map's views (*entry*: ENTRY's routes on the same views)."""

    def __init__(self, entry: Entry) -> None:
        self.entry = entry
        self.view = entry.view
        self.stand_in = entry.stand_in
        self._types: dict[DefKey, dict[Any, str]] = {}

    # --- the records ------------------------------------------------------------------------------------------

    def run_calls(
        self, def_: DefKey, statement: Any, names: Optional[Sequence[str]] = None
    ) -> list[RunCall]:
        """Each route into *def_* and what it hands *names* (default: the parameters *statement*'s tests read,
        today's ``_run_calls``), the route ruled out where its constants decide a test against *statement*."""
        if names is None:
            names = sorted(set(self.stand_in.params_tested(statement, def_)))
        if not names:
            return []
        found: list[RunCall] = []
        for chain in self.entry.routes(def_):
            sites = chain.calls
            given: list[Handed] = []
            constants: dict[str, Any] = {}
            for name in names:
                if self.bound_again(name, def_, sites):
                    value = self.bound(name, def_, sites, statement)
                    if self._is_unset(value):
                        given.append(Handed(parameter=name, how=UNKNOWN))
                        continue
                    constants[name] = value
                    given.append(Handed(parameter=name, value=repr(value), how=BOUND))
                    continue
                given.append(self.written(name, def_, sites))
                value = self.constant(name, def_, sites)
                if not self._is_unset(value):
                    constants[name] = value
            spelled = chain.spelled
            found.append(
                RunCall(
                    at=spelled[0],
                    chain=spelled,
                    handed=tuple(given),
                    ruled_out=bool(constants)
                    and bool(self.stand_in.ruled_out(statement, def_, constants)),
                )
            )
        return sorted(found, key=lambda one: [_place(at) for at in one.chain])

    def print_calls(
        self, def_: DefKey, statement: Any, names: Sequence[str]
    ) -> list[RunCall]:
        """PrintStatement.handed: the routes handing *names* (a print's holes' parameter sources) a literal, a default
        or a constant bound again (today's ``attach_print_handed``)."""
        return [
            one
            for one in self.run_calls(def_, statement, sorted(set(names)))
            if any(h.how in KEPT_FOR_PRINTS for h in one.handed)
        ]

    # --- the steps --------------------------------------------------------------------------------------------

    def constant(self, name: str, def_: DefKey, sites: Sequence[Any]) -> Any:
        """The constant the route *sites* hands *def_*'s *name* (today's route_constant), or UNSET."""
        site = sites[0]
        arg = self.entry.arguments(site, def_).get(name)
        if arg is None or arg.how == ARG_UNKNOWN:
            return UNSET
        expr = (
            arg.expr
            if arg.how != ARG_DEFAULT or arg.expr is not None
            else self._default(def_, name)
        )
        if expr is None:
            return UNSET
        facts = self.stand_in.expr_facts(expr)
        if facts.kind == KIND_CONSTANT:
            return self.view.constant_value(expr)
        shape = self.stand_in.display_shape(expr)
        if shape is not None:
            return shape
        outer = site.scope
        if (
            facts.kind == KIND_NAME
            and arg.how != ARG_DEFAULT
            and len(sites) > 1
            and isinstance(outer, DefKey)
            and facts.name in self.entry.params(outer)
        ):
            if self.bound_again(facts.name, outer, sites[1:]):
                return self.bound(
                    facts.name, outer, sites[1:], self._statement_of(site)
                )
            return self.constant(facts.name, outer, sites[1:])
        return UNSET

    def bound_again(self, name: str, def_: DefKey, sites: Sequence[Any]) -> bool:
        """Whether *def_* may bind *name* again on the route *sites* (today's bound_again)."""
        again = self.entry.again(def_, name)
        if not again:
            return False
        if any(self._deleted(binding) for binding in again):
            return True
        constants = self._constants(def_, sites, again)
        return any(
            not self.stand_in.ruled_out(binding.stmt, def_, constants)
            for binding in again
        )

    def bound(self, name: str, def_: DefKey, sites: Sequence[Any], at: Any) -> Any:
        """What *name* holds at *at* when the route binds it again: the one binding the constants leave, with a
        value, above *at*, held by ifs alone and reached along the arms the constants take (today's
        bound_on_route), or UNSET."""
        again = self.entry.again(def_, name)
        if not again or any(self._deleted(binding) for binding in again):
            return UNSET
        constants = self._constants(def_, sites, again)
        running = [
            binding
            for binding in again
            if not self.stand_in.ruled_out(binding.stmt, def_, constants)
        ]
        if len(running) != 1:
            return UNSET
        binding = running[0]
        value = self.view.value_of(binding)
        if (
            isinstance(value, ValueStop)
            or not binding.stmt.line < at.line
            or not self._held_by_ifs(binding.stmt, def_)
        ):
            return UNSET
        arms = list(self.stand_in.arms_taken(def_, binding.stmt, constants) or [])
        try:
            reached_all = self.view.values_along(arms, at)
        except ArmsInconsistent:
            # 11.3 rule 4: no way takes the arms handed, so the binding is not shown to run before *at* -- as today's
            # runs_by deciding against it.  UNSET: the record's how "unknown" (design draft 3.1, section 4).
            return UNSET
        if not any(
            reached.write == binding and set(reached.needs) <= set(arms)
            for reached in reached_all.get(name, ())
        ):
            return UNSET
        facts = self.stand_in.expr_facts(value)
        if facts.kind == KIND_CONSTANT:
            return self.view.constant_value(value)
        shape = self.stand_in.display_shape(value)
        if shape is not None:
            return shape
        if (
            facts.kind == KIND_NAME
            and facts.name in self.entry.params(def_)
            and not self.entry.rebinds(def_, facts.name)
        ):
            return self.constant(facts.name, def_, sites)
        return UNSET

    def written(self, name: str, def_: DefKey, sites: Sequence[Any]) -> Handed:
        """What the route *sites* hands *def_*'s *name*, read where it is written (today's _written)."""
        for index, site in enumerate(sites):
            at = spell(site)
            arg = self.entry.arguments(site, def_).get(name)
            if arg is None or arg.how in (ARG_DEFAULT, ARG_UNKNOWN):
                default = self._default(def_, name)
                if default is None:
                    return Handed(parameter=name, how=UNKNOWN, at=at)
                return Handed(
                    parameter=name,
                    value=self.stand_in.expr_facts(default).text,
                    how=DEFAULT,
                    at=at,
                )
            if arg.expr is None:
                return Handed(parameter=name, how=UNKNOWN, at=at)
            facts = self.stand_in.expr_facts(arg.expr)
            outer = site.scope
            if (
                facts.kind == KIND_NAME
                and index + 1 < len(sites)
                and isinstance(outer, DefKey)
                and facts.name in self.entry.params(outer)
            ):
                name, def_ = facts.name, outer
                continue
            how = LITERAL if facts.kind == KIND_CONSTANT else EXPRESSION
            return Handed(parameter=name, value=facts.text, how=how, at=at)
        return Handed(parameter=name, how=UNKNOWN)

    # --- helpers ----------------------------------------------------------------------------------------------

    def _constants(
        self, def_: DefKey, sites: Sequence[Any], bindings: Sequence[Any]
    ) -> dict[str, Any]:
        """The route's constants for the parameters the bindings' tests read (today's ``tested``)."""
        tested = sorted(
            {
                one
                for binding in bindings
                for one in self.stand_in.params_tested(binding.stmt, def_)
            }
        )
        out: dict[str, Any] = {}
        for one in tested:
            value = self.constant(one, def_, sites)
            if not self._is_unset(value):
                out[one] = value
        return out

    def _default(self, def_: DefKey, name: str) -> Any:
        return next(
            (
                param.default
                for param in self.view.params_of(def_)
                if param.name == name
            ),
            None,
        )

    def _deleted(self, binding: Any) -> bool:
        value = self.view.value_of(binding)
        return isinstance(value, ValueStop) and value.kind == STOP_DELETED

    def _held_by_ifs(self, stmt: Any, def_: DefKey) -> bool:
        """Every statement holding *stmt* up to its def is an ``if`` (today's _held_by_ifs): each container's kind is
        stmts_of's stmt_type at ``parent``, indexed once per scope.

        A binding's key that is none of the def's statements -- a ``:=`` -- is not held by ifs alone: it may sit in a
        comprehension, an ``or`` or an IfExp arm, where Python may bind nothing, and the views do not say.  So the
        answer is UNSET, as today's (tmaeno 2026-12-09: "unknown"; design draft 3.2, section 4)."""
        types = self._types.get(def_)
        if types is None:
            types = self._types[def_] = {
                ref.key: ref.stmt_type for ref in self.view.stmts_of(def_)
            }
        if stmt not in types:
            return False
        here = self.view.parent(stmt)
        while isinstance(here, Span) and here in types:
            if types[here] != IF:
                return False
            here = self.view.parent(here)
        return True

    def _statement_of(self, site: Any) -> Any:
        """The statement holding a call site (the innermost of its scope's statements around the call)."""
        span = site.site.span
        best = None
        for ref in self.view.stmts_of(site.scope):
            key = ref.key
            if (key.line, key.col) <= (span.line, span.col) and (
                key.end_line,
                key.end_col,
            ) >= (span.end_line, span.end_col):
                if best is None or (key.line, key.col) >= (best.line, best.col):
                    best = key
        return best if best is not None else span

    @staticmethod
    def _is_unset(value: Any) -> bool:
        return value is UNSET


def _place(at: str) -> tuple[str, int]:
    file, _, line = at.rpartition(":")
    return file, int(line)
