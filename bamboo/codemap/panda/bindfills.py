"""What may stand under a bind when its statement runs (the querier's ask of 12-22; design bind_fills d1, R1824).

``record_task_status_change`` fills ``:jediTaskID`` with its own parameter, and one expression fills it whichever way
the run came.  A reader who asks whether the statement took the row its caller was told of has to know that.  Here:
the stores into the dict handed to the run, as its second argument, that may be the last under the bind's key.

- A write is one of the key itself, or one under a key computed at run time that may be it (:attr:`Fill.key`).  The
  rules are ``values_along``'s (spec 11.3); what a call changes of a dict it is handed is ``sql.view.keys_changed``'s.
- **The dict is this one only while no other name holds it.**  ``held = varMap; held[":x"] = 1`` is no write of
  ``varMap`` to those rules.  So every use of the dict before the run has to be one of a closed list that keeps it
  apart: an item read or stored, a method called, the runs and builtins whose changes are known, a loop over it, a
  test, a text made of it.  Any other use -- bound to a name, stored, put in a display, read by a def inside -- leaves
  the list open, and so does a dict that may be another's as well: one not made in the def, nor by a call that surely
  gives a new one (:meth:`BindFills._gives_new`: ``varMap = job.valuesMap(..)``).  What such a call put under the key
  is not read, so a key no later write surely puts in stays open.
- Every way to the run counts, not only those of the statement's own text.
- A key is the bind's with its colon or without: the driver takes ``varMap["status"]`` for ``:status`` as well.  It
  takes ``:Status`` for it too, so a dict with such a key leaves the list open: which of the two is the last is not read.

:attr:`Fills.whole` says the list is every expression that may stand there; :attr:`Fills.why` names what leaves it open.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Optional

from bamboo.codemap.core.calls import own_nodes
from bamboo.codemap.core.callsites import CallSite
from bamboo.codemap.core.census import ASSUMED
from bamboo.codemap.core.declared import bound_in
from bamboo.codemap.core.flowview import (
    SCOPE_NOT_READ,
    ArmsInconsistent,
    BindingRef,
    FlowView,
    Reached,
    ViewError,
    _runs_outside,
)
from bamboo.codemap.core.keys import (
    Binding,
    DefKey,
    SiteKey,
    Span,
    StmtKey,
    from_json,
)
from bamboo.codemap.core.reaching import is_the_builtin
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda.movers import RUNNER_READS_ONLY
from bamboo.codemap.sql.keys import StatementKey
from bamboo.codemap.sql.statement import SetItem, Statement, statement_from_json
from bamboo.codemap.sql.view import keys_changed

#: What leaves a list open (closed, in this order).
PUT_ASIDE = "put aside to run later"
NO_DICT = "no dict handed to the run"
NO_NAME = "the dict is no name"
NO_WRITE = "no write of the key seen"
HOLE = "a way to the run with no write of the key"
NO_EXPRESSION = "a write of no one expression"
CALL = "a call may have changed the dict"
HELD = "the dict is held otherwise"
NOT_NEW = "the dict is not made here"
OTHER_CASE = "a key that differs from the bind in case alone"
WHY = (PUT_ASIDE, NO_DICT, NO_NAME, NO_WRITE, HOLE, NO_EXPRESSION, CALL, HELD, NOT_NEW, OTHER_CASE)
_NESTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
_SCOPES = (*_NESTED, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


@dataclass(frozen=True)
class Fill:
    """One expression that may stand under the bind: *value*, stored by the statement *at* -- a name in it is read by
    ``FlowView.expr_of(value)``, with the bindings that reach *at* --, and *key*, where the key it is stored under is
    computed at run time."""

    value: Span
    at: StmtKey
    key: Optional[Span] = None


@dataclass(frozen=True)
class Fills:
    """What may stand under a bind at its run: *fills* by place, and *why* that may not be all (:data:`WHY`)."""

    fills: tuple[Fill, ...]
    why: tuple[str, ...] = ()
    premises: tuple[tuple[str, str], ...] = ()

    @property
    def whole(self) -> bool:
        return not self.why


class BindFills:
    """The answers over one fragment, its statements and call sites read once."""

    def __init__(
        self, sites: Sites, statements: dict[SiteKey, list[Statement]], whole_runs: frozenset[SiteKey]
    ) -> None:
        """*statements*: by the run's site; *whole_runs*: the runs whose texts are every one (StatementRun.complete)."""
        assert sites.index is not None  # what a dump's or a build's sites are made over
        placed = [one for scope in sites.scopes() for one in sites.calls_from(scope)]
        self._changed = keys_changed(placed, lambda site: statements.get(site) if site in whole_runs else None)
        self.flow = FlowView(sites.index, keys_changed=self._changed)
        self.sites = sites
        self.whole_runs = whole_runs
        self._runs = frozenset(statements)
        self._statements = statements
        self._placed = {one.site.span: one for one in placed}
        self._new: dict[DefKey, bool] = {}
        self._along: dict[StmtKey, Any] = {}
        self._bound: dict[Any, dict[Binding, BindingRef]] = {}
        self._held: dict[tuple[StmtKey, str], tuple[set[str], bool]] = {}

    @classmethod
    def of_fragment(cls, fragment: Any, sites: Sites) -> BindFills:
        """Over *fragment*, a build's or a dump's, and its *sites* (``core.view.sites_of_dump``)."""
        statements: dict[SiteKey, list[Statement]] = defaultdict(list)
        for raw in fragment.statements:
            one = raw if isinstance(raw, Statement) else statement_from_json(raw)
            statements[one.key.site].append(one)
        runs = [one if isinstance(one, dict) else one.model_dump() for one in fragment.statement_runs]
        whole = [from_json(one["site"], "SiteKey") for one in runs if one["complete"]]
        return cls(sites, dict(statements), frozenset(one for one in whole if isinstance(one, SiteKey)))

    def statements_at(self, site: SiteKey) -> tuple[Statement, ...]:
        """The statements the fragment holds of the run at *site*."""
        return tuple(self._statements.get(site, ()))

    def statement(self, key: StatementKey) -> Optional[Statement]:
        """The statement of *key*, where the fragment holds it."""
        return next((one for one in self._statements.get(key.site, ()) if one.key == key), None)

    def site_at(self, call: Span) -> Optional[CallSite]:
        """The record of the call at *call*."""
        return self._placed.get(call)

    @staticmethod
    def binds_of(statement: Statement) -> frozenset[str]:
        """The binds :meth:`of` answers for: those of every run's text, and those a set gives its column."""
        sets = (_name(statement.text, one) for one in statement.sets if one.kind == "bind")
        return frozenset((*(one for one in sets if one is not None), *(one.name for one in statement.binds)))

    def of(self, statement: Statement, bind: str) -> Fills:
        """What may stand under *bind* (``:jediTaskID``) when *statement* runs."""
        if bind not in self.binds_of(statement):
            raise ValueError(f"no bind of the statement: {bind!r}")
        site = statement.key.site.span
        call = self.flow._expr(site)
        if statement.deferred is not None or statement.queued is not None or not isinstance(call, ast.Call):
            return Fills((), (PUT_ASIDE,))
        if len(call.args) < 2 or any(isinstance(one, ast.Starred) for one in call.args[:2]):
            return Fills((), (NO_DICT,))
        at, given = self.flow.statement_of(site), call.args[1]
        if isinstance(given, ast.Dict):
            return self._written(given, at, bind)
        if not isinstance(given, ast.Name):
            return Fills((), (NO_NAME,))
        return self._named(given, at, bind)

    def _written(self, given: ast.Dict, at: StmtKey, bind: str) -> Fills:
        """A dict written into the call: the last entry of the key, and those after it that may be one."""
        found: list[Fill] = []
        why = {NO_WRITE}
        for key, value in zip(given.keys, given.values, strict=True):
            if isinstance(key, ast.Constant):
                if key.value in _keys_of(bind):
                    found, why = [Fill(self.flow._span(value), at)], why & {OTHER_CASE}
                elif _in_other_case(key.value, bind):
                    why = why | {OTHER_CASE}
            elif key is None:
                why = why | {NO_EXPRESSION}
            else:
                found.append(Fill(self.flow._span(value), at, self.flow._span(key)))
        return Fills(tuple(found), _in_order(why))

    def _named(self, given: ast.Name, at: StmtKey, bind: str) -> Fills:
        if at not in self._along:
            try:
                self._along[at] = self.flow.values_along((), at)
            except (ViewError, ArmsInconsistent):
                self._along[at] = {}
        reached: list[Reached] = [one for key, ones in self._along[at].items() if not isinstance(key, str)
                                  and key[0].name == given.id and key[1] in _paths_of(bind) for one in ones]  # fmt: skip
        if (at, given.id) not in self._held:
            self._held[at, given.id] = self._apart(given, at)
        held, ran = self._held[at, given.id]
        why = set(held)
        if any(not isinstance(key, str) and key[0].name == given.id and len(key[1]) == 1
               and _in_other_case(key[1][0], bind) for key in self._along[at]):  # fmt: skip
            why.add(OTHER_CASE)
        found: dict[Fill, None] = {}
        plain: list[StmtKey] = []
        for one in reached:
            stmt = one.write.stmt if isinstance(one.write, Binding) else one.write
            if one.stop in ("call-may-change", SCOPE_NOT_READ):
                why.add(CALL)
            elif one.value is None:
                why.add(NO_EXPRESSION)
            else:
                found[Fill(one.value, stmt, one.selected_by)] = None
            if one.selected_by is None and one.stop != "call-may-change":
                plain.append(stmt)
        if not plain:
            why.add(NO_WRITE)
        elif self.holes(given, at, list(dict.fromkeys(plain))):
            why.add(HOLE)
        order = sorted(found, key=lambda one: (one.at.line, one.at.col, one.value.line, one.value.col))
        return Fills(tuple(order), _in_order(why), ((RUNNER_READS_ONLY, ASSUMED),) if ran else ())

    def holes(self, given: ast.Name, at: StmtKey, plain: list[StmtKey]) -> list[StmtKey]:
        """The bindings of *given* from which a way comes to the run at *at* with no write of *plain* having put the key
        in: each binding of the name that does not show the key itself, past no write; the run's own where none reaches
        it."""
        bindings = [one.binding.stmt for one in self._mine(given, at)]
        return [one for one in bindings if one not in plain and not self.flow.must_pass(plain, at, start=one)] if (
            bindings) else [at]  # fmt: skip

    def _mine(self, given: ast.Name, at: StmtKey) -> list[BindingRef]:
        """The bindings of the name *given*, read at *at*, that reach it."""
        def_ = self.flow.function_of(at)
        if def_ is None:
            return []
        if def_ not in self._bound:
            self._bound[def_] = {one.binding: one for one in self.flow.bindings_of(def_)}
        span = self.flow._span(given)
        return [ref for ref in self._bound[def_].values() if ref.binding.name == given.id and span in ref.reads]

    # --- whether the dict is this name's alone ---

    def _apart(self, given: ast.Name, at: StmtKey) -> tuple[set[str], bool]:
        """What leaves the dict *given* names at the run *at* open to a change that is no write of the name, and whether
        another run was handed it before."""
        def_ = self.flow.function_of(at)
        if def_ is None:
            return {HELD}, False
        span, mine = self.flow._span(given), self._mine(given, at)
        why: set[str] = set()
        if not mine or not all(self._made(ref.binding) for ref in mine):
            why.add(NOT_NEW)
        node = self.flow.node_of(def_)
        if any(isinstance(one, ast.Name) and one.id == given.id and _said_inside(one, node) for one in ast.walk(node)):
            why.add(HELD)  # a def inside reads the name, whenever it runs
        ran = False
        for read in {one for ref in mine for one in ref.reads if one != span}:
            stmt = self.flow.statement_of(read)
            if stmt != at and self.flow.cannot_pass([stmt], at):
                continue  # after the run, or on another arm
            use = self._use(self.flow._expr(read))
            if use is None:
                why.add(HELD)
            ran = ran or use is True
        return why, ran

    def _made(self, binding: Binding) -> bool:
        """Whether *binding* gives its name a dict no other name has: a display, a comprehension, what ``dict(..)``
        makes, or what a call gives that surely gives a new one."""
        value = self.flow.value_of(binding)
        return isinstance(value, Span) and self._is_new(value)

    def _is_new(self, value: Span) -> bool:
        node = self.flow._expr(value)
        if not isinstance(node, ast.Call):
            return isinstance(node, (ast.Dict, ast.DictComp))
        if isinstance(node.func, ast.Name) and node.func.id == "dict":
            return is_the_builtin(node.func, "dict")
        site = self._placed.get(value)
        ways = site.outcomes if site is not None else ()
        return bool(ways) and all(one.closed is None and one.open is None and one.targets for one in ways) and all(
            self._gives_new(target.def_) for one in ways for target in one.targets)  # fmt: skip

    def _gives_new(self, def_: DefKey) -> bool:
        """Whether *def_* gives its caller a dict made in it that nothing else holds: each ``return`` hands one written
        there, or a name of one that every use before keeps apart (:meth:`_apart`)."""
        if def_ not in self._new:
            self._new[def_] = False  # one that comes back to itself
            node = self.flow.node_of(def_)
            given = [one for one in own_nodes(node) if isinstance(one, ast.Return)]
            plain = isinstance(node, ast.FunctionDef) and not node.decorator_list and not any(
                isinstance(one, (ast.Yield, ast.YieldFrom)) for one in own_nodes(node))  # fmt: skip
            self._new[def_] = plain and bool(given) and all(self._hands_new(one.value) for one in given)
        return self._new[def_]

    def _hands_new(self, value: Optional[ast.expr]) -> bool:
        if isinstance(value, ast.Name):
            return not self._apart(value, self.flow.statement_of(self.flow._span(value)))[0]
        return value is not None and self._is_new(self.flow._span(value))

    def _use(self, node: ast.expr) -> Optional[bool]:
        """Whether the read *node* of the dict keeps it this name's alone: True where a run is handed it, False for
        another use of the closed list, None for any other."""
        up: Any = getattr(node, "parent", None)
        above: Any = getattr(up, "parent", None)
        if isinstance(up, ast.Subscript):
            return False if up.value is node else None
        if isinstance(up, ast.Attribute):
            return False if isinstance(above, ast.Call) and above.func is up else None
        if isinstance(up, ast.Starred) or (isinstance(up, ast.keyword) and up.arg is None):
            return False  # copied into the call
        call = above if isinstance(up, ast.keyword) else up
        if isinstance(call, ast.Call):
            span = self.flow._span(call)
            return None if self._changed(span) is None else SiteKey(span, "call") in self._runs
        if isinstance(up, ast.Dict):
            return False if any(key is None and value is node for key, value in zip(up.keys, up.values,
                                                                                    strict=True)) else None  # fmt: skip
        if isinstance(up, (ast.For, ast.AsyncFor, ast.comprehension)):
            return False
        while isinstance(up, ast.BoolOp):
            node, up = up, getattr(up, "parent", None)
        tested = isinstance(up, (ast.If, ast.While, ast.Assert, ast.IfExp)) and up.test is node
        return False if tested or isinstance(up, (ast.Compare, ast.UnaryOp, ast.FormattedValue)) else None


def _keys_of(bind: str) -> tuple[str, str]:
    """The keys the driver takes for *bind* (``:status``): with its colon and without."""
    return bind, bind.removeprefix(":")


def _in_other_case(key: object, bind: str) -> bool:
    return isinstance(key, str) and key not in _keys_of(bind) and key.lower() in _keys_of(bind.lower())


def _paths_of(bind: str) -> tuple[tuple[str], tuple[str]]:
    with_colon, without = _keys_of(bind)
    return (with_colon,), (without,)


def _name(text: str, one: SetItem) -> Optional[str]:
    """The bind a set gives its column, as *text* names it."""
    return text[one.value.start : one.value.end] if one.value is not None else None


def _said_inside(one: ast.Name, around: ast.AST) -> bool:
    """Whether *one*, said in a def, lambda or class inside the def *around*, is the name of *around*: no scope between
    the two binds it, but by ``nonlocal``.  A class's own names are not those of the defs in it."""
    nested = in_function = False
    below: ast.AST = one
    up: Any = getattr(one, "parent", None)
    while up is not None and up is not around:
        if isinstance(up, _SCOPES) and not _runs_outside(up, below, one):
            binds = () if in_function and isinstance(up, ast.ClassDef) else bound_in(up).get(one.id, ())
            if binds and not any(isinstance(by, ast.Nonlocal) for by in binds):
                return False
            nested = nested or isinstance(up, _NESTED)
            in_function = in_function or not isinstance(up, ast.ClassDef)
        below, up = up, getattr(up, "parent", None)
    return nested


def _in_order(why: set[str]) -> tuple[str, ...]:
    return tuple(one for one in WHY if one in why)
