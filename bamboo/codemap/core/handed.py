"""What a route of calls hands a definition, and the statements its constants rule out: the shared parts' 2.2
(x13_cx/p225/design.md draft 3, R94's r1 and r3), one rule for the bind reader, ORIGIN's r3 and ``run_calls``; and a
parameter end read at a call: 2.5 (R94's r4), :meth:`Handed.argument_for`.

**The one gathering** (today's ``route_constant`` / ``bound_on_route`` / display shapes; the querier's ``run_calls``,
whose port this is).  For a route (:class:`~bamboo.codemap.core.view.Route`'s calls, innermost first; a single call
is the one-call route) and a parameter of the definition it reaches:

- a parameter the definition may bind again on the route (:meth:`Handed.bound_again`) is what the one binding the
  route's constants leave gives (:meth:`Handed.bound`): the binding chosen by the route's constants of its tests'
  parameters, gathered by :meth:`Handed.constant` alone; it must sit above the read, be held by ``if`` s alone, and be
  reached along the arms those constants take, else nothing is said;
- else :meth:`Handed.constant`: the literal, or the default the innermost call leaves; a display read as a constant
  (``display_shape``); a bare name of the caller's own parameter followed outward along the route, a forwarder's
  binding again read the same way.

**The rule:** a statement of the definition is ruled out for the route where those constants, for the parameters its
tests read (``params_tested``), decide a test against it (``ruled_out``).

**The stand-ins are handed in** (:class:`StandIns`): ``ruled_out``, ``arms_taken``, ``display_shape`` and
``params_tested`` -- today's readings over pathcond and ``calls._displayed``, which panda's ``ValueStandIns``
already gives both readers.  They leave with Expr and the evaluator (7.2 / 7.6), as planned; core does not import panda.

**One gathering for every reader.**  At the switch each reader kept today's range behind a parity mask (ORIGIN's
r3, the bind reader's r1); the measure step lifted both, every moved row read and attributed to its cause (the
auditor's Q376 / Q377, Q407 / Q408, under tmaeno's answer to the design's Q2), and the masks went with it: each
reader reads the full gathering, for the parameters a place tests, along the route it hands in.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Protocol, Sequence

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.calls import Displayed
from bamboo.codemap.core.decisions import PointStandIns
from bamboo.codemap.core.evaluator import NOT_KNOWN, Env, Known, Shape
from bamboo.codemap.core.flowview import (
    UNSET,
    Arg,
    ArmsInconsistent,
    FlowView,
    ValueStop,
    ViewError,
)
from bamboo.codemap.core.keys import ArmKey, Binding, DefKey, Span, StmtKey
from bamboo.codemap.core.view import Caller


class StandIns(Protocol):
    """The stand-ins the gathering reads, handed in by the reader (panda's ``ValueStandIns`` gives them)."""

    def ruled_out(self, statement: StmtKey, def_: DefKey, constants: Mapping[str, object]) -> bool: ...

    def arms_taken(self, def_: DefKey, at: StmtKey, constants: Mapping[str, object]) -> list[ArmKey]: ...

    def display_shape(self, expr: Span) -> Optional[Any]: ...

    def params_tested(self, statement: StmtKey, def_: DefKey) -> list[str]: ...


@dataclass(frozen=True, slots=True)
class HandedAt:
    """What a call hands one parameter of its callee, as a reader reads it at the call (the shared parts' 2.5;
    ORIGIN's ``_argument``): *how* ``filled`` -- *expr* the argument, read in the caller at *at*, the call's
    statement --, ``default`` -- *expr* the callee's default, a constant (read as a value, in no scope) --, or a stop:
    ``spread`` (no expression the source spells fills it: a spread, an unknown, the views unable to bind the call;
    *why* says which) or ``expression`` (a default that is no constant; *why* its text).  *steps* are the reader's,
    carried through: the element of the handed value the reader's target names."""

    how: str
    expr: Optional[Span] = None
    at: Optional[StmtKey] = None
    why: str = ""
    steps: tuple[object, ...] = ()


#: The values a constant may be to decide a test, a rebinding or an arm (the auditor's Q397 / Q399, on the map's A397
#: and the querier's R149 / R150): ones that cannot change between the call handing them and the place they decide --
#: str, bytes, a number, bool, None, Ellipsis, and a tuple or frozenset of them, recursively; and a tuple display's
#: shape, which claims only its length.  A list, dict or set -- a value, a display, a display's shape -- or any other
#: object may be changed in place before the place with no binding of its name (``opts.append(1)`` before
#: ``if opts:``), so it decides nothing.  The values gathered keep it, as what the route writes.
_IMMUTABLE = (str, bytes, int, float, complex, bool, type(None), type(Ellipsis))


def _settled(value: object) -> bool:
    """Whether *value* cannot change in place (:data:`_IMMUTABLE`)."""
    if isinstance(value, Displayed):
        return value.kind is tuple
    if isinstance(value, _IMMUTABLE):
        return True
    if isinstance(value, (tuple, frozenset)):
        return all(_settled(one) for one in value)
    return False


_IF = "If"


def _reaches(caller: Caller, def_: DefKey) -> bool:
    """Whether *caller*'s site has a target at *def_* (in any of its outcomes): the call runs *def_*."""
    return any(target.def_ == def_ for outcome in caller.site.outcomes for target in outcome.targets)


class Handed:
    """The gathering and the rule over one :class:`FlowView`, with the reader's stand-ins."""

    def __init__(self, view: FlowView, stand_ins: StandIns) -> None:
        self.view = view
        self.stand_ins = stand_ins
        self._types: dict[DefKey, dict[Span, str]] = {}
        #: Each def's bindings by name, bindings_of read once per def (the auditor's Q388): a FlowView does not
        #: change under its readers, so the answer depends on the view alone.
        self._by_name: dict[DefKey, dict[str, list[Binding]]] = {}
        #: again's answer per (def, name), filled on the name's first ask (the auditor's Q389: value_of may raise, so
        #: the parameter test runs only on the asked name's bindings, as before).
        self._again: dict[tuple[DefKey, str], list[Binding]] = {}

    # --- the rule -----------------------------------------------------------------------------------------------

    def rules_out(self, place: StmtKey, def_: DefKey, route: Sequence[Caller]) -> bool:
        """Whether the constants *route* hands *def_*, for the parameters *place*'s tests read, rule *place* out:
        :meth:`handed_constants` read by :meth:`ruled_out_by`."""
        names = self.stand_ins.params_tested(place, def_)
        return self.ruled_out_by(place, def_, self.handed_constants(def_, names, route, at=place))

    def ruled_out_by(self, place: StmtKey, def_: DefKey, constants: Mapping[str, object]) -> bool:
        """Whether *constants* -- a route's, as :meth:`handed_constants` gathers them -- rule *place* out: the rule's
        one line, for a reader that has gathered them already for its values (ORIGIN's run_calls), so a route is
        gathered once (the auditor's Q385: a split, not a kwarg, so no call carries a route and constants that
        disagree).  None decide nothing, and only the ones that cannot change in place decide (:func:`_settled`)."""
        constants = {name: value for name, value in constants.items() if _settled(value)}
        return bool(constants) and bool(self.stand_ins.ruled_out(place, def_, constants))

    def handed_constants(
        self, def_: DefKey, names: Sequence[str], route: Sequence[Caller], *, at: StmtKey
    ) -> dict[str, object]:
        """The constants *route* hands *def_*'s parameters *names* where *at* reads them (``run_calls``' gathering)."""
        own = self.params(def_)
        out: dict[str, object] = {}
        for name in names:
            if name not in own:
                continue
            if self.bound_again(name, def_, route):
                value = self.bound(name, def_, route, at)
            else:
                value = self.constant(name, def_, route)
            if value is UNSET:
                continue
            out[name] = value
        return out

    # --- the gathering (the querier's run_calls steps; today's route_constant / bound_on_route) -------------

    def constant(self, name: str, def_: DefKey, route: Sequence[Caller]) -> object:
        """The constant *route* hands *def_*'s *name* (today's route_constant), or UNSET."""
        if not route:
            return UNSET
        caller = route[0]
        arg = self.arguments(caller, def_).get(name)
        if arg is None or arg.how == "unknown":
            return UNSET
        expr = arg.expr if arg.how != "default" or arg.expr is not None else self.default(def_, name)
        if expr is None:
            return UNSET
        node = self.view._expr(expr)
        if not isinstance(node, ast.Name):
            if isinstance(node, ast.Constant):
                return self.view.constant_value(expr)
            shape = self.stand_ins.display_shape(expr)
            return shape if shape is not None else UNSET
        outer = caller.site.scope
        if arg.how != "default" and len(route) > 1 and isinstance(outer, DefKey) and node.id in self.params(outer):
            if self.bound_again(node.id, outer, route[1:]):
                return self.bound(node.id, outer, route[1:], self.statement_of(caller))
            return self.constant(node.id, outer, route[1:])
        return UNSET

    def bound_again(self, name: str, def_: DefKey, route: Sequence[Caller]) -> bool:
        """Whether *def_* may bind *name* again on *route* (today's bound_again): a ``del`` of it, or a binding again
        the route's constants do not rule out."""
        again = self.again(def_, name)
        if not again:
            return False
        if any(self.deleted(binding) for binding in again):
            return True
        constants = self._constants(def_, route, again)
        return any(not self.stand_ins.ruled_out(binding.stmt, def_, constants) for binding in again)

    def bound(self, name: str, def_: DefKey, route: Sequence[Caller], at: StmtKey) -> object:
        """What *name* holds at *at* when *route* binds it again (today's bound_on_route): the one binding the route's
        constants leave, with a value, above *at*, held by ifs alone and reached along the arms the constants take --
        a constant, a display shape, or a parameter never bound again read outward -- or UNSET."""
        again = self.again(def_, name)
        if not again or any(self.deleted(binding) for binding in again):
            return UNSET
        constants = self._constants(def_, route, again)
        running = [binding for binding in again if not self.stand_ins.ruled_out(binding.stmt, def_, constants)]
        if len(running) != 1:
            return UNSET
        binding = running[0]
        value = self.view.value_of(binding)
        if isinstance(value, ValueStop) or not binding.stmt.line < at.line or not self.held_by_ifs(binding.stmt, def_):
            return UNSET
        arms = list(self.stand_ins.arms_taken(def_, binding.stmt, constants) or [])
        try:
            reached = self.view.values_along(arms, at)
        except ArmsInconsistent:
            return UNSET
        if not any(one.write == binding and set(one.needs) <= set(arms) for one in reached.get(name, ())):
            return UNSET
        node = self.view._expr(value)
        if isinstance(node, ast.Constant):
            return self.view.constant_value(value)
        shape = self.stand_ins.display_shape(value)
        if shape is not None:
            return shape
        if isinstance(node, ast.Name) and node.id in self.params(def_) and not self.again(def_, node.id):
            return self.constant(node.id, def_, route)
        return UNSET

    # --- a parameter end read at a call (2.5) --------------------------------------------------------------------

    def argument_for(
        self, caller: Caller, callee: DefKey, parameter: str, steps: tuple[object, ...] = ()
    ) -> HandedAt:
        """What *caller* hands *callee*'s *parameter* (the shared parts' 2.5; ORIGIN's ``_argument``): a filled
        argument, read in the caller at the call's statement; a default only where it is a constant; else a stop.
        Each reader finds its parameter ends its own way and reads the expression its own way: this is the one step
        they share, where a callee's return reaches one of its parameters, directly or not."""
        if not _reaches(caller, callee):
            return HandedAt("spread", why=f"{parameter}: the call does not reach {callee.qualname}", steps=steps)
        try:
            arg = self.view.arguments_at(caller.site.site, callee, caller.via, launched=caller.launched).get(parameter)
        except ViewError as error:
            return HandedAt("spread", why=f"{parameter}: {error}", steps=steps)
        if arg is None or arg.expr is None or arg.how not in ("filled", "default"):
            return HandedAt("spread", why=parameter, steps=steps)
        if arg.how == "default":
            if isinstance(self.view._expr(arg.expr), ast.Constant):
                return HandedAt("default", arg.expr, steps=steps)
            return HandedAt("expression", why=ast.unparse(self.view._expr(arg.expr)), steps=steps)
        return HandedAt("filled", arg.expr, self.statement_of(caller), steps=steps)

    # --- the reads under them -----------------------------------------------------------------------------------

    def arguments(self, caller: Caller, def_: DefKey) -> dict[str, Arg]:
        """What *caller* hands *def_*'s parameters (11.3 ``arguments_at``, by the caller's *via*, as a launch where it
        is one); none where the views cannot bind the call, or where the call does not reach *def_*: arguments_at
        binds any call against the def it is given, so a route step that is no call into the def before it would read
        another call's arguments (the querier's detour, R154; the auditor's Q403) -- fail closed, so constant reads
        UNSET there."""
        if not _reaches(caller, def_):
            return {}
        try:
            return self.view.arguments_at(caller.site.site, def_, caller.via, launched=caller.launched)
        except ViewError:
            return {}

    def params(self, def_: DefKey) -> set[str]:
        return {param.name for param in self.view.params_of(def_)}

    def again(self, def_: DefKey, name: str) -> list[Binding]:
        """The bindings of *name* in *def_*'s own scope but the parameter's own (a ``del`` among them), in
        bindings_of's order; a fresh list each time.  bindings_of is read once per def and the answer kept per name
        (the auditor's Q388); the parameter test reads value_of on the asked name's bindings only, on its first ask,
        so a binding of another name that value_of cannot read raises nothing here, and one of this name raises on
        every ask, as before (Q389)."""
        found = self._again.get((def_, name))
        if found is None:
            by_name = self._by_name.get(def_)
            if by_name is None:
                by_name = {}
                for ref in self.view.bindings_of(def_):
                    by_name.setdefault(ref.binding.name, []).append(ref.binding)
                self._by_name[def_] = by_name
            found = []
            for binding in by_name.get(name, ()):
                value = self.view.value_of(binding)
                if not (isinstance(value, ValueStop) and value.kind == "parameter"):
                    found.append(binding)
            self._again[(def_, name)] = found
        return list(found)

    def default(self, def_: DefKey, name: str) -> Optional[Span]:
        return next((param.default for param in self.view.params_of(def_) if param.name == name), None)

    def deleted(self, binding: Binding) -> bool:
        value = self.view.value_of(binding)
        return isinstance(value, ValueStop) and value.kind == "deleted"

    def held_by_ifs(self, stmt: StmtKey, def_: DefKey) -> bool:
        """Every statement holding *stmt* up to its def is an ``if`` (today's _held_by_ifs); a binding that is none of
        the def's statements (a ``:=``) is not."""
        types = self._types.get(def_)
        if types is None:
            types = self._types[def_] = {ref.key: ref.stmt_type for ref in self.view.stmts_of(def_)}
        if stmt not in types:
            return False
        here = self.view.parent(stmt)
        while isinstance(here, Span) and here in types:
            if types[here] != _IF:
                return False
            here = self.view.parent(here)
        return True

    # --- the rule by binding (7.6a's design 3.4 / 4.2; built in 7.6a1, read by rules_out from 7.6a2's commit 1) -----

    def binding_env(self, def_: DefKey, route: Sequence[Caller], names: Optional[Sequence[str]] = None) -> HandedEnv:
        """The Env *route*'s constants give *def_* (spec v0.35's Env.value / Env.reaching): a parameter's own
        binding holds what the route hands it (:meth:`constant`), a binding again its value by :meth:`bound`'s
        forms, each only where it cannot change in place (:func:`_settled`; a list or set display stays unknown
        until NotNone, the design's commit 3); each read's reaching bindings are narrowed along the arms the
        parameters' constants take.  *names*: only these parameters' bindings are known (ORIGIN's run_calls asks
        for its own); all where None."""
        return HandedEnv(self, def_, route, names)

    def rules_out_by_binding(
        self, place: StmtKey, def_: DefKey, route: Sequence[Caller], *, names: Optional[Sequence[str]] = None
    ) -> bool:
        """Whether *route* rules *place* out, each test's Names read by their bindings (7.6a's design 1.6 / 3.4):
        :class:`~bamboo.codemap.core.decisions.PointStandIns`'s ruled_out over :meth:`binding_env`.  7.6a2's commit 1
        makes this :meth:`rules_out`."""
        return self.points.ruled_out(place, def_, self.binding_env(def_, route, names))

    @property
    def points(self) -> PointStandIns:
        found = getattr(self, "_points", None)
        if found is None:
            found = self._points = PointStandIns(self.view)
        return found

    def binding_value(self, binding: Binding, def_: DefKey, route: Sequence[Caller]) -> object:
        """What a binding again holds by :meth:`bound`'s forms -- a constant, a display's shape, a parameter never
        bound again read outward -- where it is held by ifs alone; UNSET for a ``del``, a binding with no value, or
        any other form."""
        if self.deleted(binding):
            return UNSET
        value = self.view.value_of(binding)
        if isinstance(value, ValueStop) or not self.held_by_ifs(binding.stmt, def_):
            return UNSET
        node = self.view._expr(value)
        if isinstance(node, ast.Constant):
            return self.view.constant_value(value)
        shape = self.stand_ins.display_shape(value)
        if shape is not None:
            return shape
        if isinstance(node, ast.Name) and node.id in self.params(def_) and not self.again(def_, node.id):
            return self.constant(node.id, def_, route)
        return UNSET

    def statement_of(self, caller: Caller) -> StmtKey:
        """The statement holding *caller*'s site: 8.3's ``statement_of``, one reading of it for every reader (the
        auditor's Q385) -- a call in a lambda is held by the statement holding the lambda, a decorator's by the
        statement it decorates.  It raises only where 8.3's does (ViewError: no statement holds the site), which no
        call site meets now that decorators are covered."""
        return self.view.statement_of(caller.site.site.span)

    def _constants(self, def_: DefKey, route: Sequence[Caller], bindings: Sequence[Binding]) -> dict[str, object]:
        """The route's constants for the parameters the bindings' tests read, gathered by :meth:`constant` alone
        (today's ``tested``) -- the ones that decide: they feed bound_again's and bound's ``ruled_out`` and
        ``arms_taken``, so only a value that cannot change in place is kept (:func:`_settled`; a list there could rule
        a binding again out and let a handed constant stand where the binding runs -- the querier's R149b)."""
        tested = sorted({one for binding in bindings for one in self.stand_ins.params_tested(binding.stmt, def_)})
        out: dict[str, object] = {}
        for one in tested:
            value = self.constant(one, def_, route)
            if value is not UNSET and _settled(value):
                out[one] = value
        return out


class HandedEnv(Env):
    """The Env of :meth:`Handed.binding_env`: values by binding, reaching narrowed per read."""

    def __init__(self, handed: Handed, def_: DefKey, route: Sequence[Caller], names: Optional[Iterable[str]]) -> None:
        self.handed = handed
        self.def_ = def_
        self.route = route
        self.names: Optional[frozenset[str]] = None if names is None else frozenset(names)
        view = handed.view
        self.own = Binding(view._span(view.node_of(def_)), "")
        self._values: dict[Binding, object] = {}
        self._params_only: Optional[HandedEnv] = None
        #: per read statement: the writes reaching it along the arms taken, or None where the views cannot say
        self._reached: dict[StmtKey, Optional[dict[Any, Any]]] = {}

    def _own(self, binding: Binding) -> bool:
        """Whether *binding* is a parameter's own (the def's statement binds it)."""
        return binding.stmt == self.own.stmt and binding.name in self.handed.params(self.def_)

    def value(self, key: Binding) -> object:
        if self.names is not None and key.name not in self.names:
            return NOT_KNOWN
        found = self._values.get(key)
        if found is None:
            if self._own(key):
                held = self.handed.constant(key.name, self.def_, self.route)
            elif key.name in self.handed.params(self.def_) and key in self.handed.again(self.def_, key.name):
                held = self.handed.binding_value(key, self.def_, self.route)
            else:
                held = UNSET
            found = self._values[key] = (
                Known(_point(held), "handed") if held is not UNSET and _settled(held) else NOT_KNOWN
            )
        return found

    def reaching(self, name: E.Name) -> Optional[list[Binding]]:
        """The bindings reaching the read on the arms the parameters' constants take, at the read's own statement
        (v0.35; never at the place); None where the views cannot say."""
        if name.span is None or not name.bindings:
            return None
        view = self.handed.view
        try:
            read = view.statement_of(name.span)
        except ViewError:
            return None
        if read not in self._reached:
            try:
                arms = self.handed.points.arms_taken(self.def_, read, self.params_only())
                self._reached[read] = dict(view.values_along(arms, read))
            except (ArmsInconsistent, ViewError):
                self._reached[read] = None
        reached = self._reached[read]
        if reached is None:
            return None
        writes = {one.write for one in reached.get(name.id, ()) if isinstance(one.write, Binding)}
        return [one for one in name.bindings if one in writes]

    def params_only(self) -> HandedEnv:
        """The parameters' own constants alone (what bound reads its arms by: today's ``_constants``)."""
        if self._params_only is None:
            self._params_only = _ParamsOnly(self.handed, self.def_, self.route, self.names)
        return self._params_only


class _ParamsOnly(HandedEnv):
    """A HandedEnv knowing only the parameters' own bindings, and narrowing nothing."""

    def value(self, key: Binding) -> object:
        return super().value(key) if self._own(key) else NOT_KNOWN

    def reaching(self, name: E.Name) -> Optional[list[Binding]]:
        return None


def _point(value: object) -> object:
    """A handed value as Point reads it: a display's shape as a Shape (its kind, its length)."""
    if isinstance(value, Displayed):
        return Shape(value.kind.__name__, len(value))
    return value
