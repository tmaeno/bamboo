"""What a route of calls hands a definition, and the statements its constants rule out: the shared parts' 2.2
(x13_cx/p225/design.md draft 3, R94's r1 and r3), one rule for the bind reader, ORIGIN's r3 and ``run_calls``; and a
parameter end read at a call: 2.5 (R94's r4), :meth:`Handed.argument_for`.

**The one gathering** (today's ``route_constant`` / ``bound_on_route`` / display shapes; the querier's ``run_calls``,
whose port this is).  For a route (:class:`~bamboo.codemap.core.view.Route`'s calls, innermost first; a single call
is the one-call route) and a parameter of the definition it reaches:

- a parameter the definition may bind again on the route (:meth:`Handed.bound_again`) is what the one binding the
  route leaves gives (:meth:`Handed.bound`): the bindings again ruled out and the arms taken by the route's Env read
  by binding (7.6a's cause (x): today's read the bindings' tests with the entry constants by bare name); it must sit
  above the read, be held by ``if`` s alone, and be reached along the arms taken, else nothing is said;
- else :meth:`Handed.constant`: the literal, or the default the innermost call leaves; a display read as a constant
  (``display_shape``); a bare name of the caller's own parameter followed outward along the route, a forwarder's
  binding again read the same way.

**The rule** (7.6a2's commit 1; 7.6a's design 1.6, 3.4, 4.2): a statement of the definition is ruled out for the
route where one of its guards (8.3 ``guards_of``) is decided against it by Point, each Name read by its bindings
(:meth:`Handed.binding_env`: a parameter's own binding holds what the route hands it, a binding again its value; each
read's reaching bindings narrowed along the arms taken).  Today's rule read the place's value of a parameter in every
test by bare name, also a test above a binding again (design 1.6).

**The decisions are core's** (:class:`~bamboo.codemap.core.decisions.PointStandIns`, over Expr and Point): the
stand-ins panda handed in until commit 1 are gone from here.  A display a route hands stays today's ``Displayed`` in
the values gathered (a reader prints it); the Env reads it as its Shape.

**One gathering for every reader.**  At the switch each reader kept today's range behind a parity mask (ORIGIN's
r3, the bind reader's r1); the measure step lifted both, every moved row read and attributed to its cause (the
auditor's Q376 / Q377, Q407 / Q408, under tmaeno's answer to the design's Q2), and the masks went with it: each
reader reads the full gathering, for the parameters a place tests, along the route it hands in.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from typing import Optional, Sequence

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.calls import Displayed
from bamboo.codemap.core.decisions import PointStandIns
from bamboo.codemap.core.evaluator import NOT_KNOWN, Env, Known, Shape
from bamboo.codemap.core.evaluator.run import EnvKey
from bamboo.codemap.core.flowview import (
    SCOPE_NOT_READ,
    UNSET,
    Arg,
    ArmsInconsistent,
    FlowView,
    ValueStop,
    ViewError,
)
from bamboo.codemap.core.keys import ArmKey, Binding, DefKey, Span, StmtKey
from bamboo.codemap.core.view import Caller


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


@dataclass(frozen=True, slots=True)
class Step:
    """Where :meth:`Handed.handed_step`'s walk stops, and why (7.6a's design A16; the auditor's R203).

    *kind*: ``no-route`` (the route is empty); ``no-argument`` (the views give no argument at this call: they cannot
    bind it, it does not reach the def, or there is no such parameter); ``unknown`` (a spread may fill it, or nothing
    does); ``spread`` (an argument no expression spells, or a default with none); ``argument`` (a filled argument not
    forwarded: a constant, a display, another expression, a name that is no parameter of the caller); ``default``
    (the def's default); ``route-end`` (a bare name of the caller's own parameter at the route's last call: the walk
    stopped because the route did -- no caller, or the hop cap -- not because the code hands an expression);
    ``bound-again`` (a forwarder whose outer parameter the rest of the route binds again before the call: *def_* /
    *name* are the outer's, *at* the forwarding statement, *rest* the route outward of it).  *index*: the stopping
    call's place in the route (0 innermost); *caller* that call; *def_* / *name*: the parameter at that step.

    *expr*, the one expression every reader reads (R205): the call's :class:`Arg` expression; for a ``default`` stop
    whose Arg spells none, :meth:`Handed.default`'s.  On pins s / d / j the two are the same span at every default
    stop (117 / 58 / 133 stops).  The forwarding test is the ast node's being an ``ast.Name``; the Expr builder makes
    a :class:`~bamboo.codemap.core.expr.Name` from that node only, so a reader testing the built Expr agrees."""

    kind: str
    index: int = 0
    caller: Optional[Caller] = None
    def_: Optional[DefKey] = None
    name: str = ""
    arg: Optional[Arg] = None
    expr: Optional[Span] = None
    at: Optional[StmtKey] = None
    rest: tuple[Caller, ...] = ()


#: The values a constant may be to decide a test, a rebinding or an arm (the auditor's Q397 / Q399, on the map's A397
#: and the querier's R149 / R150): ones that cannot change between the call handing them and the place they decide --
#: str, bytes, a number, bool, None, Ellipsis, and a tuple or frozenset of them, recursively; and a tuple display's
#: shape, which claims only its length.  A list, dict or set -- a value, a display, a display's shape -- or any other
#: object may be changed in place before the place with no binding of its name (``opts.append(1)`` before
#: ``if opts:``), so its value decides nothing.  The values gathered keep it, as what the route writes.  A list or
#: set display is handed to Point as its Shape all the same (7.6a2's commit 3; the design's 3.3 / A10, the auditor's
#: R215): Point reads a list or set Shape for identity and type alone -- ``is`` a singleton, equal to a tuple --
#: never its truth, length, items or equality with a list, and neither identity nor type changes in place.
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
#: A display's kind by its Shape's name, for the values gathered (today's Displayed).
_DISPLAY_KINDS: dict[str, type] = {"list": list, "tuple": tuple, "set": set}


def _reaches(caller: Caller, def_: DefKey) -> bool:
    """Whether *caller*'s site has a target at *def_* (in any of its outcomes): the call runs *def_*."""
    return any(target.def_ == def_ for outcome in caller.site.outcomes for target in outcome.targets)


class Handed:
    """The gathering and the rule over one :class:`FlowView`, its decisions read by core's PointStandIns."""

    def __init__(self, view: FlowView) -> None:
        self.view = view
        self.points = PointStandIns(view)
        self._types: dict[DefKey, dict[Span, str]] = {}
        #: Each def's bindings by name, bindings_of read once per def (the auditor's Q388): a FlowView does not
        #: change under its readers, so the answer depends on the view alone.
        self._by_name: dict[DefKey, dict[str, list[Binding]]] = {}
        #: again's answer per (def, name), filled on the name's first ask (the auditor's Q389: value_of may raise, so
        #: the parameter test runs only on the asked name's bindings, as before).
        self._again: dict[tuple[DefKey, str], list[Binding]] = {}
        #: binding_env's answer per (def, route): its values and its reached writes depend on those alone, not on the
        #: place asked, so a route's places share them (commit 1's time)
        self._envs: dict[tuple[DefKey, tuple[Caller, ...]], HandedEnv] = {}

    # --- the rule -----------------------------------------------------------------------------------------------

    def rules_out(self, place: StmtKey, def_: DefKey, route: Sequence[Caller]) -> bool:
        """Whether *route* rules *place* out: one of its guards decided against it, each Name read by its bindings
        (:meth:`binding_env`) -- a fact of the route, on every parameter.  The route is read inside, so no call
        carries a route and values that disagree (the auditor's Q385 reason, kept); no reader restricts the
        parameters it knows (the auditor's R189 1: a restriction could only lose sound rulings -- the querier's
        C2_NONE, where a parameter not tested at the place decides a binding again that is)."""
        return self.points.ruled_out(place, def_, self.binding_env(def_, route))

    def handed_constants(
        self, def_: DefKey, names: Sequence[str], route: Sequence[Caller], *, at: StmtKey
    ) -> dict[str, object]:
        """The constants *route* hands *def_*'s parameters *names* where *at* reads them (``run_calls``' gathering)."""
        own = self.params(def_)
        out: dict[str, object] = {}
        for name in names:
            if name not in own:
                continue
            if self.bound_again(name, def_, route, at=at):
                value = self.bound(name, def_, route, at)
            else:
                value = self.constant(name, def_, route)
            if value is UNSET:
                continue
            out[name] = value
        return out

    # --- the gathering (the querier's run_calls steps; today's route_constant / bound_on_route) -------------

    def constant(self, name: str, def_: DefKey, route: Sequence[Caller]) -> object:
        """The constant *route* hands *def_*'s *name* (today's route_constant), or UNSET: :meth:`handed_step`'s stop
        read as a value -- a binding again's by :meth:`bound`; an argument's or a default's where it is a constant
        (its value) or a list / tuple / set display (its Displayed); anything else UNSET."""
        step = self.handed_step(name, def_, route)
        if step.kind == "bound-again":
            assert step.def_ is not None and step.at is not None
            return self.bound(step.name, step.def_, step.rest, step.at)
        if step.kind in ("argument", "default") and step.expr is not None:
            node = self.view._expr(step.expr)
            if isinstance(node, ast.Constant):
                return self.view.constant_value(step.expr)
            if not isinstance(node, ast.Name):
                shape = self._display(step.expr)
                return shape if shape is not None else UNSET
        return UNSET

    def handed_step(self, name: str, def_: DefKey, route: Sequence[Caller]) -> Step:
        """Where *def_*'s *name* is handed along *route*, walked outward from its innermost call (7.6a's design A16;
        the auditor's R203): at each call, the argument it hands the parameter (11.3 arguments_at); where that is a
        bare name of the caller's own parameter and the route goes on, the walk moves out to it -- unless the rest
        of the route binds it again before the forwarding call (:meth:`bound_again` at that statement).  The one
        walk both readers read: constant as a value, the querier's written as its record's spelling."""
        if not route:
            return Step("no-route", def_=def_, name=name)
        index = 0
        while True:
            caller = route[index]
            arg = self.arguments(caller, def_).get(name)
            if arg is None:
                return Step("no-argument", index, caller, def_, name)
            if arg.how == "unknown":
                return Step("unknown", index, caller, def_, name, arg)
            expr = arg.expr if arg.how != "default" or arg.expr is not None else self.default(def_, name)
            if expr is None:
                return Step("spread", index, caller, def_, name, arg)
            kind = "default" if arg.how == "default" else "argument"
            node = self.view._expr(expr)
            outer = caller.site.scope
            if kind == "argument" and isinstance(node, ast.Name) and isinstance(outer, DefKey) \
                    and node.id in self.params(outer):
                rest = tuple(route[index + 1:])
                if not rest:
                    return Step("route-end", index, caller, def_, name, arg, expr)
                forwarding = self.statement_of(caller)
                if self.bound_again(node.id, outer, rest, at=forwarding):
                    return Step("bound-again", index, caller, outer, node.id, arg, expr, forwarding, rest)
                def_, name, index = outer, node.id, index + 1
                continue
            return Step(kind, index, caller, def_, name, arg, expr)

    def bound_again(self, name: str, def_: DefKey, route: Sequence[Caller], *, at: StmtKey) -> bool:
        """Whether *def_* may bind *name* again on *route* before *at* reads it: a ``del`` of it, or a binding again
        the route's Env, read by binding, does not rule out (cause (x) fixed), among those that may reach *at*.

        *at* is required (cause (xv), the auditor's R200): a binding again that reaches *at* on no way cannot change
        what *at* reads -- today's question asked "anywhere".  The reach is static, every way open
        (``values_along([], at, local=name)``, spec v0.40), and the route's arms would change no answer: this is an
        existence test that already rules each binding again out by the route's Env; a binding on an arm the route
        does not take is ruled out by its own guard (the enclosing ``if`` is one); and a binding killed along the
        arms taken is killed by another binding again or a ``del``, which then reaches *at*.  Where the views cannot
        say (ViewError), every binding again is kept: today's answer (fail closed)."""
        if self.view.rebinds_nonlocal(def_, name):
            return True  # a nested scope rebinds it by nonlocal: a write the view leaves out (step 5a-3; R620)
        again = self.again(def_, name)
        if not again:
            return False
        try:
            reached = self.view.values_along([], at, local=name).get(name, ())
            if any(one.stop == SCOPE_NOT_READ for one in reached):
                return True  # the scope stop: the view cannot say which writes reach (R620; never "none reach")
            reaching = {one.write for one in reached}
            again = [binding for binding in again if binding in reaching]
        except ViewError:
            pass  # fail closed: every binding again counts, as before at
        if not again:
            return False
        if any(self.deleted(binding) for binding in again):
            return True
        env = self.binding_env(def_, route)
        return any(not self.points.ruled_out(binding.stmt, def_, env) for binding in again)

    def bound(self, name: str, def_: DefKey, route: Sequence[Caller], at: StmtKey) -> object:
        """What *name* holds at *at* when *route* binds it again (today's bound_on_route, read by binding): the one
        binding the route's Env leaves running, with a value, above *at*, held by ifs alone and reached along the arms
        the Env takes -- a constant, a display shape, or a parameter never bound again read outward -- or UNSET."""
        again = self.again(def_, name)
        if not again or any(self.deleted(binding) for binding in again):
            return UNSET
        env = self.binding_env(def_, route)
        running = [binding for binding in again if not self.points.ruled_out(binding.stmt, def_, env)]
        if len(running) != 1:
            return UNSET
        binding = running[0]
        value = self.view.value_of(binding)
        if isinstance(value, ValueStop) or not binding.stmt.line < at.line or not self.held_by_ifs(binding.stmt, def_):
            return UNSET
        arms = self.points.arms_taken(def_, binding.stmt, env)
        try:
            reached = self.view.values_along(arms, at)
        except ArmsInconsistent:
            return UNSET
        if not any(one.write == binding and set(one.needs) <= set(arms) for one in reached.get(name, ())):
            return UNSET
        return self.binding_value(binding, def_, route)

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

    @property
    def raised(self) -> Counter[str]:
        """The raised Reasons its rule and gathering met, by detail (decision 9's count; PointStandIns.raised)."""
        return self.points.raised

    def binding_env(self, def_: DefKey, route: Sequence[Caller]) -> HandedEnv:
        """The Env *route*'s constants give *def_* (spec v0.35's Env.value / Env.reaching): a parameter's own
        binding holds what the route hands it (:meth:`constant`), a binding again its value by :meth:`bound`'s
        forms, each only where it cannot change in place (:func:`_settled`) or is a display (its Shape: a list or
        set Shape decides identity and type only, from commit 3); each read's reaching bindings are narrowed
        along the arms the parameters' constants take.  One per (def, route), kept: a route's places share it."""
        key = (def_, tuple(route))
        found = self._envs.get(key)
        if found is None:
            found = self._envs[key] = HandedEnv(self, def_, route)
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
        shape = self._display(value)
        if shape is not None:
            return shape
        if isinstance(node, ast.Name) and node.id in self.params(def_) and not self.again(def_, node.id):
            return self.constant(node.id, def_, route)
        return UNSET

    def _display(self, expr: Span) -> Optional[Displayed]:
        """A display at *expr* as the values gathered keep it -- today's ``Displayed`` (its kind and length; a reader
        prints it) -- from PointStandIns' Shape; None for any other expression."""
        shape = self.points.display_shape(expr)
        return Displayed(shape.length, _DISPLAY_KINDS[shape.kind]) if shape is not None else None

    def statement_of(self, caller: Caller) -> StmtKey:
        """The statement holding *caller*'s site: 8.3's ``statement_of``, one reading of it for every reader (the
        auditor's Q385) -- a call in a lambda is held by the statement holding the lambda, a decorator's by the
        statement it decorates.  It raises only where 8.3's does (ViewError: no statement holds the site), which no
        call site meets now that decorators are covered."""
        return self.view.statement_of(caller.site.site.span)


class HandedEnv(Env):
    """The Env of :meth:`Handed.binding_env`: values by binding, reaching narrowed per read."""

    def __init__(self, handed: Handed, def_: DefKey, route: Sequence[Caller]) -> None:
        self.handed = handed
        self.def_ = def_
        self.route = route
        view = handed.view
        self.own = Binding(view._span(view.node_of(def_)), "")
        self._values: dict[Binding, object] = {}
        self._params_only: Optional[HandedEnv] = None
        #: per read statement: the arms the parameters' constants take above it; per (read statement, name): the
        #: writes of that name reaching it along them, or None where the views cannot say
        self._arms: dict[StmtKey, list[ArmKey]] = {}
        self._reached: dict[tuple[StmtKey, str, tuple[Binding, ...]], Optional[list[Binding]]] = {}

    def _own(self, binding: Binding) -> bool:
        """Whether *binding* is a parameter's own (the def's statement binds it)."""
        return binding.stmt == self.own.stmt and binding.name in self.handed.params(self.def_)

    def value(self, key: EnvKey) -> object:
        if not isinstance(key, Binding):
            return NOT_KNOWN  # bindings only: any other key is not this Env's to supply (spec v0.43.3)
        found = self._values.get(key)
        if found is None:
            if self._own(key):
                held = self.handed.constant(key.name, self.def_, self.route)
            elif key.name in self.handed.params(self.def_) and key in self.handed.again(self.def_, key.name):
                held = self.handed.binding_value(key, self.def_, self.route)
            else:
                held = UNSET
            found = self._values[key] = (
                Known(_point(held), "handed")
                if held is not UNSET and (_settled(held) or isinstance(held, Displayed))
                else NOT_KNOWN
            )
        return found

    def reaching(self, name: E.Name) -> Optional[list[Binding]]:
        """The bindings reaching the read on the arms the parameters' constants take, at the read's own statement
        (v0.35; never at the place); None where the views cannot say, and where one binding reaches the read at all:
        narrowing a lone writer can only drop it, and where the read runs it reads that binding -- where it does not,
        its guard decides no run of the place -- so its value stands (values_along is read only where two or more
        bindings reach).  The same holds where bound's arms_taken reads it, every ``if`` above a binding: an ``if``
        whose test does not run on the route lies on no real path, so an arm claimed for it drops none in
        values_along, and bound takes a binding only where each ``if`` holding it is claimed, each read where its
        test runs (held by ifs alone; the auditor's R188)."""
        if name.span is None or len(name.bindings) < 2:
            return None
        view = self.handed.view
        try:
            read = view.statement_of(name.span)
        except ViewError:
            return None
        key = (read, name.id, tuple(name.bindings))
        if key not in self._reached:
            try:
                arms = self._arms.get(read)
                if arms is None:
                    arms = self._arms[read] = self.handed.points.arms_taken(self.def_, read, self.params_only())
                # the one local the read asks of (values_along's *local*: no other name, no chain key), through the
                # shared part: None on a ViewError or the scope stop (step 5a-3; R620)
                self._reached[key] = view.reaching_bindings(arms, read, name.id, name.bindings)
            except (ArmsInconsistent, ViewError):
                self._reached[key] = None
        return self._reached[key]

    def params_only(self) -> HandedEnv:
        """The parameters' own constants alone (what bound reads its arms by: today's ``_constants``)."""
        if self._params_only is None:
            self._params_only = _ParamsOnly(self.handed, self.def_, self.route)
        return self._params_only


class _ParamsOnly(HandedEnv):
    """A HandedEnv knowing only the parameters' own bindings, and narrowing nothing."""

    def value(self, key: EnvKey) -> object:
        return super().value(key) if isinstance(key, Binding) and self._own(key) else NOT_KNOWN

    def reaching(self, name: E.Name) -> Optional[list[Binding]]:
        return None


def _point(value: object) -> object:
    """A handed value as Point reads it: a display's shape as a Shape (its kind, its length)."""
    if isinstance(value, Displayed):
        return Shape(value.kind.__name__, len(value))
    return value
