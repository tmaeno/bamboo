"""The statements each call runs, written at build time, and what fills their binds, read at read time (the map's
7.5 increment; design x13_cx/p224/design.md draft 6).

- **Build time** (:func:`statement_records`): every call that runs a statement, each text it runs read as a
  :class:`~bamboo.codemap.sql.statement.Statement`, and the call's run record: its statements, the statements of its
  function each text's pieces passed through on their way to the call (the arms a text is built on), and whether the
  texts are every one the call runs.  A text that is one literal -- the statement argument a string, or a name whose
  reaching writes are each one -- is read through the core views; the rest through the rebuilt renderings
  (``panda.renderedtexts``, since 7.6b's switch (1)).
- **Read time** (:class:`BindReader`): what fills a bind of one statement, for the per-call fold -- the writes
  reaching the call along the statement's arms (``values_along``), a bare local followed to its binding and a
  parameter to every call's argument (``arguments_at``), and the settle of what they end at (panda.settle's
  ``point_settle``, since 7.6b's switch (2)).  None of it is put in the record.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence, Union

from bamboo.codemap.core.callsites import CallSite
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.flowview import (
    SCOPE_NOT_READ,
    ArmsInconsistent,
    FlowView,
    Reached,
    ValueStop,
    ViewError,
)
from bamboo.codemap.core.handed import Handed
from bamboo.codemap.core.keys import (
    ArmKey,
    Binding,
    DefKey,
    Module,
    SiteKey,
    Span,
    StmtKey,
)
from bamboo.codemap.core.view import Caller, Callers
from bamboo.codemap.panda.inlists import Listed
from bamboo.codemap.sql import keys as sql_keys
from bamboo.codemap.sql.statement import Piece, Statement, TextSpan, read_statement
from bamboo.codemap.sql.view import Bound

_BLANKS = re.compile(r"\s+")
#: values_along's stops after which a call or a scope may have changed a local where no write line shows it: rule 6's
#: call-may-change, and the scope stop (a lambda / comprehension, a nonlocal rebind; step 5a-3, R620) -- no write line.
_MAY_CHANGE = ("call-may-change", SCOPE_NOT_READ)


class StatementRun:
    """One call's run record: what the rebuilt renderings (or the core views, for a literal) say the call runs."""

    def __init__(
        self, site: SiteKey, statements: list[sql_keys.StatementKey], via: dict, complete: bool, source: str
    ) -> None:
        self.site = site
        self.statements = statements
        self.via = via
        self.complete = complete
        self.source = source
        #: v0.45.11 (M2 step 5): the keys of the deferred puts this run runs, in its key list's order (panda.bulktie);
        #: empty for a run of its own text only.
        self.runs_deferred: tuple[str, ...] = ()
        #: M2b step 8 (panda.sqlqueue): the topics of the queues this run runs, where it is a queue's runner;
        #: empty otherwise.
        self.runs_queued: tuple[str, ...] = ()


def _arms(view: FlowView, via: Iterable[StmtKey]) -> list[ArmKey]:
    """The arms the statements a text passed through sit in: the arms a run of that text takes."""
    found: dict[ArmKey, None] = {}
    for statement in via:
        for arm in view.arms_of(statement):
            found[arm.key] = None
    return list(found)


#: A read of a parameter: where it is read, its function, and the walk's own chain of calls from that function
#: outward so far, innermost first (the route the shared parts' 2.2 rules it out along, for the parameters the read's
#: place tests; the auditor's Q372 / Q380: r1 passes its own walk's chain, not 2.3's routes).
_Guard = tuple[Span, DefKey, tuple[Caller, ...]]


class _Handed:
    """The views end here: the expression is the settle's to value."""


_HANDED = _Handed()


@dataclass(frozen=True)
class _AtCall:
    """The call a walk valuing its callee's returns came in by (the shared parts' 2.5): a parameter end of *callee*
    is read at *site* -- what that call hands it --, not over every caller.  *steps*: the reader's steps still to take,
    where the return held no display to take them in (a parameter returned as it is); *outer*: the walk's own call one
    level out, the one the argument is read under."""

    site: SiteKey
    callee: DefKey
    steps: tuple[object, ...]
    outer: Optional["_AtCall"]


class BindReader:
    """What fills a bind of a statement one call runs, read over the rebuilt views, the settle valuing what they end
    at (Q4; the auditor's Q304 boundary).

    *settle*: ``(expression, the function holding it) -> [values.Handed]`` -- since switch (2), panda.settle's
    ``point_settle``, Point over the settle Env on a view keyed by the same supplies (``panda.settle.bind_reader``
    builds the reader so).  *callers*: the calls into a definition and whether they are every one
    (``Sites.callers_of``, the shared parts' 2.1).  *handed*: the constants a route hands and what they rule out (the
    shared parts' 2.2), read whole since the measure step: for the parameters a read's place tests, through a binding
    again on the route.  The answer is the values, or ``None`` where one way in is not known (today's ``known``: the
    rest would read as every value)."""

    def __init__(
        self,
        view: FlowView,
        settle: Callable[[ast.expr, ast.AST], list[Any]],
        callers: Callable[[DefKey], Callers],
        in_lists: Callable[[Span], dict[str, Listed]],
        handed: Optional[Handed] = None,
        element: Optional[Callable[[Span, tuple[object, ...]], Optional[Span]]] = None,
        callees: Optional[Callable[[SiteKey], Optional[Sequence[DefKey]]]] = None,
    ) -> None:
        self.view = view
        self.settle = settle
        #: The calls into a definition and whether they are every one: ``Sites.callers_of`` (the shared parts' 2.1).
        self.callers = callers
        #: The IN-list placeholders panda hands in (panda.inlists.InLists: the bind a helper call makes and the list
        #: expression filling it, by its Span), for the function holding a call (by the call's statement).
        self.in_lists = in_lists
        #: The constants a route of calls hands and the statements they rule out (core.handed, the shared parts'
        #: 2.2); None reads no rule-out.
        self.handed = handed
        #: The element of a display that an unpacked target's steps name: core's
        #: ``PointStandIns.display_element`` (spec v0.27; 7.6a2's commit 2), as its builder injects it.
        self.element = element
        #: The definitions a call runs where the CallSite records place every way it goes; None or empty where they
        #: do not (a call into the outside, one not placed).
        self.callees = callees
        self._through_parameter = False
        #: values_along at a statement along given arms, and the statement holding a span: each read once (a run's
        #: binds and conditions entries, and every walk through a parameter, ask them again).
        self._along: dict[tuple[tuple[ArmKey, ...], Span], dict] = {}
        self._statements: dict[Span, StmtKey] = {}
        #: What each kind of value needed, for the report (the auditor's Q301 3, Q304 2-3).
        self.counts: dict[str, int] = {}

    def _count(self, kind: str) -> None:
        self.counts[kind] = self.counts.get(kind, 0) + 1

    def bound(self, run: StatementRun, statement: Statement, bind: str) -> Optional[Bound]:
        """What fills *bind* of *statement* at *run*'s call: the fold's ``bound``."""
        at = self._statement(run.site.span)
        listed = self.in_lists(at).get(bind)
        if listed is not None:
            self._count("in-list")
            self._through_parameter = False
            found = self._value(self.view._expr(listed.values), listed.values, frozenset())
            if found is None:
                return None
            return Bound(tuple(found), stated=not self._through_parameter)
        found = self.values(run, statement, bind)
        return None if found is None else Bound(tuple(found))

    def _writes(self, run: StatementRun, statement: Statement, bind: str) -> Optional[list[Reached]]:
        """The writes of *bind* reaching the call along *statement*'s arms: of the chain key under the bind map's
        name; None where the map is no name (a display written into the call, or anything else)."""
        at = self._statement(run.site.span)
        arms = _arms(self.view, run.via.get(statement.key, ()))
        held = self._values_along(arms, at)
        call = self.view._expr(run.site.span)
        assert isinstance(call, ast.Call)
        argument = call.args[1] if len(call.args) >= 2 else None
        if not isinstance(argument, ast.Name):
            return None
        return [
            one
            for key, ones in held.items()
            if not isinstance(key, str) and key[0].name == argument.id and key[1] == (bind,)
            for one in ones
        ]

    def lines(self, run: StatementRun, statement: Statement, bind: str) -> list[int]:
        """The lines of the writes filling *bind* for *statement* (today's ``@<line>`` seeds of a conditions entry):
        the chain key's reaching writes along the statement's arms.  None for a bind map written into the call, as
        today's seeds name none.  For an IN-list placeholder no write of the map fills -- the map is the helper's own,
        or the list is numbered by hand --, the line of the statement making it (today's ``sql.bound_values``); not
        where a call that may change the map reaches, since the views list no key such a call writes and the key may
        be one (the auditor's Q327 4).  A call that may change the map (rule 6's stop) is no seed: the seeds name the
        known fills only, as today's do, so they are not every write that may fill the bind (the auditor's Q322 3)."""
        writes = self._writes(run, statement, bind)
        if writes is None:
            return []
        if not writes:
            listed = self.in_lists(self._statement(run.site.span)).get(bind)
            if listed is not None and not self._map_may_change(run, statement):
                return [listed.site.line]
        return sorted(
            {
                (one.write.stmt if isinstance(one.write, Binding) else one.write).line
                for one in writes
                if one.stop not in _MAY_CHANGE
            }
        )

    def _map_may_change(self, run: StatementRun, statement: Statement) -> bool:
        """Whether a call that may change the run's bind map (rule 6's stop) reaches the call along *statement*'s
        arms, on any key the views list for the map.  Two residues, each losing a seed, never giving a wrong one: a
        map with no listed key shows no such call; and a runner's stop sits on its RETURNING ... INTO keys only
        (spec v0.29 / v0.30), yet counts here for a placeholder it cannot write (the auditor's Q328 3)."""
        call = self.view._expr(run.site.span)
        argument = call.args[1] if isinstance(call, ast.Call) and len(call.args) >= 2 else None
        if not isinstance(argument, ast.Name):
            return False
        held = self._values_along(_arms(self.view, run.via.get(statement.key, ())), self._statement(run.site.span))
        return any(
            one.stop in _MAY_CHANGE
            for key, ones in held.items()
            if not isinstance(key, str) and key[0].name == argument.id
            for one in ones
        )

    def values(self, run: StatementRun, statement: Statement, bind: str) -> Optional[list[str]]:
        """What fills *bind* at *run*'s call, its map read along *statement*'s arms: a display written into the call
        by its entry; a named map by the writes of its chain key reaching the call.  Not known where none reaches:
        what the map holds under the key then comes through the map's own binding -- a comprehension, a copy, a
        call's result -- which the views do not read."""
        call = self.view._expr(run.site.span)
        assert isinstance(call, ast.Call)
        if len(call.args) < 2:
            return []
        argument = call.args[1]
        if isinstance(argument, ast.Dict):
            at = self._statement(run.site.span)
            given = [value for key, value in zip(argument.keys, argument.values, strict=True)
                     if isinstance(key, ast.Constant) and key.value == bind]  # fmt: skip
            return self._expressions([(one, at) for one in given])
        writes = self._writes(run, statement, bind)
        if writes is None:
            return None
        if not writes:
            self._count("no write")
            self._count("unsettled")
            return None
        return self._reached(writes)

    def _reached(self, writes: list[Reached]) -> Optional[list[str]]:
        expressions: list[tuple[ast.expr, Span]] = []
        for reached in writes:
            if reached.value is None or reached.selected_by is not None:
                self._count(f"stop:{reached.stop or 'selected'}")
                self._count("unsettled")
                return None
            expressions.append((self.view._expr(reached.value), reached.value))
        return self._expressions(expressions)

    def _expressions(self, expressions: list[tuple[ast.expr, Span]]) -> Optional[list[str]]:
        found: list[str] = []
        for node, at in expressions:
            got = self._value(node, at, frozenset())
            if got is None:
                return None
            found.extend(one for one in got if one not in found)
        return found

    def _value(
        self,
        node: ast.expr,
        at: Span,
        seen: frozenset[object],
        guards: tuple[_Guard, ...] = (),
        call: Optional[_AtCall] = None,
    ) -> Optional[list[str]]:
        """What *node* (at *at*) holds, as far as the rebuilt views reach it, the settle valuing what they end at
        (Q4; the auditor's Q304 and Q322):

        - a bare local: each binding reaching it, followed and joined (today's union), unknown where one is unknown --
          a binding's value followed on, a parameter to its callers' arguments (:meth:`_parameter`), an unpacked
          target to the element its steps name (spec v0.27, core's ``PointStandIns.display_element``); a
          binding the views end at otherwise (a loop target, a handler's name) hands the name to the settle;
        - inside a callee whose returns are valued for one call (*call*), a parameter of that callee: what that call
          hands it (:meth:`_at_call`, the shared parts' 2.5), not what every caller does; steps still to take (a
          parameter returned as it is to a target unpacking the call) go with the walk to that end and to nothing
          else;
        - a call: the settle's where Point reads the call itself (today's library tests on known strings: re.search /
          match / fullmatch, re.sub, startswith / endswith); else, where the CallSite records place it, each return
          of each callee (``returns_of``) valued in the callee and joined.  A method returning a fresh dict gives a
          Mapping, which the settle spells as nothing; it gives a value under a subscript, below;
        - anything else: the settle's (a subscript of a Mapping by a decided key among them).

        A binding and a callee are followed once along one walk, so a function handing its own parameter on to
        itself, or returning its own call, ends."""
        if call is not None and call.steps and not isinstance(node, ast.Name):
            # Steps still to take end at a parameter or nowhere: any other end would value the whole, not the element.
            self._count("unsettled")
            return None
        if isinstance(node, ast.Name):
            followed = self._followed(node, at, seen, guards, call)
            if not isinstance(followed, _Handed):
                return followed
            if call is not None and call.steps:
                self._count("unsettled")
                return None
        func = self.view._enclosing_scope(self.view._stmt(self._statement(at)))
        handed = self.settle(node, func)
        if handed and not any(one.unknown for one in handed):
            self._count("constant" if isinstance(node, ast.Constant) else "evaluated")
            return [one.value for one in handed]
        if isinstance(node, ast.Call):
            returned = self._returned(node, seen, outer=call)
            if not isinstance(returned, _Handed):
                return returned
        self._count("unsettled")
        return None

    def _followed(
        self,
        node: ast.Name,
        at: Span,
        seen: frozenset[object],
        guards: tuple[_Guard, ...] = (),
        call: Optional[_AtCall] = None,
    ) -> Union[Optional[list[str]], _Handed]:
        bindings = self._bindings(node, at)
        if not bindings:
            return _HANDED
        found: list[str] = []
        for binding in bindings:
            if binding in seen:
                self._count("unsettled")
                return None
            walk = seen | {binding}
            value = self.view.value_of(binding)
            if isinstance(value, Span):
                got = self._value(self.view._expr(value), value, walk, call=call)
            elif isinstance(value, ValueStop) and value.kind == "parameter":
                if call is not None and self.view._scope_key(self.view._stmt(binding.stmt)) == call.callee:
                    got = self._at_call(binding, call, walk, self._statement(at), guards)
                elif call is not None and call.steps:
                    self._count("unsettled")
                    return None
                else:
                    got = self._parameter(binding, walk, self._statement(at), guards)
            elif call is not None and call.steps:
                self._count("unsettled")
                return None
            elif isinstance(value, ValueStop) and value.kind == "unpacked" and self.element is not None:
                if value.value is None or value.steps is None:
                    return _HANDED
                element = self.element(value.value, value.steps)
                unpacked = self.view._expr(value.value)
                if element is not None:
                    self._count("unpacked")
                    got = self._value(self.view._expr(element), element, walk, call=call)
                elif isinstance(unpacked, ast.Call):
                    through = self._returned(unpacked, walk, value.steps, call)
                    if isinstance(through, _Handed):
                        return _HANDED
                    got = through
                else:
                    return _HANDED
            else:
                return _HANDED
            if got is None:
                return None
            found.extend(one for one in got if one not in found)
        return found

    def _returned(
        self,
        node: ast.Call,
        seen: frozenset[object],
        steps: tuple[object, ...] = (),
        outer: Optional[_AtCall] = None,
    ) -> Union[Optional[list[str]], _Handed]:
        """Each return of each callee the CallSite records place the call at, valued in the callee and joined -- or,
        for a target unpacking the call's result, the element *steps* name in each return (display_element over the
        returned display, spec v0.27; the auditor's Q324 3).  Where the walk from a return reaches a parameter of the
        callee, it is read at this call (:meth:`_at_call`, the shared parts' 2.5), the steps with it where the return
        held no display to take them in; *outer* is the call the walk at *node* came in by.  Not known where a callee
        may run off its end or returns bare, a return holds no display element at the steps and reaches no parameter
        as it is, or one value is not known."""
        site = SiteKey(self.view._span(node), "call")
        callees = self.callees(site) if self.callees is not None else None
        if not callees:
            return _HANDED
        found: list[str] = []
        for def_ in callees:
            if def_ in seen:
                self._count("unsettled")
                return None
            try:
                exits = self.view.exits_of(def_)
                returns = self.view.returns_of(def_)
            except ViewError:
                return _HANDED
            if any(one.exit.kind == "fall_off" for one in exits) or not returns:
                self._count("unsettled")
                return None
            for returned in returns:
                value = returned.value
                pending: tuple[object, ...] = ()
                if value is not None and steps:
                    element = self.element(value, steps) if self.element is not None else None
                    if element is None and self.handed is not None:
                        pending = steps
                    else:
                        value = element
                if value is None:
                    self._count("unsettled")
                    return None
                # The callee's parameter ends are read at this call (2.5) where the reader has the shared parts.
                at_call = _AtCall(site, def_, pending, outer) if self.handed is not None else None
                got = self._value(self.view._expr(value), value, seen | {def_}, call=at_call)
                if got is None:
                    return None
                found.extend(one for one in got if one not in found)
        self._count("unpacked returned" if steps else "returned")
        return found

    def _at_call(
        self,
        binding: Binding,
        call: _AtCall,
        seen: frozenset[object],
        read: Span,
        guards: tuple[_Guard, ...] = (),
    ) -> Optional[list[str]]:
        """A parameter end of the callee *call* came in by, where *read* reads it, read at that call (the shared parts'
        2.5, ``Handed.argument_for``; ORIGIN's ``_argument``): a filled argument valued in the caller, a default that
        is a constant, or the element the steps still to take name of either (a display, or a call's returns).  Not
        known where 2.5 stops (a spread, a default that is no constant), the call is none of the callee's callers
        (``Sites.callers_of``: a send, a site of another kind), or the steps name no element.

        r1's rule at the read is kept (the auditor's Q383): a call whose constant -- its argument or the default it
        leaves -- rules out *read*, or a read further in that *guards* name, hands nothing (``[]``: under this call
        the read is not reached), as :meth:`_parameter` passes such a call over; and a bare name the call hands on
        takes the guards with it, each chain one call longer, as there."""
        assert self.handed is not None
        caller = next((one for one in self.callers(call.callee).calls if one.site.site == call.site), None)
        if caller is None:
            self._count("no caller at the call")
            self._count("unsettled")
            return None
        handed = self.handed.argument_for(caller, call.callee, binding.name, call.steps)
        if handed.how not in ("filled", "default") or handed.expr is None:
            self._count("unsettled")
            return None
        mine: _Guard = (read, call.callee, ())
        if self._rules_out((mine, *guards), caller):
            self._count("ruled-out at the call")
            return []
        self._count("at the call")
        expr: Span = handed.expr
        onward = (
            tuple((r, d, (*chain, caller)) for r, d, chain in (mine, *guards))
            if handed.how == "filled" and not handed.steps and isinstance(self.view._expr(expr), ast.Name)
            else ()
        )
        if handed.steps:
            element = self.element(expr, handed.steps) if self.element is not None else None
            node = self.view._expr(expr)
            if element is None and handed.how == "filled" and isinstance(node, ast.Call):
                through = self._returned(node, seen, handed.steps, call.outer)
                if isinstance(through, _Handed):
                    self._count("unsettled")
                    return None
                return through
            if element is None:
                self._count("unsettled")
                return None
            expr = element
        # A filled argument is read in the caller, under the call the caller's own walk came in by.
        return self._value(
            self.view._expr(expr), expr, seen, onward, call=call.outer if handed.how == "filled" else None
        )

    def _held(self, statement: Span) -> dict:
        """values_along with no arm forced at *statement*."""
        return self._values_along([], statement)

    def _rules_out(self, guards: Sequence[_Guard], caller: Caller) -> bool:
        """Whether *caller* never runs any read *guards* name -- the read itself, and each read further in that the
        parameter is handed on to as it is --: each read's constants along its chain out to *caller*, for the
        parameters its place tests, decide a test against it (the shared parts' 2.2, whole: the measure step lifted
        parity scaffold and the read's own name alone -- the auditor's Q407; on the pins it rules out more calls,
        never a call that reaches the read)."""
        return self.handed is not None and any(
            self.handed.rules_out(read, def_, (*chain, caller)) for read, def_, chain in guards
        )

    def _values_along(self, arms: Sequence[ArmKey], at: StmtKey) -> dict:
        """values_along at *at* along *arms* (with none forced where they cannot all be taken), once per pair."""
        key = (tuple(arms), at)
        held = self._along.get(key)
        if held is None:
            try:
                held = self.view.values_along(arms, at)
            except ArmsInconsistent:
                held = self.view.values_along([], at)
            self._along[key] = held
        return held

    def _statement(self, span: Span) -> StmtKey:
        """The statement holding *span* (``statement_of``), once per span."""
        found = self._statements.get(span)
        if found is None:
            found = self._statements[span] = self.view.statement_of(span)
        return found

    def _bindings(self, node: ast.Name, at: Span) -> list[Binding]:
        """The bindings of *node*'s name reaching *at*, in source order."""
        held = self._held(self._statement(at)).get(node.id, [])
        found = {one.write for one in held if isinstance(one.write, Binding)}
        return sorted(found, key=lambda one: (one.stmt.line, one.stmt.col))

    def _parameter(
        self, binding: Binding, seen: frozenset[object], read: Span, guards: tuple[_Guard, ...] = ()
    ) -> Optional[list[str]]:
        """A parameter's values where *read* reads it: what every call into its function hands it (``arguments_at``),
        valued in the caller -- as today's ``values.handed`` reads a parameter:

        - a call whose constant rules out the code that reads the parameter is passed over (today's
          ``never_reaching``: ``if site:`` under a call handing ``None``), and so is a call leaving it to a default
          constant that does (``if anti_labels is not None:`` under a call that leaves ``anti_labels=None``); the
          rule is the shared parts' 2.2 along the walk's own chain out to the call, for the parameters the read's
          place tests (today's values.handed asked with the read's own parameter only);
        - a call that leaves the parameter to its default otherwise hands no value of its own: not known (a default
          is never taken as fixed);
        - ``None`` where one call's value is not known -- a call the views cannot read, a spread, a value not
          settled -- as today's ``known`` reads a statement's own fields;
        - ``None`` where the calls are not every caller (``Sites.callers_of``'s stops, the shared parts' 2.1): a call
          by the name placed nowhere (today's ``Calls.missed``), a site reaching the function otherwise than by a
          call or a launch (a handed callback, a decorator), a send (no caller, as today), or no call at all; and
          any other stop that calls the list incomplete.

        Each call is bound by its target's via; a launch (``Process(target=f, args=...)``) as arguments_at reads one
        (``launched``, spec v0.23)."""
        def_ = self.view._scope_key(self.view._stmt(binding.stmt))
        if not isinstance(def_, DefKey):
            return None
        found: list[str] = []
        callers = self.callers(def_)
        # Today's counts, in today's order: a call by the name placed nowhere first, then a site that is no call and
        # no launch, then a send (the shared parts' 2.1: a send is no caller, as today's Calls.callers; the bind
        # reader counting one was a (c1)), then no caller at all.
        for prefix, kind in (("missed:", "missed"), ("site:", "not a call"), ("request", "request")):
            if any(stop.startswith(prefix) for stop in callers.stops):
                self._count(kind)
                self._count("unsettled")
                return None
        if not callers.calls:
            # No call the records place reaches the function: whoever calls it is not known, and neither is what
            # they hand -- not "nothing" (TaskBuffer.commandToHarvester, called through an untyped self.tbuf).
            self._count("no caller")
            self._count("unsettled")
            return None
        if not callers.complete:
            # A stop none of the above names (one 2.1 may add): the list is still not every caller, so the
            # parameter is not known -- the reader fails closed on the question 2.1 answers (the auditor's Q381).
            self._count("incomplete")
            self._count("unsettled")
            return None
        mine: _Guard = (read, def_, ())
        for caller in callers.calls:
            try:
                argument = self.view.arguments_at(
                    caller.site.site, def_, caller.via, launched=caller.launched
                ).get(binding.name)
            except ViewError:
                argument = None
            if argument is not None and argument.how in ("filled", "default") and argument.expr is not None:
                if self._rules_out((mine, *guards), caller):
                    self._count("ruled-out call" if argument.how == "filled" else "ruled-out default")
                    continue
            if argument is None or argument.expr is None or argument.how != "filled":
                self._count("unsettled")
                return None
            expr = self.view._expr(argument.expr)
            # A bare name the caller hands on is the parameter's value itself: the guards read where it is read go
            # with it to the caller's callers, each chain one call longer (today's handed_constants reads a
            # forwarding method through).
            onward = (
                tuple((r, d, (*chain, caller)) for r, d, chain in (mine, *guards))
                if isinstance(expr, ast.Name)
                else ()
            )
            got = self._value(expr, argument.expr, seen, onward)
            if got is None:
                return None
            self._count("parameter")
            self._through_parameter = True
            found.extend(one for one in got if one not in found)
        return found


def run_statements(
    runs: Iterable[StatementRun], statements: Mapping[sql_keys.StatementKey, Statement]
) -> Callable[[SiteKey], Optional[list[Statement]]]:
    """The statements each call runs, by its site, for sql.view.keys_changed: None for a call whose run is not read
    whole (``complete`` false), or with no run."""
    found = {
        run.site: [statements[key] for key in run.statements]
        for run in runs
        if run.complete and all(key in statements for key in run.statements)
    }
    return found.get


def placed_callees(sites: Iterable[CallSite]) -> Callable[[SiteKey], Optional[list[DefKey]]]:
    """BindReader's ``callees`` from the CallSite records: the definitions a call runs where every way of it is placed
    (each outcome names its targets); None for a call one way of which is not (closed outside, open, raised), or
    with no record."""
    placed: dict[SiteKey, list[DefKey]] = {}
    for one in sites:
        if one.outcomes and all(outcome.targets for outcome in one.outcomes):
            found = [target.def_ for outcome in one.outcomes for target in outcome.targets]
            placed[one.site] = list(dict.fromkeys(found))
    return placed.get


# --- build time ---------------------------------------------------------------------------------------------------


def _moved(reading: str, start: int, end: int) -> TextSpan:
    """The stretch *start*..*end* of *reading* as a stretch of its normalized text (the record's)."""
    size = len(sql_keys.normalized(reading))

    def at(offset: int) -> int:
        return min(len(_BLANKS.sub(" ", reading[:offset]).lstrip()), size)

    first = at(start)
    return TextSpan(first, max(first, at(end)))


def one_literal(view: FlowView, site: SiteKey, call: ast.Call) -> Optional[list[tuple[str, Span, tuple[StmtKey, ...]]]]:
    """The texts the call runs where each is one literal, with the literal's place and the statement writing it: the
    statement argument a string, or a bare name whose reaching writes are each a string (``sql = "SELECT ..."``).
    None where any is more -- assembled, a parameter, a call: the rebuilt renderings'."""
    argument = call.args[0] if call.args else None
    if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
        return [(argument.value, span_of(site.span.module, argument), ())]
    if not isinstance(argument, ast.Name):
        return None
    held = view.values_along([], view.statement_of(site.span)).get(argument.id, [])
    found: list[tuple[str, Span, tuple[StmtKey, ...]]] = []
    for reached in held:
        if reached.value is None or not isinstance(reached.write, Binding):
            return None
        node = view._expr(reached.value)
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            return None
        found.append((node.value, reached.value, (reached.write.stmt,)))
    return found or None


def _tell_whys(whys: dict[sql_keys.StatementKey, dict[TextSpan, str]], key: sql_keys.StatementKey,
               pieces: Sequence[Piece], said: Sequence[str]) -> None:  # fmt: skip
    """Add to *whys* why each hole of *key*'s text is one, by one build of it: *said*, in the holes' order."""
    at = [one.at for one in pieces if one.kind == "hole"]
    mine = dict(zip(at, said, strict=True)) if len(at) == len(said) else {}
    held = whys.setdefault(key, mine)
    whys[key] = {place: why for place, why in held.items() if mine.get(place) == why}


def statement_records(
    view: FlowView,
    runs: Iterable[tuple[ast.AST, ast.Call, Module]],
    texts_at: Callable[[ast.AST, ast.Call, Module], tuple[list[Any], bool, str]],
    subject_of: Callable[[sql_keys.ColumnKey], Any],
    written_of: Callable[[sql_keys.ColumnKey], Any],
    whys: Optional[dict[sql_keys.StatementKey, dict[TextSpan, str]]] = None,
    added: Mapping[str, tuple[str, ...]] = MappingProxyType({}),
) -> tuple[list[Statement], list[StatementRun], dict[str, int]]:
    """Every statement each call of *runs* runs, read off its texts, and each call's run record.  *texts_at* gives a
    call's rendered texts (panda.renderedtexts' Built: each stretch ``(start, end, kind, span)``, its kind a literal
    or a hole as the rendering says), whether they are every one, and the source written for them -- since 7.6b's
    switch (1) the rebuilt renderings, past set-bound their cover (TextsReader.records_texts); a call whose texts
    are each one literal is read by :func:`one_literal` instead.  The counts say how many calls went each way (the
    design's 36 of 751 on pin s, read syntactically).  *subject_of* / *written_of*: the attribute a column holds where a
    condition tests it / where a write sets it (:func:`bamboo.codemap.sql.statement.read_statement`); both are asked
    for, so no caller reads a side table's key as a written attribute by leaving one out (R1635).  *whys*, where given,
    is filled with why the code fills each hole of a text (Built.holes), by the hole's place; a hole that two builds of
    one text give two whys, and a text with a hole in a part a loop repeats, say none.  *added*: what the statements run
    by a def's name rest on besides (panda.handedruns.added_by_name)."""
    digests = sql_keys.Digests()
    statements: dict[sql_keys.StatementKey, Statement] = {}
    records: list[StatementRun] = []
    counts = {"literal": 0, "rendered": 0, "rendered covering": 0, "rendered incomplete": 0}
    for func, call, module in runs:
        site = SiteKey(span_of(module, call), "call")
        literal = one_literal(view, site, call)
        builds: list[tuple[str, tuple[Piece, ...], tuple[StmtKey, ...], tuple[str, ...]]] = []
        if literal is not None:
            complete, source = True, "literal"
            for text, at, written in literal:
                builds.append((text, (Piece(TextSpan(0, len(sql_keys.normalized(text))), "literal", at),), written, ()))
        else:
            drawn, complete, source = texts_at(func, call, module)
            for one in drawn:
                pieces = tuple(
                    Piece(_moved(one.reading, start, end), kind, span) for start, end, kind, span in one.pieces
                )
                builds.append((one.reading, pieces, one.via, getattr(one, "rests", ())))
                if whys is not None:
                    _tell_whys(whys, digests.key(site, one.reading), pieces, getattr(one, "holes", ()))
        counts[source] += 1
        keys: list[sql_keys.StatementKey] = []
        via: dict[sql_keys.StatementKey, tuple[StmtKey, ...]] = {}
        by_name = added.get(call.func.attr, ()) if isinstance(call.func, ast.Attribute) else ()
        for reading, pieces, carried, own in builds:
            rests = {*own, *by_name}
            key = digests.key(site, reading)
            if key not in statements:
                statements[key] = read_statement(key, reading, pieces, subject_of, written_of)
            if not rests <= set(statements[key].rests):  # two ways to one text: what either stands on
                statements[key] = replace(statements[key], rests=tuple(sorted({*statements[key].rests, *rests})))
            if key not in via:
                keys.append(key)
                via[key] = carried
            else:
                via[key] = tuple(dict.fromkeys((*via[key], *carried)))
        records.append(StatementRun(site, keys, via, complete, source))
    return list(statements.values()), records, counts


def corpus_runs(
    modules: Iterable[Any], index: Any, executions: Callable[..., list[Any]]
) -> Iterator[tuple[ast.AST, ast.Call, Module]]:
    """Every call of the corpus's functions that runs a statement, once each, with its function and module: the calls
    today's ``sql.executions`` reads (the database's runner names), a store read as a run of a stored statement
    (``sqleval.DeferredCall``, standing where the store is) among them; then each runner call it skipped whose text
    is this function's and no reading here has (``Skip.unread``: past the reading's cap, a name or a text it cannot
    render).  That call is a run the texts reader draws or says is incomplete; before R699 it was no run at all --
    ``duplicateFilesForReuse_JEDI``'s copy on pin j.  A forwarder's call (its text is its callers') and a call no
    statement reaches are not runs here."""
    for source in modules:
        module = index.module_at(source.rel_path)
        if not isinstance(module, Module):
            continue
        for func in ast.walk(source.tree):
            if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            seen: set[int] = set()
            skipped: list[Any] = []
            for run in executions(func, skipped):
                call = run.call
                if isinstance(call, ast.Call) and id(call) not in seen:
                    seen.add(id(call))
                    yield func, call, module
            for skip in skipped:
                call = skip.call
                if skip.unread and isinstance(call, ast.Call) and id(call) not in seen:
                    seen.add(id(call))
                    yield func, call, module


def run_json(run: StatementRun, table: Optional[Any] = None) -> dict[str, Any]:
    """*run* as the dump writes it: the call, its statements, the statements each text passed through, and whether
    they are every text the call runs (``source``: ``literal``; ``rendered``, every text; ``rendered covering``,
    the cover past set-bound; ``rendered incomplete``, any other answer short of every text, no cover -- before
    7.6b's switch (1) ``stand-in`` / ``stand-in covering``, the texts stand-in's); and, where the run runs deferred
    puts, their keys (``runs_deferred``, v0.45.11, panda.bulktie), written only there; where it is a queue's
    runner, the topics it runs (``runs_queued``, M2b step 8, panda.sqlqueue), written only there."""
    from bamboo.codemap.core import keys as core_keys

    return {
        "site": core_keys.to_json(run.site, table),
        "statements": [
            {"statement": sql_keys.to_json(key, table), "via": [core_keys.to_json(one, table) for one in run.via[key]]}
            for key in run.statements
        ],
        "complete": run.complete,
        "source": run.source,
        **({"runs_deferred": list(run.runs_deferred)} if run.runs_deferred else {}),
        **({"runs_queued": list(run.runs_queued)} if run.runs_queued else {}),
    }


def run_from_json(value: Any, table: Optional[Any] = None) -> StatementRun:
    from bamboo.codemap.core import keys as core_keys

    site = core_keys.from_json(value["site"], "SiteKey", table)
    assert isinstance(site, SiteKey)
    keys: list[sql_keys.StatementKey] = []
    via: dict[sql_keys.StatementKey, tuple[StmtKey, ...]] = {}
    for one in value["statements"]:
        key = sql_keys.from_json(one["statement"], "StatementKey", table)
        assert isinstance(key, sql_keys.StatementKey)
        keys.append(key)
        via[key] = tuple(core_keys.from_json(step, "StmtKey", table) for step in one["via"])  # type: ignore[misc]
    run = StatementRun(site, keys, via, bool(value["complete"]), str(value["source"]))
    run.runs_deferred = tuple(str(one) for one in value.get("runs_deferred") or ())
    run.runs_queued = tuple(str(one) for one in value.get("runs_queued") or ())
    return run
