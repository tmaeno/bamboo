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

Increment 7.5 (querier-inc75-design.draft3.md section 3, tmaeno 2026-12-09) adds the return half of B.9's
``sources``: :meth:`Origin.sources_of_name` (a name a statement reads: a GuardFrom's start) and
:meth:`Origin.handed_sources` (what each call placed at a def hands a parameter: a ParameterFrom's), each a
:class:`Sources` of :class:`SourceWay` and :class:`SourceStop`, followed as today's ``panda/heldfrom.py`` ``_call`` /
``_at_call`` / ``_returned`` follow a call's return:

- a name: each write reaching the read (``values_along`` with no arm), several of them each on ``chosen``.  A
  name the statement itself binds by ``:=`` in its own expressions (``if t := f():``, ``(n := f()) and n > 1``) is
  read at that binding too (8.3 ``bindings_of``, its value by ``value_of``, read in the statement):
  ``values_along`` at the statement holds what holds when it starts (spec 7.2), and the ``:=`` is a binding
  reaching a test's read (B.9's In, "a name a test reads"; today's ``_walrus_before``; the auditor's R119 2, a
  (c1) against B.9).  A write reaching the statement stays beside the ``:=`` only where ``bindings_of`` still has
  it read inside the statement: a ``:=`` certain to run before each later load there leaves it no read, one that
  may not run first (``(h or (n := g())) and n``) keeps it (the auditor's R126; the map's 1ba38ff3).  The
  statement's reads are not placed here (a record carries its test's line, not its read's place), so the name is
  read for every load of it in the statement: a load before the ``:=`` (``n > 0 and (n := g())``) keeps the
  earlier write beside the ``:=``, a superset; a load in the ``:=``'s own value that the reading reaches
  (``n := f(n)``) keeps it too, beside a ``cycle`` stop; 0 of either on the pins s / d / j (the auditor's R124 3:
  every load of a ``:=``'s name in its own statement, by evaluation order);
- a constant (``expr_facts``): an end; a display: an end, the display whole; a parameter of the def: an end;
- a call placed at corpus targets (2.3 ``calls_from``, the site at the expression's span): for each target, each of
  its returns (11.3 ``returns_of``; a bare ``return`` the constant None, as today's ``calls.returns``), read in the
  callee; the call goes on ``through`` (B.9's ``{at, kind, callee}``, ``at`` the call's statement), and a return that
  is one of several on ``chosen``.  A way ending at the callee's own parameter is read on in the caller: what the
  call hands it (``arguments_at``); a spread or nothing said stops (today's ``handed_spread``); a default left is
  read in the callee where it is a constant.  A class built (a target ``__init__``) ends as the object, the
  construction not on ``through``: it is the end, not a call between the end and the read.  A call not placed, or
  open, stops ``open`` with the map's reason; one closed by a rule with no target stops ``closed`` with the rule;
  one the map raised on stops ``map-raised`` with the error (B.8's "map raised", a map defect).
  In the callee only the call outcomes for the classes the target runs as (its ``runs_as``) are read, today's
  narrowing of a call on ``self`` to the object's classes; a read that starts in a def reads every class ``self``
  can be there.
  A way read in the callee is left out where a place of it there is a statement the constants the call alone hands
  rule out (today's ``_handed_constants`` / ``_places_in`` / ``_ruled_out_in``, the map's ``ruled_out``);
- a target of an unpacking (``value_of``'s ``unpacked`` stop, spec v0.27): its value read at its steps, as today's
  ``_returned_at`` reads a return's element.  A display takes its element (``display_element``) one step at a time;
  a name and a call carry the steps on; a parameter ends the way with the steps left on it (B.9's ``steps``), and a
  callee's parameter so ended is read on in the caller at those steps, as today's ``_returned_at`` hands its step
  ``[index]`` out; a starred target (no steps) and any other end with steps left stop ``unpacked``, the steps in
  *what*;
- every other expression stops, with its text: an attribute (a ``self`` field waits for Write / FieldFrom), an
  operator, a subscript, a call outside the corpus (Expr, 7.2);
- a callee already being read as the same classes and steps on the way is a stop ``cycle`` (today's visit key,
  callee, classes and index, less the field: no field is followed; no cap, B.15); so is a name read again at the
  same statement as the same classes while it is being read (today's ``_active`` mark, (func, expr), steps not
  in it): a name carried round a loop and handed to a call that returns it reads its own statement again
  (``id_map = get_node_id_map(node.sub_nodes, id_map)``; the auditor's R108 2, a P1 on 7.5's cycle line).  A
  callee's answer is stored only where no cycle stopped a read in it: where a cycle cuts depends on where the
  read came in, so a stored one would make a later read depend on the order of reads (R111);
- ``through`` runs in the order the value went: the innermost return first, the call handing a value in last.  The
  route a record spells is :meth:`Origin.route`: each call by its own first line (ENTRY's spelling), not *at*'s.

Not built (absent, not empty, so no reader takes an empty list for "none"): B.9's attribute steps (``steps`` holds
item steps only), ``needs``, ``keyed``, ``changes`` and ``row_key``; a generator's yields, and a class's fields;
handed_sources' stop where its callers are not known (R94 r2, locked by a strict xfail test).  No reader of today's
querier switches to these (beta).

Callees: :class:`~bamboo.querier.entry.Entry` (B.8's routes), 8.3's ``bindings_of`` / ``stmts_of`` / ``parent``,
11.3's ``params_of`` / ``arguments_at`` / ``constant_value`` / ``value_of`` / ``values_along`` / ``returns_of``,
2.3's ``calls_from`` / ``callers``, and the map's stand-ins ``expr_facts``, ``display_shape``, ``display_element``,
``params_tested``, ``ruled_out`` and ``arms_taken``.  No source is read here (B.15 rule 6).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Union

from bamboo.codemap.core.keys import Binding, DefKey, SiteKey, Span, StmtKey
from bamboo.codemap.core.view import UNSET, ArmsInconsistent, ValueStop, ViewError
from bamboo.querier.entry import (
    ARG_DEFAULT,
    ARG_UNKNOWN,
    KIND_CONSTANT,
    KIND_NAME,
    SITE_CALL,
    STOP_PARAMETER,
    Entry,
    _holds,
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
#: expr_facts' kind of a list, tuple or set display
KIND_DISPLAY = "display"
#: arguments_at's how of an argument the call writes
ARG_FILLED = "filled"

#: End.kind of the ways 7.5 composes (B.9's ends: a constant read; a display, whole; a parameter of the def the read is
#: in; an object a class's construction makes)
END_CONSTANT = "constant"
END_DISPLAY = "display"
END_PARAMETER = "parameter"
END_OBJECT = "object"
#: Through.kind (B.9)
CORPUS_CALL = "corpus-call"
#: SourceStop.reason: a callee, or a name at a statement, already being read on the way; a call placed nowhere
#: (each open reason beside); a call closed by a rule with no target (the rule beside: the map's reason, 7.5 draft
#: 3 section 3); a call the map raised on (B.8's "map raised", a map defect: the error's name beside); a
#: parameter a spread fills or nothing fills (today's handed_spread); an expression 7.5 does not follow (its text
#: in *what*); a name no write reaches; a binding value_of gives no value for (its ValueStop kind, ``unpacked``
#: among them)
STOP_CYCLE = "cycle"
STOP_OPEN = "open"
STOP_CLOSED = "closed"
STOP_RAISED = "map-raised"
STOP_SPREAD = "handed_spread"
STOP_EXPRESSION = "expression"
STOP_UNREACHED = "name-unreached"
#: value_of's stop for a target of an unpacking (spec v0.27: its value and its steps), and the stop of a way that
#: ends with an element still to take -- a starred target (no steps), or an end that is no display
STOP_UNPACKED = "unpacked"
#: The element places still to take of what a read gives, outer first (value_of's unpacked steps)
_Steps = tuple[int, ...]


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


@dataclass(frozen=True)
class End:
    """Where a way ends (B.9's End): *kind* one of the END_ kinds; *expr* the constant's, display's or construction's
    expression (None for a bare ``return``'s None and for a parameter); *def_* and *parameter* for a parameter end."""

    kind: str
    expr: Optional[Span] = None
    def_: Optional[DefKey] = None
    parameter: str = ""


@dataclass(frozen=True)
class Through:
    """A call the value came through (B.9): *at* the call's statement, *callee* the def whose return it is or that the
    call hands the value into."""

    at: StmtKey
    callee: DefKey
    kind: str = CORPUS_CALL
    #: The call's own site (a CallSite), which :meth:`Origin.route` spells by its first line, as ENTRY spells a
    #: route's call (the auditor's R89): a call inside a statement of several lines is not spelled by *at*'s line.
    site: Any = field(default=None, compare=False)


@dataclass(frozen=True)
class SourceWay:
    """One way a value comes from (B.9's SourceWay, as 7.5 builds it): *end*, *at* the statement it ends at (the
    def's span for a parameter), *chosen* each binding and return that was one of several, *through* each call, in
    the order the value went, *steps* the item steps after the end (B.9's steps; 7.5 builds the element places an
    unpacking leaves on a parameter, read on in the caller by what the call hands it)."""

    end: End
    at: Span
    chosen: tuple[StmtKey, ...] = ()
    through: tuple[Through, ...] = ()
    steps: tuple[int, ...] = ()


@dataclass(frozen=True)
class SourceStop:
    """A way not followed to its end: *reason*, *at* where it stopped, *what* (an expression's text, a name, an open
    reason, a closed rule, the error the map raised), and the calls it came through so far."""

    reason: str
    at: Span
    what: str = ""
    through: tuple[Through, ...] = ()


@dataclass(frozen=True)
class Sources:
    """B.9's Sources: the ways and the stops."""

    ways: tuple[SourceWay, ...] = ()
    stops: tuple[SourceStop, ...] = ()


_Read = tuple[list[SourceWay], list[SourceStop]]
#: The classes ``self`` runs as in a read (a Target's runs_as); empty for every class ``self`` can be there.
_Classes = tuple[DefKey, ...]


class Origin:
    """ORIGIN's handed values over the map's views (*entry*: ENTRY's routes on the same views)."""

    def __init__(self, entry: Entry) -> None:
        self.entry = entry
        self.view = entry.view
        self.stand_in = entry.stand_in
        self._types: dict[DefKey, dict[Any, str]] = {}
        self._returned_by: dict[tuple[DefKey, _Classes, _Steps], _Read] = {}
        self._reading: set[tuple[DefKey, _Classes, _Steps]] = set()
        #: (name, statement, classes) of each name being read on the way (today's ``_active`` mark).
        self._names_reading: set[tuple[str, StmtKey, _Classes]] = set()
        #: Whether a cycle stopped a read since the innermost ``_returned`` began (:meth:`_returned` stores no
        #: answer it is true for).
        self._cycled = False
        self._along: dict[StmtKey, dict[Any, Any]] = {}
        self._calls: dict[Any, dict[Span, Any]] = {}
        self._handed: dict[tuple[Any, DefKey, str], Any] = {}
        #: 8.3 bindings_of by scope, and the statement each binding's place is in (8.3 statement_of).
        self._bindings: dict[Any, list[Any]] = {}
        self._statement: dict[Span, StmtKey] = {}

    # --- 7.5: the return half of sources ----------------------------------------------------------------------

    def sources_of_name(self, name: str, at: StmtKey) -> Sources:
        """The ways of what *name* holds where the statement *at* reads it (a GuardFrom's start)."""
        ways, stops = self._name(name, at, self._scope_of(at), ())
        return Sources(tuple(ways), tuple(stops))

    def handed_sources(
        self, def_: DefKey, parameter: str
    ) -> list[tuple[SiteKey, Sources]]:
        """For each call placed at *def_* (ENTRY's callers: calls that are no send, and launches), the ways of what it
        hands *parameter*, read in the caller, the call last on each way's *through* (a ParameterFrom's).

        Until the callers-complete stop is built (the auditor's R94, r2: carried, locked by a strict xfail test):
        ``[]`` means no call is placed at *def_*, not that no value comes in; and the list is not said to hold every
        caller (a call missed by name, a site reaching *def_* otherwise than by a call or a launch)."""
        found: list[tuple[SiteKey, Sources]] = []
        for site, via, launched, _open in self.entry._callers(def_):
            at = self.view.statement_of(site.site.span)
            last = Through(at, def_, site=site)
            ways, stops = self._argument(
                site, def_, via, launched, parameter, at, site.scope, ()
            )
            found.append(
                (
                    site.site,
                    Sources(
                        tuple(_onto(way, (), (last,)) for way in ways),
                        tuple(_stop_onto(stop, (last,)) for stop in stops),
                    ),
                )
            )
        return found

    def route(self, way: Any) -> tuple[str, ...]:
        """*way*'s calls as a record spells its route: ``file:line`` of each call's statement, in *through*'s order."""
        return tuple(
            self.entry.spell(one.site)
            if one.site is not None
            else f"{one.at.module.path}:{one.at.line}"
            for one in way.through
        )

    def _value(
        self, expr: Span, at: StmtKey, scope: Any, classes: _Classes, steps: _Steps = ()
    ) -> _Read:
        """The ways of the value of *expr* -- of its element at *steps* where some are given --, read at the
        statement *at* in *scope*, run as one of *classes* (all the classes ``self`` can be there where empty).

        A display with steps left gives its element at the first (``display_element``, one step at a time), read on
        with the rest; a name and a call carry the steps on; any other end with steps left stops ``unpacked``."""
        facts = self.stand_in.expr_facts(expr)
        if facts.kind == KIND_DISPLAY and steps:
            element = self.stand_in.display_element(expr, steps[:1])
            if element is None:
                return [], [SourceStop(STOP_UNPACKED, at, _at_steps(facts.text, steps))]
            return self._value(element, at, scope, classes, steps[1:])
        if facts.kind == KIND_NAME and facts.name is not None:
            return self._name(facts.name, at, scope, classes, steps)
        call = (
            self._call_at(expr, scope)
            if facts.kind not in (KIND_CONSTANT, KIND_DISPLAY)
            else None
        )
        if call is not None:
            return self._called(call, at, scope, classes, steps)
        if steps:
            return [], [SourceStop(STOP_UNPACKED, at, _at_steps(facts.text, steps))]
        if facts.kind == KIND_CONSTANT:
            return [SourceWay(End(END_CONSTANT, expr), at)], []
        if facts.kind == KIND_DISPLAY:
            return [SourceWay(End(END_DISPLAY, expr), at)], []
        return [], [SourceStop(STOP_EXPRESSION, at, facts.text)]

    def _name(
        self, name: str, at: StmtKey, scope: Any, classes: _Classes, steps: _Steps = ()
    ) -> _Read:
        """:meth:`_name_read`, but a name read at *at* as the same *classes* while it is being read stops ``cycle``
        (today's ``_active`` mark, (func, expr)); *steps* stay out of the key, as today's mark leaves them out, so
        the keys are finite."""
        key = (name, at, classes)
        if key in self._names_reading:
            self._cycled = True
            return [], [SourceStop(STOP_CYCLE, at, name)]
        self._names_reading.add(key)
        try:
            return self._name_read(name, at, scope, classes, steps)
        finally:
            self._names_reading.discard(key)

    def _name_read(
        self, name: str, at: StmtKey, scope: Any, classes: _Classes, steps: _Steps = ()
    ) -> _Read:
        """Each write of *name* reaching *at* (values_along with no arm), read on at *steps*.  A target of an
        unpacking is read as its element: value_of's value at value_of's steps, then *steps* (spec v0.27); a starred
        one (no steps) stops ``unpacked``.  A parameter ends a way with the steps left on it, read on in the caller
        by what the call hands it (B.9's steps).  A name *at* binds by ``:=`` in its own expressions is read there
        too (:meth:`_walrus`), and a write reaching *at* is kept beside it only where it is still read inside *at*
        (:meth:`_read_in`) and is not one of those ``:=`` itself (in a loop, the last turn's binding reaches the
        statement's start); all of them, where several, each on ``chosen``."""
        walrus = self._walrus(name, at, scope)
        try:
            along = self._along.get(at)
            if along is None:
                along = self._along[at] = self.view.values_along([], at)
        except ViewError as error:
            if not walrus:
                return [], [SourceStop(STOP_UNREACHED, at, f"{name}: {error}")]
            along = {}
        reached = along.get(name) or []
        if walrus:
            own = [binding for binding, _said in walrus]
            reached = [
                one
                for one in reached
                if one.write not in own and self._read_in(one.write, at, scope)
            ]
        elif not reached:
            return [], [SourceStop(STOP_UNREACHED, at, name)]
        several = len(reached) + len(walrus) > 1
        ways: list[SourceWay] = []
        stops: list[SourceStop] = []
        if walrus:
            ways, stops = self._walrus_read(walrus, at, scope, classes, steps, several)
        for one in reached:
            write = one.write.stmt if hasattr(one.write, "stmt") else one.write
            chosen = (write,) if several else ()
            value, more = one.value, steps
            if one.stop == STOP_UNPACKED and isinstance(one.write, Binding):
                unpacked = self.view.value_of(one.write)
                if isinstance(unpacked, ValueStop) and unpacked.steps is not None:
                    value, more = unpacked.value, unpacked.steps + steps
            if one.stop == STOP_PARAMETER:
                ways.append(
                    SourceWay(
                        End(END_PARAMETER, None, scope, name), write, chosen, (), steps
                    )
                )
            elif value is None or (one.stop and value is one.value):
                stops.append(SourceStop(one.stop or STOP_UNREACHED, write, name))
            else:
                inner_ways, inner_stops = self._value(
                    value, write, scope, classes, more
                )
                ways += [_onto(way, chosen, ()) for way in inner_ways]
                stops += inner_stops
        return ways, stops

    def _walrus_read(
        self,
        walrus: list[tuple[Binding, Span]],
        at: StmtKey,
        scope: Any,
        classes: _Classes,
        steps: _Steps,
        several: bool,
    ) -> _Read:
        """The ways of the ``:=`` bindings *walrus* (:meth:`_walrus`) in the statement *at*: each value read in *at*,
        at *steps* -- a name it loads read as any name read at *at*, not at the ``:=``'s own place, which is no
        statement --, each on ``chosen`` where there are *several* ways in."""
        ways: list[SourceWay] = []
        stops: list[SourceStop] = []
        for binding, said in walrus:
            inner_ways, inner_stops = self._value(said, at, scope, classes, steps)
            chosen = (binding.stmt,) if several else ()
            ways += [_onto(way, chosen, ()) for way in inner_ways]
            stops += inner_stops
        return ways, stops

    def _walrus(self, name: str, at: StmtKey, scope: Any) -> list[tuple[Binding, Span]]:
        """The ``:=`` bindings of *name* in the statement *at*'s own expressions, each with its value: a binding of
        *scope* (8.3 ``bindings_of``) placed inside *at* whose innermost statement is *at* itself (8.3
        ``statement_of``; not a statement of *at*'s body), and whose ``value_of`` is an expression -- a ``for`` or
        ``with`` target's is a stop, and a target bound by *at* as a whole has *at*'s own place."""
        found: list[tuple[Binding, Span]] = []
        for ref in self._held(scope):
            binding = ref.binding
            place = binding.stmt
            if binding.name != name or place == at or not _holds(at, place):
                continue
            if self._statement_at(place) != at:
                continue
            value = self.view.value_of(binding)
            if isinstance(value, ValueStop):
                continue
            found.append((binding, value))
        return found

    def _read_in(self, write: Any, at: StmtKey, scope: Any) -> bool:
        """Whether *write*, reaching the statement *at*, is still read inside *at*'s own expressions beside a ``:=``
        there (8.3 ``bindings_of``'s reads, whose innermost statement is *at*): a ``:=`` certain to run before each
        later load leaves it none.  A write that is no binding of *scope* is kept."""
        if not isinstance(write, Binding):
            return True
        for ref in self._held(scope):
            if ref.binding == write:
                return any(self._statement_at(read) == at for read in ref.reads)
        return True

    def _held(self, scope: Any) -> list[Any]:
        """8.3 ``bindings_of`` of *scope*, read once."""
        held = self._bindings.get(scope)
        if held is None:
            held = self._bindings[scope] = self.view.bindings_of(scope)
        return held

    def _statement_at(self, place: Span) -> StmtKey:
        """8.3 ``statement_of`` of *place*, read once."""
        statement = self._statement.get(place)
        if statement is None:
            statement = self._statement[place] = self.view.statement_of(place)
        return statement

    def _called(
        self, call: Any, at: StmtKey, scope: Any, classes: _Classes, steps: _Steps = ()
    ) -> _Read:
        """The ways of what the call site *call* (in *scope*, its statement *at*, run as one of *classes*) returns,
        at *steps*: each target's returns read in the callee as the classes it runs as, a parameter end read on in
        the caller.  Only the outcomes for *classes* are read (all of them where *classes* is empty).  An object
        built with steps left stops ``unpacked``."""
        ways: list[SourceWay] = []
        stops: list[SourceStop] = []
        outcomes = [
            outcome
            for outcome in call.outcomes
            if not classes
            or not outcome.for_classes
            or set(outcome.for_classes) & set(classes)
        ]
        targets = [target for outcome in outcomes for target in outcome.targets]
        for outcome in outcomes:
            if outcome.raised is not None:
                stops.append(SourceStop(STOP_RAISED, at, outcome.raised))
            elif outcome.closed is not None and not outcome.targets:
                stops.append(SourceStop(STOP_CLOSED, at, outcome.closed.rule))
            elif outcome.open is not None or not outcome.targets:
                stops.append(
                    SourceStop(STOP_OPEN, at, outcome.open or outcome.placing or "")
                )
        for target in targets:
            callee = target.def_
            here = Through(at, callee, site=call)
            if callee.qualname.rsplit(".", 1)[-1] == "__init__":
                if steps:
                    text = self.stand_in.expr_facts(call.site.span).text
                    stops.append(SourceStop(STOP_UNPACKED, at, _at_steps(text, steps)))
                    continue
                # The construction is the way's end, not a call between the end and the read (B.9's through).
                ways.append(SourceWay(End(END_OBJECT, call.site.span), at))
                continue
            inner_ways, inner_stops = self._returned(callee, target.runs_as, steps)
            inner_ways = [
                way
                for way in inner_ways
                if not self._ruled_out_in(_places_in(way), call, callee)
            ]
            inner_stops = [
                stop
                for stop in inner_stops
                if not self._ruled_out_in(_places_in(stop), call, callee)
            ]
            stops += [_stop_onto(stop, (here,)) for stop in inner_stops]
            for way in inner_ways:
                if way.end.kind == END_PARAMETER and way.end.def_ == callee:
                    handed_ways, handed_stops = self._argument(
                        call,
                        callee,
                        target.via,
                        False,
                        way.end.parameter,
                        at,
                        scope,
                        classes,
                        way.steps,
                    )
                    ways += [
                        _onto(one, way.chosen, way.through + (here,))
                        for one in handed_ways
                    ]
                    stops += [
                        _stop_onto(stop, way.through + (here,)) for stop in handed_stops
                    ]
                else:
                    ways.append(_onto(way, (), (here,)))
        return ways, stops

    def _returned(self, callee: DefKey, classes: _Classes, steps: _Steps = ()) -> _Read:
        """The ways of what *callee* returns run as one of *classes*, read in it: each return statement's value (one
        of several on *chosen*), its element at *steps* where some are given (today's ``_returned_at``), cached per
        (callee, classes, steps), today's visit key less the field (the rebuild follows no field); a visit read
        again while it is being read is a stop ``cycle``.

        An answer in which a cycle stopped a read (of a callee or of a name) is returned but not stored.  Where a
        cycle cuts depends on where the read came in: ``ping`` returning ``pong(n - 1)`` and ``pong`` returning
        ``ping(n - 1)`` cut at ``ping`` read from ``ping`` and at ``pong`` read from ``pong``.  A stored one would
        hand a later read the cut of an earlier one, so an answer would depend on the order of reads (R111).  An
        answer with no cycle in it is the same from wherever it is read, and is stored."""
        key = (callee, classes, steps)
        cached = self._returned_by.get(key)
        if cached is not None:
            return cached
        if key in self._reading:
            self._cycled = True
            return [], [
                SourceStop(
                    STOP_CYCLE, self.view.index.records[callee].span, callee.qualname
                )
            ]
        self._reading.add(key)
        outer_cycled, self._cycled = self._cycled, False
        try:
            ways: list[SourceWay] = []
            stops: list[SourceStop] = []
            returns = self.view.returns_of(callee)
            several = len(returns) > 1
            for one in returns:
                chosen = (one.at,) if several else ()
                if one.value is None and steps:
                    stops.append(
                        SourceStop(STOP_UNPACKED, one.at, _at_steps("None", steps))
                    )
                    continue
                if one.value is None:
                    ways.append(SourceWay(End(END_CONSTANT, None), one.at, chosen))
                    continue
                inner_ways, inner_stops = self._value(
                    one.value, one.at, callee, classes, steps
                )
                ways += [_onto(way, chosen, ()) for way in inner_ways]
                stops += inner_stops
        finally:
            self._reading.discard(key)
            cycled = self._cycled
            self._cycled = outer_cycled or cycled
        found = (ways, stops)
        if not cycled:
            self._returned_by[key] = found
        return found

    def _argument(
        self,
        call: Any,
        callee: DefKey,
        via: str,
        launched: bool,
        parameter: str,
        at: StmtKey,
        scope: Any,
        classes: _Classes,
        steps: _Steps = (),
    ) -> _Read:
        """The ways of what the call site *call* hands *callee*'s *parameter*, at *steps*, read in the caller (a
        default left, in the callee, where it is a constant)."""
        try:
            arg = self.view.arguments_at(call.site, callee, via, launched=launched).get(
                parameter
            )
        except ViewError as error:
            return [], [SourceStop(STOP_SPREAD, at, f"{parameter}: {error}")]
        if arg is None or arg.expr is None or arg.how not in (ARG_FILLED, ARG_DEFAULT):
            return [], [SourceStop(STOP_SPREAD, at, parameter)]
        if arg.how == ARG_DEFAULT:
            if self.stand_in.expr_facts(arg.expr).kind == KIND_CONSTANT:
                return self._value(arg.expr, at, scope, classes, steps)
            return [], [
                SourceStop(STOP_EXPRESSION, at, self.stand_in.expr_facts(arg.expr).text)
            ]
        return self._value(arg.expr, at, scope, classes, steps)

    def _ruled_out_in(
        self, places: Sequence[StmtKey], call: Any, callee: DefKey
    ) -> bool:
        """Whether a place of *places* is a statement of *callee*'s own that the constants *call* hands rule out
        (today's ``_at_call`` over ``_places_in`` / ``_ruled_out_in``, ``pathcond.ruled_out_by``): the map's
        ``ruled_out`` stand-in, on the constants of the parameters the tests deciding the place read."""
        for place in places:
            try:
                if self._scope_of(place) != callee:
                    continue
            except ViewError:
                continue
            names = self.stand_in.params_tested(place, callee)
            constants = self._handed_constants(call, callee, names)
            if constants and self.stand_in.ruled_out(place, callee, constants):
                return True
        return False

    def _handed_constants(
        self, call: Any, callee: DefKey, names: Sequence[str]
    ) -> dict[str, object]:
        """The constants the call *call* alone hands *callee*'s parameters *names* that *callee* never binds again
        (today's ``_handed_constants``, ``objects.route_constants`` of the call alone): a literal or the default the
        call leaves, a str, a number, a bool or None; a name handed is not followed out.  Read once per call."""
        out: dict[str, object] = {}
        for name in names:
            key = (call.site, callee, name)
            if key not in self._handed:
                value: Any = UNSET
                if name in self.entry.params(callee) and not self.entry.again(
                    callee, name
                ):
                    value = self.constant(name, callee, (call,))
                self._handed[key] = value
            value = self._handed[key]
            if isinstance(value, (str, int, float, bool, type(None))):
                out[name] = value
        return out

    def _call_at(self, expr: Span, scope: Any) -> Any:
        """The call-kind site of *scope* at exactly *expr*'s span, or None."""
        by_span = self._calls.get(scope)
        if by_span is None:
            by_span = self._calls[scope] = {
                one.site.span: one
                for one in self.entry.sites.calls_from(scope)
                if one.site.kind == SITE_CALL
            }
        return by_span.get(expr)

    def _scope_of(self, at: StmtKey) -> Any:
        holder: Any = self.view.parent(at)
        while isinstance(holder, Span):
            holder = self.view.parent(holder)
        return holder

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
            at = self.entry.spell(site)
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


def _at_steps(text: str, steps: _Steps) -> str:
    """*text* with the element places still to take, as a stop's *what*: ``pair()[0]``."""
    return text + "".join(f"[{one}]" for one in steps)


def _places_in(read: Union[SourceWay, SourceStop]) -> list[StmtKey]:
    """Each place *read*, read in a callee, passes in it, as far as it says (today's ``_places_in``): the call on its
    way it came out of, else where it ends there (a parameter's end has none); and each binding or return of
    several it came through (*chosen*)."""
    places: list[StmtKey] = []
    if read.through:
        places.append(read.through[-1].at)
    elif isinstance(read, SourceStop) or read.end.kind != END_PARAMETER:
        places.append(read.at)
    if isinstance(read, SourceWay):
        places += read.chosen
    return places


def _onto(
    way: SourceWay, chosen: tuple[StmtKey, ...], through: tuple[Through, ...]
) -> SourceWay:
    """*way* read on outward: *chosen* after its own, *through* after its own (the order the value went)."""
    return SourceWay(
        way.end, way.at, way.chosen + chosen, way.through + through, way.steps
    )


def _stop_onto(stop: SourceStop, through: tuple[Through, ...]) -> SourceStop:
    return SourceStop(stop.reason, stop.at, stop.what, stop.through + through)


def _place(at: str) -> tuple[str, int]:
    file, _, line = at.rpartition(":")
    return file, int(line)
