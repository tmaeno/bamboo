"""ORIGIN, increment (ii): what each route of calls into a def hands the parameters a statement's run reads --
RunCall / RunHanded composed from the map's views alone.

The querier's design draft 3.10, B.9 ORIGIN ("params_of, arguments_at, returns_of and ENTRY's Chain: a parameter's
sources in its callers"), as increment (ii)'s design builds it (querier-inc2-design.md draft 3, a32aa575, section 4).
The rules are today's (``codemap/panda/runs.py`` ``_routes_handing`` / ``_written``, ``codemap/core/calls.py``
``route_constant`` / ``bound_again`` / ``bound_on_route``).  Since the switch onto the map's shared parts
(querier-shared-parts-switch.draft2.md; the map's design draft 3, x13_cx/p225/design.md), the gathering is the
map's 2.2, :class:`bamboo.codemap.core.handed.Handed` (ORIGIN's own steps, moved there), read here, not written:

- what a route hands a parameter (``handed_constants``: today's route_constant, bound_again and bound_on_route --
  a constant at the route's first call, a display shape, a parameter read on outward, the one binding the route's
  constants leave where the def binds it again), gathered once per route, for the names asked (the statement's
  tested parameters, or a print's holes' parameters), and whether the route rules the statement out
  (``rules_out`` by binding, on every parameter the route hands);
- a parameter the def may bind again on the way to the statement (2.2's ``bound_again`` at it: a binding again
  that reaches the statement on no way does not count) is RunHanded ``bound again`` with the value 2.2 gives, or
  ``unknown`` where it gives none (a ``:=`` binding, a binding off the arms the constants take: today's UNSET);
- ``written`` stays ORIGIN's: RunHanded's spelling (today's _written), which no other reader has, of the stop of
  2.2's ``handed_step`` (the map's A16: the walk out along the route through each forwarded parameter that
  constant reads too, each call's arguments by 2.2's ``arguments``, the Caller's via).  The default's text where
  the call leaves it (or a spread leaves it unsaid, as today's ``filled`` reads it), else the handed expression's
  text, ``literal`` where it is a constant; at a forwarder whose outer parameter the rest of the route binds again
  before the call, ``bound again`` with 2.2's ``bound`` value there, or ``unknown`` (cause (xii): it no longer
  crosses that forwarder); ``unknown`` where the views give no argument (causes (xiii) / (xiv): not the default).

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
  call hands it (the map's 2.5 ``argument_for``); a spread or nothing said stops (today's ``handed_spread``); a
  default left is read in the callee where it is a constant.  A class built (a target ``__init__``) ends as the
  object, the construction not on ``through``: it is the end, not a call between the end and the read.  A call not
  placed, or open, stops ``open`` with the map's reason; one closed by a rule with no target stops ``closed`` with the
  rule; one the map raised on stops ``map-raised`` with the error (B.8's "map raised", a map defect).
  In the callee only the call outcomes for the classes the target runs as (its ``runs_as``) are read, today's
  narrowing of a call on ``self`` to the object's classes; a read that starts in a def reads every class ``self``
  can be there.
  A way read in the callee is left out where no run reaches a place of it in a callee (the measure step, design
  draft 2): the map's 2.2 ``rules_out`` over the calls the way came through from that callee out to the call, and
  on outward over each of 2.3's routes from the call, cut where a forwarder's callers are not every one.  It is read
  again at each call outward.  A call that is no caller (a send) rules nothing out, and a parameter end at it stops
  ``callers-not-known``;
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

:meth:`Origin.handed_sources` reads the map's 2.1 ``callers_of``: each caller's hand-in, and where the callers are
not every one (``complete`` false, read as such: never by its stops' names), one more entry with no caller and the
stop ``callers-not-known``, the stops in *what* (R94 r2).  No way and no stop here carries a premise, so nothing here
rests on one: a list that is every one by a premise or by a closing rule that is an assumption is read as one that is
not (design 3.15.138; :func:`_whole`).  A caller no statement holds (8.3 ``statement_of``
raises) stops ``map-raised`` with the error, and the other callers are read: a guard, since 8.3 places a
decorator's call at the def it decorates from the map's v0.34 (the auditor's R136 B and R142).

Not built (absent, not empty, so no reader takes an empty list for "none"): B.9's attribute steps (``steps`` holds
item steps only), ``needs``, ``keyed``, ``changes`` and ``row_key``; a generator's yields, and a class's fields.
No reader of today's querier switches to these (beta).

Callees: :class:`~bamboo.querier.entry.Entry` (B.8's routes), the map's shared parts 2.1 ``callers_of``, 2.2
``Handed.handed_constants`` / ``rules_out`` / ``bound_again`` / ``arguments`` / ``params`` /
``default`` and 2.5
``Handed.argument_for``, 8.3's ``bindings_of`` / ``statement_of`` / ``parent``, 11.3's ``value_of`` /
``values_along`` / ``returns_of``, 2.3's ``calls_from``, and core's PointStandIns (7.6's decisions, the one its
Handed reads; 7.6a2's commit 4): ``expr_facts``, ``display_element``, ``params_tested``, and ``ruled_out`` through
2.2.  No source is read here (B.15 rule 6).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Union

import bamboo.codemap.core.handed as shared
from bamboo.codemap.core.decisions import PointStandIns
from bamboo.codemap.core.keys import Binding, DefKey, SiteKey, Span, StmtKey
from bamboo.codemap.core.view import (
    Caller,
    Callers,
    Route,
    ValueStop,
    ViewError,
    forwards,
    is_assumption,
    routes,
)
from bamboo.codemap.panda.view import route_hops
from bamboo.querier.entry import (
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
#: expr_facts' kind of a list, tuple or set display
KIND_DISPLAY = "display"
#: 2.5 HandedAt.how: an argument the call fills, read in the caller; a constant default, read as a value; a default
#: that is no constant (*why* its text); else a spread or an unknown hand-in (*why* says which)
AT_FILLED = "filled"
AT_DEFAULT = "default"
AT_EXPRESSION = "expression"

#: End.kind of the ways 7.5 composes (B.9's ends: a constant read; a display, whole; a parameter of the def the read is
#: in; an object a class's construction makes).  A store's constant is what the store hands, not always what the
#: object then holds (a class's own ``__setattr__`` may change it): KNOWN_ISSUES.md K81.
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
#: SourceStop.reason of handed_sources' entry with no caller: 2.1 says the callers are not every one (R94 r2; the
#: stops in *what*)
STOP_CALLERS = "callers-not-known"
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
    #: The call as 2.1 reads a caller of *callee* (its site, its target's via), the step r3 reads the way's path by;
    #: None where the call is no caller of *callee* (a send, 2.1), which hands it nothing.
    caller: Optional[Caller] = field(default=None, compare=False)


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


def _rests(callers: Callers) -> tuple[str, ...]:
    """What 2.1's list is every one by, beside the calls it read: its premises, and each closing rule that is an
    assumption by which a call of the def's name is no caller of it."""
    return (*callers.premises, *(name for name in callers.closed_by if is_assumption(name)))


def _whole(callers: Callers) -> bool:
    """Whether 2.1's list is every caller, resting on nothing ORIGIN would have to say (the module's docstring)."""
    return callers.complete and not _rests(callers)


class Origin:
    """ORIGIN's handed values over the map's views (*entry*: ENTRY's routes on the same views)."""

    def __init__(self, entry: Entry) -> None:
        self.entry = entry
        self.view = entry.view
        #: The map's 2.2 / 2.5 over the same view (its decisions read by core's PointStandIns).
        self.handed = shared.Handed(self.view)
        #: ORIGIN's own expr_facts, display_element and params_tested: the PointStandIns its Handed reads, one per
        #: view (7.6a2's commit 4), so the guards are read once and its raised Reasons are Handed.raised.
        self.stand_in: PointStandIns = self.handed.points
        self._returned_by: dict[tuple[DefKey, _Classes, _Steps], _Read] = {}
        self._reading: set[tuple[DefKey, _Classes, _Steps]] = set()
        #: (name, statement, classes) of each name being read on the way (today's ``_active`` mark).
        self._names_reading: set[tuple[str, StmtKey, _Classes]] = set()
        #: Whether a cycle stopped a read since the innermost ``_returned`` began (:meth:`_returned` stores no
        #: answer it is true for).
        self._cycled = False
        #: values_along's answer per (statement, name): that name's ``local=`` list alone (spec v0.40), over this
        #: Origin's one view and as long as it lives.  :meth:`_name_read` asks with no arms (it passes ``[]``), so
        #: (statement, name) is all the answer depends on.
        self._along: dict[tuple[StmtKey, str], dict[Any, Any]] = {}
        self._calls: dict[Any, dict[Span, Any]] = {}
        #: 2.2 rules_out's answer per (place, the def holding it, each route step's site / via / launched), mask
        #: FULL alone (the measure step's design draft 2, section 5).  The answer reads the views only.
        self._rules_out: dict[tuple[Any, ...], bool] = {}
        #: 2.1 callers_of and 2.3 routes per def, and each call's continuations outward (:meth:`_continuations`).
        self._callers: dict[DefKey, Callers] = {}
        self._routes: dict[DefKey, list[Route]] = {}
        self._continued: dict[tuple[Any, ...], list[tuple[Caller, ...]]] = {}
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
    ) -> list[tuple[Optional[SiteKey], Sources]]:
        """For each call into *def_* (2.1 ``callers_of``: calls that are no send, and launches), the ways of what it
        hands *parameter*, read in the caller, the call last on each way's *through* (a ParameterFrom's).

        Where the callers are not every one (2.1's ``complete`` false: a call missed by name, no call at all, a site
        reaching *def_* otherwise than by a call or a launch, a send; or they are by what this module cannot say,
        :func:`_whole`), one more entry, last, with no caller: the stop ``callers-not-known`` at *def_*, 2.1's stops
        and what else keeps the list from being whole in *what* (R94 r2).  A caller no statement holds (8.3
        ``statement_of`` raises) stops ``map-raised`` with the error; the other callers are read."""
        callers = self._callers_of(def_)
        found: list[tuple[Optional[SiteKey], Sources]] = []
        for caller in callers.calls:
            site = caller.site
            try:
                at = self.view.statement_of(site.site.span)
            except ViewError as error:
                raised = SourceStop(STOP_RAISED, site.site.span, f"ViewError: {error}")
                found.append((site.site, Sources((), (raised,))))
                continue
            last = Through(at, def_, site=site, caller=caller)
            ways, stops = self._argument(caller, def_, parameter, at, site.scope, ())
            found.append(
                (
                    site.site,
                    Sources(
                        tuple(_onto(way, (), (last,)) for way in ways),
                        tuple(_stop_onto(stop, (last,)) for stop in stops),
                    ),
                )
            )
        if not _whole(callers):
            unknown = SourceStop(
                STOP_CALLERS,
                self.view.index.records[def_].span,
                "; ".join((*callers.stops, *_rests(callers))),
            )
            found.append((None, Sources((), (unknown,))))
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
            key = (at, name)
            along = self._along.get(key)
            if along is None:
                # local=name: the same list values_along gives the name in full (spec v0.40), without the other
                # locals and the chain keys, which ORIGIN does not read here.
                along = self._along[key] = self.view.values_along([], at, local=name)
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
        opened = tuple(one for one in call.outcomes if one.open is not None)
        for target in targets:
            callee = target.def_
            # The call as 2.1 / 2.2 / 2.5 read a caller: its site, its target's via, no launch (a call-kind site).  A
            # call that is no caller of its target (2.1: a send) has none: it hands the callee nothing.
            caller = (
                Caller(call, target.via, False, opened)
                if self._is_caller(call, callee)
                else None
            )
            here = Through(at, callee, site=call, caller=caller)
            if callee.qualname.rsplit(".", 1)[-1] == "__init__":
                if steps:
                    text = self.stand_in.expr_facts(call.site.span).text
                    stops.append(SourceStop(STOP_UNPACKED, at, _at_steps(text, steps)))
                    continue
                # The construction is the way's end, not a call between the end and the read (B.9's through).
                ways.append(SourceWay(End(END_OBJECT, call.site.span), at))
                continue
            inner_ways, inner_stops = self._returned(callee, target.runs_as, steps)
            inner_ways = [way for way in inner_ways if not self._ruled_out(way, here)]
            inner_stops = [
                stop for stop in inner_stops if not self._ruled_out(stop, here)
            ]
            stops += [_stop_onto(stop, (here,)) for stop in inner_stops]
            for way in inner_ways:
                if way.end.kind == END_PARAMETER and way.end.def_ == callee:
                    if caller is None:
                        # No caller hands the parameter its value (2.1's stops, as the bind reader stops there).
                        what = "; ".join(self._callers_of(callee).stops)
                        stops.append(
                            SourceStop(STOP_CALLERS, at, what, way.through + (here,))
                        )
                        continue
                    handed_ways, handed_stops = self._argument(
                        caller,
                        callee,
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
        caller: Caller,
        callee: DefKey,
        parameter: str,
        at: StmtKey,
        scope: Any,
        classes: _Classes,
        steps: _Steps = (),
    ) -> _Read:
        """The ways of what *caller* hands *callee*'s *parameter*, at *steps*: the map's 2.5 ``argument_for``, its
        expression read here in the caller at *at* (a default left, in the callee, where it is a constant).  *at* is
        ORIGIN's own statement of the call, not 2.5's ``at`` (the switch design's problem 2: 2.5 reads the statement
        another way, and the switch changes no output)."""
        handed = self.handed.argument_for(caller, callee, parameter, steps)
        if handed.how in (AT_FILLED, AT_DEFAULT) and handed.expr is not None:
            return self._value(handed.expr, at, scope, classes, steps)
        reason = STOP_EXPRESSION if handed.how == AT_EXPRESSION else STOP_SPREAD
        return [], [SourceStop(reason, at, handed.why)]

    def _ruled_out(self, read: Union[SourceWay, SourceStop], here: Through) -> bool:
        """Whether no run reaches a place *read* passes in a callee, over the calls it came through from that callee out
        to *here*'s call and on outward (the measure step, design draft 2 section 1, with the auditor's R146 / R150).

        A place in def g is read by the map's 2.2 ``rules_out(place, g, route)``, mask FULL, over each route: the
        chain from a step into g out to *here*'s call (:func:`_chain`), continued by each of :meth:`_continuations`.
        It is ruled out where every route of every step into g rules it out: the place is in one of those runs, and
        a def met twice on a way is not told apart (the auditor's R154).  At a call that is no caller (a send),
        nothing is ruled out: it hands the callee nothing (draft 2 section 4)."""
        if here.caller is None:
            return False
        steps = read.through + (here,)
        continuations = self._continuations(here)
        for place in _places_on_path(read):
            try:
                scope = self._scope_of(place)
            except ViewError:
                continue
            chains = [
                _chain(steps, index)
                for index, step in enumerate(steps)
                if step.callee == scope
            ]
            if chains and all(
                chain is not None
                and all(
                    self._rules_out_over(place, scope, chain + more)
                    for more in continuations
                )
                for chain in chains
            ):
                return True
        return False

    def _rules_out_over(
        self, place: StmtKey, scope: DefKey, route: tuple[Caller, ...]
    ) -> bool:
        """2.2 ``rules_out`` of *place* in *scope* over *route*, mask FULL, read once per (place, scope, each step's
        site / via / launched) (draft 2 section 5)."""
        key = (
            place,
            scope,
            tuple((one.site.site, one.via, one.launched) for one in route),
        )
        found = self._rules_out.get(key)
        if found is None:
            found = self._rules_out[key] = self.handed.rules_out(place, scope, route)
        return found

    def _continuations(self, here: Through) -> list[tuple[Caller, ...]]:
        """What continues a path out of *here*'s call (draft 2 sections 1 and 2): each of 2.3's routes into its callee
        that starts at the call, its calls after the first, cut after the first step (the call itself included) that
        forwards (2.3 ``forwards``) where the def holding it has callers not every one (:func:`_whole`).  A call no
        route starts at has one empty continuation."""
        caller = here.caller
        assert caller is not None
        key = (caller.site.site, here.callee)
        found = self._continued.get(key)
        if found is None:
            unique: dict[tuple[Any, ...], tuple[Caller, ...]] = {}
            for route in self._routes_into(here.callee):
                if route.calls[0].site.site != caller.site.site:
                    continue
                inner: Any = here.callee
                calls = route.calls
                for index, step in enumerate(route.calls):
                    scope = step.site.scope
                    if (
                        isinstance(scope, DefKey)
                        and forwards(self.view, step, inner)
                        and not _whole(self._callers_of(scope))
                    ):
                        calls = route.calls[: index + 1]
                        break
                    inner = scope
                more = calls[1:]
                spelled = tuple((one.site.site, one.via, one.launched) for one in more)
                unique.setdefault(spelled, more)
            found = self._continued[key] = list(unique.values()) or [()]
        return found

    def _routes_into(self, def_: DefKey) -> list[Route]:
        """2.3 ``routes`` into *def_*, capped as ENTRY's (``route_hops``), read once."""
        found = self._routes.get(def_)
        if found is None:
            found = self._routes[def_] = routes(
                self.view, self.entry.sites, def_, hops=route_hops()
            )
        return found

    def _callers_of(self, def_: DefKey) -> Callers:
        """2.1 ``callers_of`` *def_*, read once."""
        found = self._callers.get(def_)
        if found is None:
            found = self._callers[def_] = self.entry.sites.callers_of(def_)
        return found

    def _is_caller(self, call: Any, callee: DefKey) -> bool:
        """Whether 2.1 reads the call site *call* as a caller of *callee*: a call into it, not a send."""
        return any(one.site.site == call.site for one in self._callers_of(callee).calls)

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
        today's ``_run_calls``), the route ruled out where its bindings decide a test against *statement* (2.2's
        ``rules_out``, each name read by its bindings, every parameter's handed ones known)."""
        if names is None:
            names = sorted(set(self.stand_in.params_tested(statement, def_)))
        if not names:
            return []
        found: list[RunCall] = []
        for chain in self.entry.routes(def_):
            sites = chain.calls
            # 2.2's gathering, the full one (no mask), on this route.
            constants = self.handed.handed_constants(def_, names, sites, at=statement)
            given: list[Handed] = []
            for name in names:
                # Bound again on the way to *statement* only (2.2's `at`, cause (xv)): a binding below it that
                # no loop brings back leaves the parameter's own value there.
                if self.handed.bound_again(name, def_, sites, at=statement):
                    if name in constants:
                        value = repr(constants[name])
                        given.append(Handed(parameter=name, value=value, how=BOUND))
                    else:
                        given.append(Handed(parameter=name, how=UNKNOWN))
                    continue
                given.append(self.written(name, def_, sites))
            spelled = chain.spelled
            found.append(
                RunCall(
                    at=spelled[0],
                    chain=spelled,
                    handed=tuple(given),
                    # 2.2's rule by binding on every parameter the route hands: a ruling is a fact of the route,
                    # not of the names a print shows (the auditor's R189q).
                    ruled_out=self.handed.rules_out(statement, def_, sites),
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

    # --- RunHanded's spelling ---------------------------------------------------------------------------

    def written(self, name: str, def_: DefKey, sites: Sequence[Caller]) -> Handed:
        """What the route *sites* hands *def_*'s *name*, read where it is written (today's _written): RunHanded's
        spelling, ORIGIN's own, of 2.2's :meth:`~bamboo.codemap.core.handed.Handed.handed_step` stop (the map's
        A16: the one walk constant reads too), placed at the stopping call; its parameter is the step's, the outer
        one's after a forwarder, as today.

        - ``argument`` / ``route-end``: LITERAL for a constant, else EXPRESSION, by expr_facts' text.  A route-end is
          still spelled EXPRESSION, as today: the route stopped, not the code (spelling it apart is a later question).
        - ``default``: DEFAULT, the default's text.
        - ``bound-again``: a forwarder whose outer parameter the rest of the route binds again before the call
          (cause (xii)): ``bound again`` with 2.2's ``bound`` value there, or ``unknown`` where it gives none.
        - ``unknown`` / ``no-argument`` (no argument the views give, causes (xiii) / (xiv): not the default) and
          ``spread``: ``unknown``.  ``no-route``: ``unknown``, at no place."""
        step = self.handed.handed_step(name, def_, sites)
        if step.caller is None or step.def_ is None:
            return Handed(parameter=name, how=UNKNOWN)
        at = self.entry.spell(step.caller.site)
        if step.kind == "bound-again" and step.at is not None:
            value = self.handed.bound(step.name, step.def_, step.rest, step.at)
            if value is shared.UNSET:
                return Handed(parameter=step.name, how=UNKNOWN, at=at)
            return Handed(parameter=step.name, value=repr(value), how=BOUND, at=at)
        if step.kind in ("argument", "route-end", "default") and step.expr is not None:
            facts = self.stand_in.expr_facts(step.expr)
            if step.kind == "default":
                how = DEFAULT
            else:
                how = LITERAL if facts.kind == KIND_CONSTANT else EXPRESSION
            return Handed(parameter=step.name, value=facts.text, how=how, at=at)
        return Handed(parameter=step.name, how=UNKNOWN, at=at)


def _at_steps(text: str, steps: _Steps) -> str:
    """*text* with the element places still to take, as a stop's *what*: ``pair()[0]``."""
    return text + "".join(f"[{one}]" for one in steps)


def _places_on_path(read: Union[SourceWay, SourceStop]) -> list[StmtKey]:
    """Each place *read*, read in a callee, passes there (draft 2 section 1, today's ``_places_in`` read along the
    whole path): each call on its way out (each Through's *at*), where it ends (a parameter's end has none: it is
    read on at the call), and each binding or return of several it came through (*chosen*)."""
    places = [one.at for one in read.through]
    if isinstance(read, SourceStop) or read.end.kind != END_PARAMETER:
        places.append(read.at)
    if isinstance(read, SourceWay):
        places += read.chosen
    return places


def _chain(steps: tuple[Through, ...], index: int) -> Optional[tuple[Caller, ...]]:
    """The calls from *steps*' step *index* out to its last, as 2.2 reads a route (innermost first), or None where
    there is none to read.  *steps* is the order the value went, not a chain of calls: where the value went into a
    call's argument and came out again, the calls on that detour are not calls into the def before them.  So from
    each step the next is the later one whose callee is the def holding the step's call (the auditor's R154).
    None where that is not one step (a def met again further out), where the chain does not reach the last step,
    or where a step on it is no caller (a send: draft 2 section 4, a path is not read past it)."""
    chain = [steps[index]]
    rest = list(steps[index + 1 :])
    while rest:
        holder = chain[-1].site.scope
        into = [number for number, one in enumerate(rest) if one.callee == holder]
        if len(into) != 1:
            break
        chain.append(rest[into[0]])
        rest = rest[into[0] + 1 :]
    if chain[-1] is not steps[-1]:
        return None
    callers = tuple(one.caller for one in chain)
    if any(one is None for one in callers):
        return None
    return callers  # type: ignore[return-value]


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
