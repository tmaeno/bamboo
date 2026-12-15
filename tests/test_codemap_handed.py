"""``bamboo.codemap.core.handed``: the constants a route of calls hands a definition, and the statements they rule
out -- the shared parts' 2.2 (x13_cx/p225/design.md draft 3), with the temporary parity masks."""

from __future__ import annotations

import collections
import textwrap
from pathlib import Path

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import handed as handed_mod
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.evaluator import NOT_KNOWN, Env, Known, Shape
from bamboo.codemap.core.flowview import ValueStop, ViewError
from bamboo.codemap.core.keys import AttributeKey, Binding, DefKey, Module, Span
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"

_SOURCE = """\
def target(mode, flag):
    if mode == "a":
        read = 1
    return flag

def fwd(mode, flag):
    return target(mode, flag)

def call_a():
    return fwd("a", 1)

def call_b():
    return fwd("b", 2)

def target2(mode, x):
    mode = "c"
    if mode == "c":
        read = 1
    return x

def call2():
    return target2("a", 0)

def shaped():
    return target(["x"], 0)
"""


def _key(qualname: str) -> DefKey:
    return DefKey(Module(FIXTURE, f"{PACKAGE}/m.py"), qualname, 0)


def _setup(tmp_path: Path, source: str = _SOURCE) -> tuple[view.FlowView, view.Sites, handed_mod.Handed]:
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(source))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    flow = view.FlowView(calls.index)
    return flow, sites, handed_mod.Handed(flow)


def _at(flow: view.FlowView, def_: DefKey, line: int):
    return next(ref.key for ref in flow.stmts_of(def_) if ref.key.line == line)


def _route(flow, sites, def_, lines):
    found = view.routes(flow, sites, def_)
    return next(one.calls for one in found if tuple(c.site.site.span.line for c in one.calls) == lines)


def test_a_route_hands_its_own_constants_and_rules_out_per_chain(tmp_path):
    """Two outer callers through one forwarder hand two constant sets, one per chain; the read is ruled out on the
    chain whose constant decides its test against it and kept on the other (the auditor's Q373); the one-call route
    sees no constant through the forwarder (the parity scope of ORIGIN's r3)."""
    flow, sites, handed = _setup(tmp_path)
    target, place = _key("target"), _at(flow, _key("target"), 3)
    route_a, route_b = _route(flow, sites, target, (7, 10)), _route(flow, sites, target, (7, 13))
    assert handed.handed_constants(target, ["mode"], route_a, at=place) == {"mode": "a"}
    assert handed.handed_constants(target, ["mode"], route_b, at=place) == {"mode": "b"}
    assert not handed.rules_out(place, target, route_a)
    assert handed.rules_out(place, target, route_b)
    assert handed.handed_constants(target, ["mode"], route_b[:1], at=place) == {}
    assert not handed.rules_out(place, target, route_b[:1])


_DECIDED_ELSEWHERE = """\
def t2(flag, sim):
    if sim is not None:
        flag = True
    if flag:
        read = 1
    return 0

def c2():
    return t2(False, None)
"""


def test_rules_out_reads_every_parameter_of_the_route(tmp_path):
    """The auditor's R189 1 (the querier's C2_NONE): ``read`` is tested by ``flag`` alone, but ``sim`` decides
    whether ``flag = True`` runs.  rules_out knows every parameter the route hands, so with sim None the binding again
    does not run, flag stays False, and line 5 is ruled out -- as Python does not run it.  (A rule knowing only the
    place's tested names could not tell, and would lose this sound ruling.)"""
    flow, sites, handed = _setup(tmp_path, _DECIDED_ELSEWHERE)
    target, place = _key("t2"), _at(flow, _key("t2"), 5)
    route = _one_route(flow, sites, "t2")
    assert handed.rules_out(place, target, route)
    assert not handed.rules_out(_at(flow, target, 6), target, route)


class _Viewed:
    """A FlowView seen through: it counts bindings_of's reads per scope, and value_of raises for the bindings of the
    name *raising* (as value_of does for a binding it cannot read)."""

    def __init__(self, flow: view.FlowView, raising: str = "") -> None:
        self.flow, self.raising = flow, raising
        self.bindings_read: collections.Counter = collections.Counter()

    def bindings_of(self, scope):
        self.bindings_read[scope] += 1
        return self.flow.bindings_of(scope)

    def value_of(self, binding):
        if binding.name == self.raising:
            raise ViewError(f"no binding of {binding.name!r}")
        return self.flow.value_of(binding)

    def __getattr__(self, name):
        return getattr(self.flow, name)


def _again_before(flow: view.FlowView, def_: DefKey, name: str) -> list:
    """again's reading before the index: the def's bindings_of, filtered by name, the parameter's own left out."""
    found = []
    for ref in flow.bindings_of(def_):
        if ref.binding.name == name:
            value = flow.value_of(ref.binding)
            if not (isinstance(value, ValueStop) and value.kind == "parameter"):
                found.append(ref.binding)
    return found


def test_again_reads_each_defs_bindings_once_and_answers_as_before(tmp_path):
    """The auditor's Q388: again reads bindings_of once per def, whatever names are asked and how often, and answers
    as before -- ``mode = "c"`` binds target2's mode again, its parameter and the others' names do not -- with a fresh
    list each time."""
    flow, _sites, _handed = _setup(tmp_path)
    counting = _Viewed(flow)
    handed = handed_mod.Handed(counting)  # type: ignore[arg-type]
    asks = [(_key("target2"), "mode"), (_key("target2"), "x"), (_key("target2"), "read"), (_key("target"), "mode")]
    for def_, name in asks * 2:
        assert handed.again(def_, name) == _again_before(flow, def_, name)
    assert len(handed.again(_key("target2"), "mode")) == 1 and handed.again(_key("target"), "mode") == []
    assert counting.bindings_read == {_key("target2"): 1, _key("target"): 1}
    handed.again(_key("target2"), "mode").clear()
    assert len(handed.again(_key("target2"), "mode")) == 1


def test_again_reads_value_of_on_the_asked_names_bindings_only(tmp_path):
    """The auditor's Q389: value_of may raise, so the parameter test runs on the asked name's bindings only -- a
    binding of another name it cannot read raises nothing on this ask, and one of the asked name raises on every ask,
    as before the index."""
    flow, _sites, _handed = _setup(tmp_path)
    handed = handed_mod.Handed(_Viewed(flow, raising="read"))  # type: ignore[arg-type]
    assert [one.name for one in handed.again(_key("target2"), "mode")] == ["mode"]
    for _ in range(2):
        with pytest.raises(ViewError):
            handed.again(_key("target2"), "read")


def test_a_binding_again_and_a_display(tmp_path):
    """The gathering reads a parameter bound again through the one binding the route leaves (bound_on_route): target2
    hands "a" but binds ``mode = "c"`` before its test, so the place reads "c" and is not ruled out; and a display as
    its shape (a list of one item, decided by nothing since it may change in place)."""
    flow, sites, handed = _setup(tmp_path)
    target2, place2 = _key("target2"), _at(flow, _key("target2"), 18)
    route2 = _route(flow, sites, target2, (22,))
    assert handed.handed_constants(target2, ["mode"], route2, at=place2) == {"mode": "c"}
    assert not handed.rules_out(place2, target2, route2)
    target, place = _key("target"), _at(flow, _key("target"), 3)
    shaped = _route(flow, sites, target, (25,))
    full = handed.handed_constants(target, ["mode"], shaped, at=place)
    assert isinstance(full["mode"], calls_mod.Displayed) and len(full["mode"]) == 1
    assert not handed.rules_out(place, target, shaped)


_ARGUMENT_SOURCE = """\
def via_local(v):
    w = v
    return w

def dflt(v=7):
    return v

def dflt_expr(v=len("ab")):
    return v

def use(n):
    a = via_local(11)
    b = via_local(12)
    d = dflt()
    e = dflt_expr()
    f = via_local(*n)
    return a, b, d, e, f
"""


def test_a_parameter_end_is_read_at_each_call(tmp_path):
    """The shared parts' 2.5 (ORIGIN's ``_argument``): what a call hands a parameter its callee's return reaches --
    directly or not, ``w = v; return w`` here -- is that call's argument, read in the caller at the call's statement,
    one value per call; a default only where it is a constant; else a stop (a spread, a default that is no constant)."""
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(_ARGUMENT_SOURCE))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    flow = view.FlowView(calls.index)
    handed = handed_mod.Handed(flow)

    def caller_at(def_: DefKey, line: int) -> view.Caller:
        return next(one for one in sites.callers_of(def_).calls if one.site.site.span.line == line)

    via_local, dflt, dflt_expr = _key("via_local"), _key("dflt"), _key("dflt_expr")
    first, second = (handed.argument_for(caller_at(via_local, line), via_local, "v", (0,)) for line in (12, 13))
    assert (first.how, flow.constant_value(first.expr), first.at.line, first.steps) == ("filled", 11, 12, (0,))
    assert (second.how, flow.constant_value(second.expr), second.at.line) == ("filled", 12, 13)
    left = handed.argument_for(caller_at(dflt, 14), dflt, "v")
    assert (left.how, flow.constant_value(left.expr), left.at) == ("default", 7, None)
    expression = handed.argument_for(caller_at(dflt_expr, 15), dflt_expr, "v")
    assert (expression.how, expression.expr, expression.why) == ("expression", None, "len('ab')")
    spread = handed.argument_for(caller_at(via_local, 16), via_local, "v")
    assert (spread.how, spread.expr) == ("spread", None)


_IN_A_LAMBDA = """\
def target(mode):
    return mode

def outer():
    pick = lambda v: target(v)
    return pick("a")
"""


def test_the_statement_holding_a_call_is_8_3s_in_a_lambda_too(tmp_path):
    """The auditor's Q385: Handed reads "the statement holding a call" as 8.3 statement_of does -- a call in a lambda
    is held by the statement holding the lambda (``pick = lambda v: target(v)``), not left as the call's span."""
    flow, sites, handed = _setup(tmp_path, _IN_A_LAMBDA)
    (caller,) = sites.callers_of(_key("target")).calls
    held = handed.statement_of(caller)
    assert held == flow.statement_of(caller.site.site.span) and held.line == 5 and held.col == 4
    assert held != caller.site.site.span


_MUTABLE_SOURCE = """\
def target(opts):
    opts.append(1)
    if opts:
        read = 1
    return 0

def call_target():
    return target([])

def tup(mode):
    if mode == ("a", "b"):
        read = 1
    return 0

def call_tup():
    return tup(("x", "y"))

def rebound(flag, mode):
    if flag:
        mode = "x"
    if mode == "x":
        read = 1
    return 0

def call_rebound():
    return rebound([1], "y")

def tnot(x):
    if not x:
        read = 1
    return 0

def call_tnot():
    return tnot((1, 2))

def inner(level):
    if level == 3:
        return 0
    read = 1
    return read

def outer(opts, level):
    opts.append(1)
    if opts:
        level = 5
    return inner(level)

def call_outer():
    return outer([], 3)
"""


def _one_route(flow, sites, name):
    (route,) = view.routes(flow, sites, _key(name))
    return route.calls


def test_a_value_that_may_change_in_place_decides_nothing(tmp_path):
    """The auditor's Q397 (the map's A397): ``opts.append(1)`` before ``if opts:`` -- the ``[]`` the call hands is not
    the value at the test, so it rules nothing out, though the gathered constants keep it; a tuple of scalars still
    decides (``("x", "y")`` against ``("a", "b")``); a list deciding a rebinding's test (``mode = "x"`` under ``if
    flag:``, ``flag=[1]``) does not choose the binding again's value."""
    flow, sites, handed = _setup(tmp_path, _MUTABLE_SOURCE)
    target, place = _key("target"), _at(flow, _key("target"), 4)
    route = _one_route(flow, sites, "target")
    assert not handed.rules_out(place, target, route)
    kept = handed.handed_constants(target, ["opts"], route, at=place)["opts"]
    assert isinstance(kept, calls_mod.Displayed) and kept.kind is list and len(kept) == 0
    own = Binding(flow._span(flow.node_of(target)), "opts")
    # the Env hands the list as its Shape, read for identity and type only (7.6a2's commit 3): `if opts:` stays open
    assert handed.binding_env(target, route).value(own) == Known(Shape("list", 0), "handed")
    tup, tup_place = _key("tup"), _at(flow, _key("tup"), 12)
    held = Binding(flow._span(flow.node_of(tup)), "mode")

    class Holding(Env):
        def value(self, key):  # type: ignore[no-untyped-def]
            return Known(("x", "y")) if key == held else NOT_KNOWN

    assert handed.points.ruled_out(tup_place, tup, Holding())  # a settled tuple's items decide
    assert not handed.rules_out(tup_place, tup, _one_route(flow, sites, "tup"))  # a display's shape: length only
    rebound, rebound_place = _key("rebound"), _at(flow, _key("rebound"), 22)
    rebound_route = _one_route(flow, sites, "rebound")
    assert handed.bound_again("mode", rebound, rebound_route, at=rebound_place)
    assert handed.handed_constants(rebound, ["mode"], rebound_route, at=rebound_place) == {}


def test_a_tuple_displays_shape_still_decides_and_a_list_read_for_a_rebinding_is_not(tmp_path):
    """The auditor's Q399: a tuple display's shape claims only its length, which nothing changes in place, so
    ``tnot((1, 2))`` still rules out ``if not x:``'s body; and the querier's R149b fixture -- ``opts.append(1);
    if opts: level = 5`` before ``inner(level)`` under ``outer([], 3)`` -- is not ruled out along (inner's call,
    outer's): the ``[]`` read through _constants would rule ``level = 5`` out and let the handed 3 decide ``if level ==
    3: return 0``, where level is 5 at run time.  A filter at ruled_out_by alone would not catch it."""
    flow, sites, handed = _setup(tmp_path, _MUTABLE_SOURCE)
    tnot, tnot_place = _key("tnot"), _at(flow, _key("tnot"), 30)
    tnot_route = _one_route(flow, sites, "tnot")
    shape = handed.handed_constants(tnot, ["x"], tnot_route, at=tnot_place)["x"]
    assert isinstance(shape, calls_mod.Displayed) and shape.kind is tuple
    assert handed.rules_out(tnot_place, tnot, tnot_route)
    inner, inner_place = _key("inner"), _at(flow, _key("inner"), 37)
    (inner_call,) = sites.callers_of(inner).calls
    (outer_call,) = sites.callers_of(_key("outer")).calls
    path = (inner_call, outer_call)
    assert handed.handed_constants(inner, ["level"], path, at=inner_place) == {}
    assert not handed.rules_out(inner_place, inner, path)


_DETOUR_SOURCE = """\
def hdet(flag):
    if flag:
        return 31
    return 32

def kdet(on, v):
    return v

def gdet(v):
    return kdet(True, v)

def cdet(flag):
    return gdet(hdet(flag))

def outer_c():
    return cdet(True)
"""


def test_a_route_step_that_is_no_call_into_the_def_before_it_hands_nothing(tmp_path):
    """The auditor's Q403 (the querier's detour, R154): in ``gdet(hdet(flag))``, the value comes back out of hdet's
    call into gdet's argument; a route that takes hdet's call as the step into gdet is no call chain.  Bound against
    gdet anyway, hdet's call would hand gdet's ``v`` the name ``flag``, and outer_c's ``True`` would stand for kdet's
    ``v`` -- which is hdet's 31 or 32.  The step does not reach gdet, so nothing is read there: UNSET; and argument_for
    stops.  The real chain (kdet's call, gdet's call, cdet's call) reads ``hdet(flag)``, no constant, as before."""
    flow, sites, handed = _setup(tmp_path, _DETOUR_SOURCE)

    def call_in(callee: str, scope: str):
        (one,) = [c for c in sites.callers_of(_key(callee)).calls if c.site.scope == _key(scope)]
        return one

    kdet_call, gdet_call = call_in("kdet", "gdet"), call_in("gdet", "cdet")
    hdet_call, cdet_call = call_in("hdet", "cdet"), call_in("cdet", "outer_c")
    detour = (kdet_call, hdet_call, cdet_call)
    assert handed.constant("v", _key("kdet"), detour) is handed_mod.UNSET
    assert handed.arguments(hdet_call, _key("gdet")) == {}
    assert handed.argument_for(hdet_call, _key("gdet"), "v").how == "spread"
    chain = (kdet_call, gdet_call, cdet_call)
    assert handed.constant("v", _key("kdet"), chain) is handed_mod.UNSET
    assert handed.constant("on", _key("kdet"), chain) is True


_REBOUND_SOURCE = """\
def btarget(x, flag):
    if x is None:
        return 0
    if flag:
        x = None
    read = 1
    return read

def bcall():
    return btarget("abc", True)
"""


def test_a_parameter_bound_again_below_a_test_is_read_there_with_its_own_value(tmp_path):
    """Lock (i) (5d83de83), flipped at 7.6a2's commit 1.  7.6a's design 1.6: on bcall's route, btarget's ``x`` is
    bound again to None at line 5 (``flag`` is True), so
    its value at the place (line 6) is None.  The early exit's test at line 2 reads the parameter's own value,
    "abc": the exit is not taken and line 6 runs.  Today's rule hands the place's value to every test on the place
    by the bare name, so it rules line 6 out -- a wrong "never runs".  Read by binding, line 2's ``x`` is reached
    by the parameter alone and nothing is ruled out.  The querier's lock (ii) holds run_calls' path the same way."""
    flow, sites, handed = _setup(tmp_path, _REBOUND_SOURCE)
    target = _key("btarget")
    place = _at(flow, target, 6)
    route = _route(flow, sites, target, (10,))
    assert handed.bound_again("x", target, route, at=place)
    assert handed.handed_constants(target, ["x"], route, at=place) == {"x": None}
    assert not handed.rules_out(place, target, route)


_AT_SOURCE = """\
def gen(tasks, n=None):
    top = n
    if n is None:
        none = n
    for task in tasks:
        if n is not None and task:
            n -= 1
    return n

def caller():
    return gen([1, 2])

def inner(y, m):
    if y is None:
        return 0
    there = 1
    return there

def outer(x, m):
    r = inner(x, m)
    x = None
    return r

def call_outer():
    return outer("a", True)

def outer2(x, flag):
    if flag:
        x = None
    return inner(x, flag)

def call_outer2(f):
    return outer2("a", f)
"""


def test_a_binding_again_that_cannot_reach_the_statement_asked_about_does_not_count(tmp_path):
    """Cause (xv) (the auditor's R200; the querier's getTasksToBeProcessed_JEDI 3225 / 3237 shape): ``n -= 1`` in the
    loop at line 7 reaches line 2 on no way, so at line 2 n is not bound again and the default None is handed; at
    line 8, below the loop, it is.  An ``at`` the views cannot read keeps every binding again (fail closed)."""
    flow, sites, handed = _setup(tmp_path, _AT_SOURCE)
    gen = _key("gen")
    route = _route(flow, sites, gen, (11,))
    top, below = _at(flow, gen, 2), _at(flow, gen, 8)
    assert not handed.bound_again("n", gen, route, at=top)
    assert handed.handed_constants(gen, ["n"], route, at=top) == {"n": None}
    assert handed.bound_again("n", gen, route, at=below)
    nowhere = Span(top.module, 999, 0, 999, 1)
    assert handed.bound_again("n", gen, route, at=nowhere)
    assert not handed.raised


def test_a_forwarder_hands_its_constant_where_its_binding_again_cannot_reach_the_call(tmp_path):
    """R200 2: outer binds x again below its call of inner, with nothing ruling it out on the route, and it reaches the
    call on no way: constant() at the forwarder hands outer's route's "a" (today: bound again, then UNSET), and
    inner's ``y is None`` exit is decided -- ``there`` runs.  outer2's binding again (under a flag its caller does not
    hand) reaches its call, so y stays UNSET."""
    flow, sites, handed = _setup(tmp_path, _AT_SOURCE)
    inner = _key("inner")
    by_outer = {one.calls[-1].site.scope.qualname: one.calls for one in view.routes(flow, sites, inner)
                if len(one.calls) == 2}
    through, through2 = by_outer["call_outer"], by_outer["call_outer2"]
    there = next(ref.key for ref in flow.stmts_of(inner) if ref.stmt_type == "Assign")
    assert handed.constant("y", inner, through) == "a"
    assert not handed.rules_out(there, inner, through)
    assert handed.constant("y", inner, through2) is handed_mod.UNSET
    assert not handed.raised


_STEP_SOURCE = """\
def leaf(a, b=7, **kw):
    return a

def direct():
    return leaf(1)

def via(p, q):
    return leaf(p, q)

def via_top():
    return via("x", 2)

def lonely(p):
    return leaf(p)

def rebinder(p, flag):
    if flag:
        p = 3
    return leaf(p, flag)

def call_rebinder(f):
    return rebinder("y", f)

def missing():
    return leaf()
"""


def test_the_shared_step_says_where_and_why_a_walk_stops(tmp_path):
    """7.6a's design A16 (the auditor's R203): one kind per stop, and constant read off it as today's."""
    flow, sites, handed = _setup(tmp_path, _STEP_SOURCE)
    leaf = _key("leaf")
    routes = {tuple(c.site.scope.qualname for c in one.calls): one.calls for one in view.routes(flow, sites, leaf)}

    def step(name, *callers):
        return handed.handed_step(name, leaf, routes[callers])

    assert handed.handed_step("a", leaf, ()).kind == "no-route"
    assert (step("a", "direct").kind, handed.constant("a", leaf, routes[("direct",)])) == ("argument", 1)
    assert (step("b", "direct").kind, handed.constant("b", leaf, routes[("direct",)])) == ("default", 7)
    assert step("kw", "direct").kind == "spread" and step("zz", "direct").kind == "no-argument"
    forwarded = step("a", "via", "via_top")
    assert (forwarded.kind, forwarded.index, forwarded.def_, forwarded.name) == ("argument", 1, _key("via"), "p")
    assert handed.constant("a", leaf, routes[("via", "via_top")]) == "x"
    ended = step("a", "lonely")
    assert ended.kind == "route-end" and handed.constant("a", leaf, routes[("lonely",)]) is handed_mod.UNSET
    again = step("a", "rebinder", "call_rebinder")
    assert (again.kind, again.index, again.def_, again.name) == ("bound-again", 0, _key("rebinder"), "p")
    assert again.rest == routes[("rebinder", "call_rebinder")][1:] and again.at is not None
    assert step("b", "rebinder", "call_rebinder").kind == "route-end"
    assert step("a", "missing").kind == "unknown"
    assert not handed.raised


_SHAPE_SOURCE = """\
def lnone(x):
    if x is None:
        return 0
    return 1

def call_lnone():
    return lnone([1])

def snone(x):
    if x is None:
        return 0
    return 1

def call_snone():
    return snone({1, 2})

def ltrue(x):
    if x is True:
        return 0
    return 1

def call_ltrue():
    return ltrue([])

def ltruth(x):
    if x:
        return 0
    return 1

def call_ltruth():
    return ltruth([1])

def lmut(x):
    x.clear()
    if x:
        return 0
    return 1

def call_lmut():
    return lmut([1])

def ltup(x, y):
    if x == y:
        return 0
    if x == ():
        return 2
    return 1

def call_ltup():
    return ltup([], ())

def dnone(criteria):
    if criteria == {}:
        return 0
    return 1

def call_dnone():
    return dnone({"a": 1})

def lagain(x=None, flag=False):
    if flag:
        x = [1]
    if x is not None:
        y = 1
    else:
        y = 2
    return y

def call_lagain():
    return lagain(flag=True)
"""


def test_a_list_or_set_display_handed_is_its_shape_for_identity_and_type_only(tmp_path):
    """7.6a2's commit 3 (the design's 3.3 / A10; the auditor's R215), cause (iii) "a list / set display handed as
    its Shape": a list or set display a route hands, or a binding again gives, reaches Point as its Shape, which
    decides ``is`` against a singleton and equality with a tuple Shape -- neither changes in place -- and nothing
    else.  Each case says whether it fails on 23f921e5 (where the Env read such a display as NOT_KNOWN) or holds on
    both."""
    flow, sites, handed = _setup(tmp_path, _SHAPE_SOURCE)

    def ruled(name: str, line: int) -> bool:
        def_ = _key(name)
        return handed.rules_out(_at(flow, def_, line), def_, _one_route(flow, sites, name))

    # fail on 23f921e5: `is` against a singleton is decided for a list and a set display
    assert ruled("lnone", 3) and not ruled("lnone", 4)
    assert ruled("snone", 11) and not ruled("snone", 12)
    assert ruled("ltrue", 19) and not ruled("ltrue", 20)
    # holds on both: truth is never read from a Shape -- not as handed, not after `x.clear()` changes it in place
    assert not ruled("ltruth", 27) and not ruled("ltruth", 28)
    assert not ruled("lmut", 36) and not ruled("lmut", 37)
    # fails on 23f921e5: a list Shape is unequal to a tuple Shape (`[] == ()` is False)
    assert ruled("ltup", 44)
    # holds on both: against a tuple written in the test Point leaves a list Shape unknown (sound, not decided)
    assert not ruled("ltup", 46)
    # holds on both: a dict display gives no Shape and stays NOT_KNOWN, so `criteria == {}` is not decided
    dnone = _key("dnone")
    own = Binding(flow._span(flow.node_of(dnone)), "criteria")
    assert handed.binding_env(dnone, _one_route(flow, sites, "dnone")).value(own) is NOT_KNOWN
    assert not ruled("dnone", 54)
    # fails on 23f921e5: a binding again to a list display decides `is not None`, so its else arm is out
    assert ruled("lagain", 66) and not ruled("lagain", 64)
    assert not handed.raised


def test_an_env_built_for_bindings_answers_not_known_for_an_attribute_key(tmp_path):
    """Spec v0.43.3 (7.6, Env): an Env answers not_known for a key it does not supply.  HandedEnv and its
    parameters-only form are built for bindings; asked an AttributeKey -- what Point asks once an attribute carries
    its key (switch (2)) -- they answer NOT_KNOWN and raise nothing.  Fails on 28bed15e, where both read the key's
    ``stmt`` (AttributeError).  The base Env says the same, and a binding is answered as before."""
    flow, sites, handed = _setup(tmp_path, _SHAPE_SOURCE)
    dnone = _key("dnone")
    env = handed.binding_env(dnone, _one_route(flow, sites, "dnone"))
    asked = AttributeKey(dnone.module, "ST_done")
    assert Env().value(asked) is NOT_KNOWN
    assert env.value(asked) is NOT_KNOWN
    assert env.params_only().value(asked) is NOT_KNOWN
    own = Binding(flow._span(flow.node_of(dnone)), "criteria")
    assert env.value(own) is NOT_KNOWN  # its own kind of key, read as in the display test above
    assert not handed.raised


# --- the flow view's scope stop (step 5a-3; R620): bound_again and the per-read narrowing key on it -------------

_SCOPES_SOURCE = """\
def use(x):
    return x


def nl(mode):
    def setter():
        nonlocal mode
        mode = "z"
    setter()
    return use(mode)


def inner_bind(mode, parts):
    mode = "y"
    return [mode for mode in parts] + [use(mode)]


def narrowed(flag, parts):
    x = 1
    if flag:
        x = 2
    return [x for x in parts] + [use(x)]
"""


def test_bound_again_is_true_where_a_nested_scope_rebinds_or_the_scope_stop_covers_the_read(tmp_path):
    """(b): a nested nonlocal store is a binding again the def's own bindings leave out -- may bind again, never
    "not bound again" (the early return before values_along); (a): the read's statement holds a comprehension binding
    the name, so the view cannot say which writes reach it -- may bind again, never "none reach"."""
    flow, _sites, handed = _setup(tmp_path, _SCOPES_SOURCE)
    nl, inner = _key("nl"), _key("inner_bind")
    assert handed.bound_again("mode", nl, (), at=_at(flow, nl, 10))
    assert handed.bound_again("mode", inner, (), at=_at(flow, inner, 15))


def test_the_per_read_narrowing_says_nothing_under_the_scope_stop(tmp_path):
    """HandedEnv.reaching through the shared reaching_bindings: None (unknown), never [] ("no binding reaches"), where
    the read's statement holds a comprehension binding the name (the outer read of x is covered by the over-stop)."""
    import ast

    from bamboo.codemap.core import expr as E

    flow, _sites, handed = _setup(tmp_path, _SCOPES_SOURCE)
    narrowed = _key("narrowed")
    env = handed_mod.HandedEnv(handed, narrowed, ())
    tree = flow.index.trees[narrowed.module]
    call = next(one for one in ast.walk(tree) if isinstance(one, ast.Call) and getattr(one.func, "id", "") == "use"
                and one.lineno == 22)  # fmt: skip
    read = call.args[0]
    name = flow.expr_of(Span(narrowed.module, read.lineno, read.col_offset, read.end_lineno or read.lineno,
                             read.end_col_offset or 0))  # fmt: skip
    assert isinstance(name, E.Name) and len(name.bindings) == 2
    assert env.reaching(name) is None


def test_bound_says_unset_under_the_scope_stop(tmp_path):
    """Handed.bound: a full values_along whose local is the stop alone matches no binding -- UNSET (fail closed
    already; R620's plant)."""
    flow, _sites, handed = _setup(tmp_path, _SCOPES_SOURCE)
    inner = _key("inner_bind")
    assert handed.bound("mode", inner, (), _at(flow, inner, 15)) is handed_mod.UNSET
