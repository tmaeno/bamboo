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
from bamboo.codemap.core.flowview import ValueStop, ViewError
from bamboo.codemap.core.keys import DefKey, Module
from bamboo.codemap.panda.standin_values import ValueStandIns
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
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index)
    flow = view.FlowView(calls.index)
    return flow, sites, handed_mod.Handed(flow, ValueStandIns(flow))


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


def test_names_narrow_the_parameters_a_rule_out_asks_with(tmp_path):
    """The bind reader's r1 asks with the read's own parameter only (``names``, the auditor's Q380): the test at the
    place reads ``mode``, so asking with ``flag`` alone hands no constant that decides it, though the route hands
    ``flag`` one."""
    flow, sites, handed = _setup(tmp_path)
    target, place = _key("target"), _at(flow, _key("target"), 3)
    route_b = _route(flow, sites, target, (7, 13))
    assert handed.rules_out(place, target, route_b, names=["mode"])
    assert handed.handed_constants(target, ["flag"], route_b, at=place) == {"flag": 2}
    assert not handed.rules_out(place, target, route_b, names=["flag"])
    assert not handed.rules_out(place, target, route_b, names=["absent"])


def test_rules_out_is_ruled_out_by_over_the_gathered_constants(tmp_path):
    """The auditor's Q385: rules_out is handed_constants read by ruled_out_by, so a reader that gathered a route's
    constants for its values asks ruled_out_by with them and gets rules_out's answer, route by route and mask by
    mask; no constants decide nothing."""
    flow, sites, handed = _setup(tmp_path)
    target, place = _key("target"), _at(flow, _key("target"), 3)
    route_a, route_b = _route(flow, sites, target, (7, 10)), _route(flow, sites, target, (7, 13))
    names = ValueStandIns(flow).params_tested(place, target)
    for route in (route_a, route_b, route_b[:1]):
        for mask in (handed_mod.FULL, handed_mod.R1_PARITY, handed_mod.R3_PARITY):
            gathered = handed.handed_constants(target, names, route, at=place, mask=mask)
            assert handed.rules_out(place, target, route, mask=mask) == handed.ruled_out_by(place, target, gathered)
    assert handed.ruled_out_by(place, target, {"mode": "b"}) and not handed.ruled_out_by(place, target, {"mode": "a"})
    assert not handed.ruled_out_by(place, target, {})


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
    handed = handed_mod.Handed(counting, ValueStandIns(flow))  # type: ignore[arg-type]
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
    handed = handed_mod.Handed(_Viewed(flow, raising="read"), ValueStandIns(flow))  # type: ignore[arg-type]
    assert [one.name for one in handed.again(_key("target2"), "mode")] == ["mode"]
    for _ in range(2):
        with pytest.raises(ViewError):
            handed.again(_key("target2"), "read")


def test_a_binding_again_and_a_display_under_each_mask(tmp_path):
    """The full gathering reads a parameter bound again through the one binding the route leaves (bound_on_route) and
    a display as its shape; the TEMPORARY parity masks keep each reader's set of today: r3 skips the binding again
    and keeps scalars only, r1 has no bound_on_route and reads a display by constant_value."""
    flow, sites, handed = _setup(tmp_path)
    target2, place2 = _key("target2"), _at(flow, _key("target2"), 18)
    route2 = _route(flow, sites, target2, (22,))
    assert handed.handed_constants(target2, ["mode"], route2, at=place2) == {"mode": "c"}
    assert not handed.rules_out(place2, target2, route2)
    assert handed.handed_constants(target2, ["mode"], route2, at=place2, mask=handed_mod.R3_PARITY) == {}
    # R1's mechanics only: target2's place is not reached by the parameter's own binding (``mode = "c"`` binds it
    # first), so the bind reader never asks there; R1_PARITY is sound only where the parameter's binding reaches.
    assert handed.handed_constants(target2, ["mode"], route2, at=place2, mask=handed_mod.R1_PARITY) == {"mode": "a"}
    target, place = _key("target"), _at(flow, _key("target"), 3)
    # A place the parameter's binding reaches: R1 rules it out on the chain handing "b", as the full gathering does.
    route_b = _route(flow, sites, target, (7, 13))
    assert handed.rules_out(place, target, route_b, mask=handed_mod.R1_PARITY)
    shaped = _route(flow, sites, target, (25,))
    full = handed.handed_constants(target, ["mode"], shaped, at=place)
    assert isinstance(full["mode"], calls_mod.Displayed) and len(full["mode"]) == 1
    assert handed.handed_constants(target, ["mode"], shaped, at=place, mask=handed_mod.R3_PARITY) == {}
    assert handed.handed_constants(target, ["mode"], shaped, at=place, mask=handed_mod.R1_PARITY) == {"mode": ["x"]}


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
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index)
    flow = view.FlowView(calls.index)
    handed = handed_mod.Handed(flow, ValueStandIns(flow))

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
    the value at the test, so it rules nothing out, under every mask, though the gathered constants keep it; a tuple of
    scalars still decides (``("x", "y")`` against ``("a", "b")``, read as the value under R1_PARITY); a list deciding a
    rebinding's test (``mode = "x"`` under ``if flag:``, ``flag=[1]``) does not choose the binding again's value."""
    flow, sites, handed = _setup(tmp_path, _MUTABLE_SOURCE)
    target, place = _key("target"), _at(flow, _key("target"), 4)
    route = _one_route(flow, sites, "target")
    for mask in (handed_mod.FULL, handed_mod.R1_PARITY, handed_mod.R3_PARITY):
        assert not handed.rules_out(place, target, route, mask=mask)
    kept = handed.handed_constants(target, ["opts"], route, at=place)["opts"]
    assert isinstance(kept, calls_mod.Displayed) and kept.kind is list and len(kept) == 0
    assert not handed.ruled_out_by(place, target, {"opts": []})
    tup, tup_place = _key("tup"), _at(flow, _key("tup"), 12)
    assert handed.rules_out(tup_place, tup, _one_route(flow, sites, "tup"), mask=handed_mod.R1_PARITY)
    assert handed.ruled_out_by(tup_place, tup, {"mode": ("x", "y")})
    rebound, rebound_place = _key("rebound"), _at(flow, _key("rebound"), 22)
    rebound_route = _one_route(flow, sites, "rebound")
    assert handed.bound_again("mode", rebound, rebound_route)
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
