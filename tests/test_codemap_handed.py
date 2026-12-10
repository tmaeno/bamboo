"""``bamboo.codemap.core.handed``: the constants a route of calls hands a definition, and the statements they rule
out -- the shared parts' 2.2 (x13_cx/p225/design.md draft 3), with the temporary parity masks."""

from __future__ import annotations

import textwrap
from pathlib import Path

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import handed as handed_mod
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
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


def _setup(tmp_path: Path) -> tuple[view.FlowView, view.Sites, handed_mod.Handed]:
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(_SOURCE))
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
