"""ORIGIN's measure step (bamboo.querier.origin ``_called`` / ``_ruled_out``): a place a way passes in a callee is read
by the map's 2.2 ``rules_out`` over the calls the way came through from that callee out to the call read, and on
outward over 2.3's routes from the call, cut where a forwarder's callers are not every one; a send rules nothing
out, and a parameter end at it stops (querier-measure-step.draft2.md, the auditor's R146 / R150 / R154).  The
fixture is built as test_querier_origin_returns.py builds its own."""

from __future__ import annotations

import textwrap
from dataclasses import replace
from pathlib import Path as FsPath
from types import SimpleNamespace
from typing import Any, cast

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.keys import DefKey, Module
from bamboo.codemap.core.view import FlowView
from bamboo.querier.entry import Entry
from bamboo.querier.origin import (
    END_CONSTANT,
    END_PARAMETER,
    STOP_CALLERS,
    Origin,
    Through,
    _chain,
)
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
FILE = f"{PACKAGE}/m.py"
M = Module(FIXTURE, FILE)

_SOURCE = """\
def dbm(flag=False):
    if flag:
        return 101
    return 102


def tb(flag=False):
    return dbm(flag)


def copy():
    c = tb()
    if c:  # @COPY
        pass


def adder():
    a = tb(flag=True)
    if a:  # @ADDER
        pass


def tg(x):
    if not x:
        return 51
    return 52


def tuse():
    a = tg((1,))
    b = tg([1])
    if a or b:  # @TUSE
        pass


def leaf(flag):
    if flag:
        return 61
    return 62


def leaf2(flag, on):
    if on:
        return 71
    return 72


class Fw:
    def fwd(self, flag):
        v = leaf(flag)
        w = leaf2(flag, False)
        if v or w:  # @FWD
            pass


def known():
    Fw().fwd(True)


def anyone(obj):
    obj.fwd(False)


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


def idt(v, f):
    if f:
        return v
    return 0


def twice(x):
    return idt(idt(1, False), True)


def usedet(x):
    d = cdet(x)
    e = twice(x)
    if d or e:  # @USEDET
        pass


def handler(flag):
    if flag:
        return 81
    else:
        return flag


def other(flag):
    return 91


def sends():
    s = other(True)
    if s:  # @SENDS
        pass


def only(flag):
    o = hdet(flag)
    if o:  # @ONLY
        pass


def the_one():
    only(True)
"""

#: what a list may be every one by that ORIGIN would have to say, and what it need not (3.15.138)
SAID = [{"closed_by": ("no_runtime_methods",)}, {"closed_by": ("outside_calls_back_only_handed",)},
        {"premises": ("mcp-dated",)}]  # fmt: skip
UNSAID = [{}, {"closed_by": ("object_init_runs_nothing",)}]


def _build(root: FsPath) -> tuple[view.Sites, FlowView]:
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    return view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={}), FlowView(
        calls.index
    )


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> tuple[view.Sites, FlowView]:
    root = tmp_path_factory.mktemp("fixture") / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(_SOURCE))
    return _build(FsPath(root))


@pytest.fixture
def origin(built) -> Origin:
    sites, flow = built
    return Origin(Entry(flow, sites))


def _line(marker: str) -> int:
    for number, text in enumerate(_SOURCE.splitlines(), 1):
        if marker in text:
            return number
    raise AssertionError(f"no line holds {marker!r}")


def _def(name: str) -> DefKey:
    return DefKey(M, name)


def _read(origin: Origin, name: str, def_name: str, mark: str):
    line = _line(mark)
    at = next(
        ref.key for ref in origin.view.stmts_of(_def(def_name)) if ref.key.line == line
    )
    found = origin.sources_of_name(name, at)
    return found.ways, found.stops


def _returns(ways) -> list[int]:
    """The returned constants, by their return's line's value (each fixture return is ``return <n>``)."""
    assert all(way.end.kind == END_CONSTANT for way in ways)
    return sorted(
        int(_SOURCE.splitlines()[way.at.line - 1].split()[-1]) for way in ways
    )


def test_a_forwarder_s_default_rules_out_the_branch_another_caller_takes(origin):
    # Draft 1's copyArchive shape: copy calls tb with its default False; tb forwards the flag to dbm; adder hands
    # True.  Read from copy, the way came through copy's call, so dbm's `if flag:` return cannot run.  The call
    # into dbm alone (2.3's routes from it: copy's and adder's) leaves both.
    ways, stops = _read(origin, "c", "copy", "@COPY")
    assert (stops, _returns(ways)) == ((), [102])
    ways, stops = _read(origin, "a", "adder", "@ADDER")
    assert (stops, _returns(ways)) == ((), [101])


def test_a_tuple_display_decides_not_x_and_a_list_display_does_not(origin):
    # Mask FULL: a display's shape is a constant 2.2 reads; a list may change in place, so it decides nothing (the
    # map's 2.2 mutable-value rule).
    ways, stops = _read(origin, "a", "tuse", "@TUSE")
    assert (stops, _returns(ways)) == ((), [52])
    ways, stops = _read(origin, "b", "tuse", "@TUSE")
    assert (stops, _returns(ways)) == ((), [51, 52])


def test_a_forwarder_with_a_caller_missed_rules_nothing_out_by_its_known_callers(
    origin,
):
    # Fw.fwd's one known caller hands True, but a call by its name is placed nowhere: its callers are not every one,
    # so the route from leaf's call is cut there and flag is not known (draft 2 section 2, the map's test).
    callers = origin.entry.sites.callers_of(_def("Fw.fwd"))
    assert len(callers.calls) == 1 and "missed:fwd" in callers.stops
    ways, stops = _read(origin, "v", "Fw.fwd", "@FWD")
    assert (stops, _returns(ways)) == ((), [61, 62])


@pytest.mark.parametrize("more", [*SAID, *UNSAID], ids=str)
def test_a_list_whole_by_what_origin_cannot_say_rules_nothing_out(origin, monkeypatch, more):
    # only's one caller hands True, and the list is every one: hdet's other return cannot run.  Where the list is every
    # one by a premise, or by a closing rule that is an assumption, the route is cut as where a caller is missed.
    real = origin.entry.sites.callers_of
    assert real(_def("only")).complete and len(real(_def("only")).calls) == 1
    monkeypatch.setattr(origin.entry.sites, "callers_of", lambda key: replace(real(key), **more))
    ways, stops = _read(origin, "o", "only", "@ONLY")
    assert (stops, _returns(ways)) == ((), [31, 32] if more in SAID else [31])


def test_a_cut_route_keeps_the_literal_its_own_call_hands(origin):
    # The twin: the same cut route, but the call into leaf2 itself hands on=False, which every entry meets.
    ways, stops = _read(origin, "w", "Fw.fwd", "@FWD")
    assert (stops, _returns(ways)) == ((), [72])


def test_a_detour_is_no_call_into_the_def_before_it(origin):
    # hdet's value goes into gdet and comes back through kdet, whose call hands True first.  The calls from hdet's
    # call out to cdet's are hdet's and cdet's: kdet's call is not a call into cdet, and x is not known.
    ways, stops = _read(origin, "d", "usedet", "@USEDET")
    assert (stops, _returns(ways)) == ((), [31, 32])


def test_a_place_in_a_def_met_twice_is_ruled_out_only_where_every_step_into_it_does(
    origin,
):
    # twice(x) is 0: the inner idt's f=False reaches `return 0`; the outer idt's f=True does not.
    ways, stops = _read(origin, "e", "usedet", "@USEDET")
    assert (stops, _returns(ways)) == ((), [0])


def _step(callee: str, holder: str, caller: Any) -> Through:
    return Through(
        cast(Any, None),
        _def(callee),
        site=SimpleNamespace(scope=_def(holder)),
        caller=caller,
    )


def test_the_chain_goes_from_a_step_to_the_call_into_the_def_holding_it():
    inner, detour, out = (
        _step("hdet", "cdet", "c0"),
        _step("kdet", "gdet", "c1"),
        _step("cdet", "usedet", "c2"),
    )
    assert _chain((inner, detour, out), 0) == ("c0", "c2")
    assert _chain((inner, detour, out), 1) is None


def test_a_def_met_again_further_out_ends_the_chain():
    # Recursion: the value enters a second activation of cdet before it leaves the first.  Both later steps go
    # into cdet; the first one met is the inner activation's exit, whose arguments are not the outer one's
    # (the auditor's R154 3 (b)).
    steps = (
        _step("hdet", "cdet", "c0"),
        _step("cdet", "cdet", "c1"),
        _step("cdet", "usedet", "c2"),
    )
    assert _chain(steps, 0) is None
    assert _chain(steps, 1) == ("c1", "c2")


def test_a_step_that_is_no_caller_ends_the_chain():
    steps = (_step("hdet", "cdet", None), _step("cdet", "usedet", "c2"))
    assert _chain(steps, 0) is None
    assert _chain(steps, 1) == ("c2",)


def _with_send(sites: view.Sites, to: DefKey, send) -> view.Sites:
    """Sites with one more target at *to* on *send*'s site: the same call read as a send (mode request) to *to*, as
    test_querier_origin.py's helper builds it."""
    site, outcome, target = send
    sent = replace(target, def_=to, mode="request", rule="test:sent")
    found = [
        replace(
            one,
            outcomes=tuple(
                replace(o, targets=(*o.targets, sent)) if o is outcome else o
                for o in one.outcomes
            ),
        )
        if one is site
        else one
        for one in sites.found
    ]
    return view.Sites(found, sites.index, unheld=sites.unheld)


def test_a_send_rules_nothing_out_and_its_parameter_end_stops(built):
    # sends' call into other also sends to handler: True would rule out handler's `return flag`, but a send hands
    # the handler a request, not the call's arguments (draft 2 section 4).
    sites, flow = built
    send = next(
        one
        for one in sites.callers(_def("other"))
        if one[0].site.span.line == _line("s = other(True)")
    )
    sites = _with_send(sites, _def("handler"), send)
    assert "request" in sites.callers_of(_def("handler")).stops
    origin = Origin(Entry(flow, sites))
    ways, stops = _read(origin, "s", "sends", "@SENDS")
    assert _returns(ways) == [81, 91]
    what = "; ".join(sites.callers_of(_def("handler")).stops)
    assert [(stop.reason, stop.what, stop.through[-1].callee) for stop in stops] == [
        (STOP_CALLERS, what, _def("handler"))
    ]
    assert all(way.end.kind != END_PARAMETER for way in ways)
