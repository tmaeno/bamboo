"""ORIGIN, increment 7.5 (bamboo.querier.origin): the return half of B.9's sources -- a value through a call's return,
read into the callee and a callee's parameter read on in the caller, as today's ``panda/heldfrom.py`` ``_call`` /
``_at_call`` / ``_returned`` follow it (querier-inc75-design.draft3.md section 3).  The fixture is built as
test_querier_origin.py builds its own."""

from __future__ import annotations

import textwrap
from pathlib import Path as FsPath

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.keys import DefKey, Module
from bamboo.codemap.core.view import FlowView
from bamboo.codemap.panda.view import ValueStandIns
from bamboo.querier.entry import Entry
from bamboo.querier.origin import (
    END_CONSTANT,
    END_DISPLAY,
    END_OBJECT,
    END_PARAMETER,
    STOP_CYCLE,
    STOP_EXPRESSION,
    STOP_OPEN,
    STOP_SPREAD,
    Origin,
)
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
FILE = f"{PACKAGE}/r.py"
M = Module(FIXTURE, FILE)

_SOURCE = """\
def const():
    return 3


def two(f):
    if f:
        return 1
    return 2


def ident(v):
    return v


def inner():
    return 7


def outer():
    return inner()


def wrap(v):
    return ident(v)


def bare():
    return


def pair():
    return (1, 2)


def r1(n):
    return r2(n)


def r2(n):
    return r1(n)


def local():
    got = const()
    return got


class Obj:
    def __init__(self):
        self.x = 1

    def getx(self):
        return self.x


class Base:
    def val(self):
        return self.kind()

    def kind(self):
        return 10


class Sub1(Base):
    def kind(self):
        return 11


class Sub2(Base):
    def kind(self):
        return 12


def pick(flag):
    if flag:
        return 21
    else:
        return 22


def target(p):
    return p


def use(flag, args, obj: Obj, other, sub: Sub1, base: Base):
    a = const()
    b = two(flag)
    c = ident(5)
    d = outer()
    e = wrap(9)
    f = bare()
    g = pair()
    h = r1(1)
    i = local()
    j = Obj()
    k = obj.getx()
    q = other.getx()
    s = sub.val()
    t = base.val()
    v = pick(True)
    w = pick(flag)
    z = (
        const()
    )
    m, n = pair()
    if a or b or c or d or e or f or g or h or i or j or k or m or q or s or t or v or w or z:
        target(3)
        target(const())
        target(*args)
"""


@pytest.fixture(scope="module")
def origin(tmp_path_factory) -> Origin:
    root = tmp_path_factory.mktemp("fixture") / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "r.py").write_text(textwrap.dedent(_SOURCE))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: FsPath(root)}), {}))
    index = calls.index
    sites = view.Sites(Builder(calls, index).build(), index)
    flow = FlowView(index)
    return Origin(Entry(flow, sites, ValueStandIns(flow)))


def _line(marker: str) -> int:
    for number, text in enumerate(_SOURCE.splitlines(), 1):
        if marker in text:
            return number
    raise AssertionError(f"no line holds {marker!r}")


def _line_after(marker: str) -> int:
    return _line(marker) + 1


def _def(name: str) -> DefKey:
    return DefKey(M, name)


def _test(origin: Origin):
    """The ``if`` that reads every local of ``use``."""
    line = _line("if a or b")
    return next(
        ref.key for ref in origin.view.stmts_of(_def("use")) if ref.key.line == line
    )


def _ways(origin: Origin, name: str):
    found = origin.sources_of_name(name, _test(origin))
    return found.ways, found.stops


def _route(origin: Origin, way) -> list[int]:
    return [int(one.rpartition(":")[2]) for one in origin.route(way)]


def test_a_constant_returned_ends_at_the_return_through_the_call(origin):
    (way,), stops = _ways(origin, "a")
    assert stops == ()
    assert (way.end.kind, way.at.line, way.chosen) == (
        END_CONSTANT,
        _line("return 3"),
        (),
    )
    assert _route(origin, way) == [_line("a = const()")]


def test_two_returns_are_two_ways_each_chosen(origin):
    ways, stops = _ways(origin, "b")
    assert stops == ()
    assert sorted(
        (way.at.line, tuple(one.line for one in way.chosen)) for way in ways
    ) == [
        (_line("return 1"), (_line("return 1"),)),
        (_line("return 2"), (_line("return 2"),)),
    ]


def test_a_returned_parameter_is_read_on_in_the_caller(origin):
    (way,), _stops = _ways(origin, "c")
    assert (way.end.kind, way.at.line) == (END_CONSTANT, _line("c = ident(5)"))
    assert _route(origin, way) == [_line("c = ident(5)")]


def test_a_nested_call_s_return_comes_first_on_the_route(origin):
    (way,), _stops = _ways(origin, "d")
    assert (way.end.kind, way.at.line) == (END_CONSTANT, _line("return 7"))
    assert _route(origin, way) == [_line("return inner()"), _line("d = outer()")]


def test_a_parameter_handed_through_two_calls_keeps_the_order_the_value_went(origin):
    # 9 is handed into wrap, into ident, returned by ident, then by wrap: today's route after its reversal.
    (way,), _stops = _ways(origin, "e")
    assert (way.end.kind, way.at.line) == (END_CONSTANT, _line("e = wrap(9)"))
    assert _route(origin, way) == [_line("return ident(v)"), _line("e = wrap(9)")]


def test_a_bare_return_is_the_constant_none(origin):
    (way,), _stops = _ways(origin, "f")
    assert (way.end.kind, way.end.expr, way.at.line) == (
        END_CONSTANT,
        None,
        _line_after("def bare():"),
    )


def test_a_returned_display_ends_whole(origin):
    (way,), _stops = _ways(origin, "g")
    assert (way.end.kind, way.at.line) == (END_DISPLAY, _line("return (1, 2)"))


def test_mutual_recursion_stops_cycle_with_no_cap(origin):
    ways, stops = _ways(origin, "h")
    assert ways == ()
    assert [stop.reason for stop in stops] == [STOP_CYCLE]


def test_a_local_bound_to_a_call_in_the_callee_is_followed(origin):
    (way,), _stops = _ways(origin, "i")
    assert (way.end.kind, way.at.line) == (END_CONSTANT, _line("return 3"))
    assert _route(origin, way) == [_line("got = const()"), _line("i = local()")]


def test_a_class_built_ends_as_the_object(origin):
    (way,), _stops = _ways(origin, "j")
    assert (way.end.kind, way.at.line) == (END_OBJECT, _line("j = Obj()"))


def test_a_self_field_returned_stops_as_an_expression_not_followed(origin):
    ways, stops = _ways(origin, "k")
    assert ways == ()
    assert [(stop.reason, stop.what, _route(origin, stop)) for stop in stops] == [
        (STOP_EXPRESSION, "self.x", [_line("k = obj.getx()")])
    ]


def test_a_call_not_placed_stops_open(origin):
    ways, stops = _ways(origin, "q")
    assert ways == ()
    assert [stop.reason for stop in stops] == [STOP_OPEN]


def test_an_unpacking_stops_unpacked(origin):
    # Built today: value_of says "unpacked" with no value and no position, so nothing is composed.
    ways, stops = _ways(origin, "m")
    assert ways == ()
    assert [stop.reason for stop in stops] == ["unpacked"]


@pytest.mark.xfail(
    strict=True,
    reason="draft 3 section 3: an unpacking composes through display_element at the "
    "target's position; value_of gives no value and no position (raised with the map)",
)
def test_an_unpacking_by_index_composes_through_display_element(origin):
    (way,), stops = _ways(origin, "m")
    assert stops == ()
    assert (way.end.kind, way.at.line) == (END_CONSTANT, _line("return (1, 2)"))
    assert origin.stand_in.expr_facts(way.end.expr).text == "1"
    assert _route(origin, way) == [_line("m, n = pair()")]


def test_a_parameter_s_callers_hand_it_in_last_on_each_way(origin):
    found = origin.handed_sources(_def("target"), "p")
    by_line = {site.span.line: sources for site, sources in found}
    assert set(by_line) == {
        _line("target(3)"),
        _line("target(const())"),
        _line("target(*args)"),
    }
    (three,) = by_line[_line("target(3)")].ways
    assert (three.end.kind, _route(origin, three)) == (
        END_CONSTANT,
        [_line("target(3)")],
    )
    (returned,) = by_line[_line("target(const())")].ways
    assert (returned.at.line, _route(origin, returned)) == (
        _line("return 3"),
        [_line("target(const())"), _line("target(const())")],
    )
    spread = by_line[_line("target(*args)")]
    assert spread.ways == () and [stop.reason for stop in spread.stops] == [STOP_SPREAD]


def test_a_parameter_of_the_def_read_ends_at_the_parameter(origin):
    (way,), _stops = origin.sources_of_name("flag", _test(origin)).ways, ()
    assert (way.end.kind, way.end.parameter, way.end.def_) == (
        END_PARAMETER,
        "flag",
        _def("use"),
    )


def test_a_call_on_self_in_the_callee_is_read_for_the_class_the_callee_runs_as(origin):
    # sub.val() runs Base.val as Sub1's: self.kind() in it is Sub1.kind alone (today's visit key: callee, classes).
    (way,), stops = _ways(origin, "s")
    assert stops == ()
    assert (way.at.line, _route(origin, way)) == (
        _line("return 11"),
        [_line("return self.kind()"), _line("s = sub.val()")],
    )
    assert [one.callee.qualname for one in way.through] == ["Sub1.kind", "Base.val"]


def test_a_receiver_of_the_base_class_reads_every_class_it_can_be(origin):
    ways, stops = _ways(origin, "t")
    assert stops == ()
    assert sorted(way.at.line for way in ways) == [
        _line("return 10"),
        _line("return 11"),
        _line("return 12"),
    ]


def test_a_constant_the_call_hands_rules_out_the_callee_s_other_return(origin):
    # today's _at_call: pick(True) cannot run "return 22" (_handed_constants, pathcond.ruled_out_by).
    (way,), stops = _ways(origin, "v")
    assert stops == ()
    assert way.at.line == _line("return 21")


def test_a_name_handed_is_not_followed_out_for_the_constants(origin):
    ways, stops = _ways(origin, "w")
    assert stops == ()
    assert sorted(way.at.line for way in ways) == [
        _line("return 21"),
        _line("return 22"),
    ]


def test_a_call_is_spelled_by_its_own_first_line_not_its_statement_s(origin):
    # R89: the route spells the call's site, as ENTRY's spell does; Through.at stays the statement.
    (way,), _stops = _ways(origin, "z")
    assert _route(origin, way) == [_line_after("z = (")]
    assert way.through[-1].at.line == _line("z = (")
