"""ORIGIN, increment 7.5 (bamboo.querier.origin): the return half of B.9's sources -- a value through a call's return,
read into the callee and a callee's parameter read on in the caller, as today's ``panda/heldfrom.py`` ``_call`` /
``_at_call`` / ``_returned`` follow it (querier-inc75-design.draft3.md section 3).  The fixture is built as
test_querier_origin.py builds its own."""

from __future__ import annotations

import textwrap
from dataclasses import replace
from pathlib import Path as FsPath

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.keys import DefKey, Module
from bamboo.codemap.core.view import FlowView
from bamboo.querier.entry import Entry
from bamboo.querier.origin import (
    END_CONSTANT,
    END_DISPLAY,
    END_OBJECT,
    END_PARAMETER,
    STOP_CALLERS,
    STOP_CLOSED,
    STOP_CYCLE,
    STOP_EXPRESSION,
    STOP_OPEN,
    STOP_RAISED,
    STOP_SPREAD,
    STOP_UNPACKED,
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


def pair2():
    t = (3, 4)
    return t


def fwd(w):
    return ident(w)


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


def make():
    return Obj()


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
    ob = make()
    bl = len(args)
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
    first, *rest = pair()
    aa, (xx, yy) = (0, (5, 6))
    u3, u4 = pair2()
    g1, g2 = ident((7, 8))
    h1, h2 = fwd((9, 10))
    p1, p2 = args
    k1, k2 = const()
    if a or b or c or d or e or f or g or h or i or j or k or m or q or s or t or v or w or z:
        target(3)
        target(const())
        target(*args)


def keep(m, x):
    return m


def loop(xs):
    m = {}
    for x in xs:
        m = keep(m, x)
    if m:
        pass


def grow(items, acc=None):
    if acc is None:
        acc = {}
    for one in items:
        acc = grow(one, acc)
    return acc


def ping(n):
    if n:
        return pong(n - 1)
    return 301


def pong(n):
    if n:
        return ping(n - 1)
    return 302


def both():
    a2 = ping(1)
    b2 = pong(1)
    if a2 or b2:
        pass


def wal():
    if t := const():
        pass


def wal2():
    t = 1
    if (t := const()) and t > 1:
        pass


def wal3():
    uu = 5
    if t := ident(uu):
        pass


def wal4():
    t = 4
    if t := ident(t):
        pass


def wal5():
    t = 6
    if t > 0 and (t := const()):
        pass


def wal6(h):
    t = 0
    if (h or (t := const())) and t:
        pass


def wal7(t):
    if (t := const()) and t > 2:
        pass


def wal8(xs):
    for _ in xs:
        if (t := const()) is not None and t == 0:
            pass


def wal9(xs):
    t = 5
    if [t for _ in xs] + [(t := const())]:
        pass


def wal10(xs):
    t = 7
    if [(t := x) for x in xs] and t:
        pass


def wal11():
    t = 8
    if [(lambda: t)()] + [(t := const())]:
        pass


def seen(level):
    return level


def hand(fn):
    return fn


def handing():
    seen(1)
    hand(seen)


def missing(unknown):
    unknown.reached(2)


class Far:
    def reached(self, level):
        return level


def deco(level):
    def wrapping(fn):
        return fn

    return wrapping


@deco(4)
def decorated():
    pass
"""


@pytest.fixture(scope="module")
def origin(tmp_path_factory) -> Origin:
    root = tmp_path_factory.mktemp("fixture") / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "r.py").write_text(textwrap.dedent(_SOURCE))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: FsPath(root)}), {}))
    index = calls.index
    sites = view.Sites(Builder(calls, index).build(), index, unheld={})
    flow = FlowView(index)
    return Origin(Entry(flow, sites))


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
    # The construction is the end, not a call between the end and the read (B.9's through; the auditor's R106 2).
    assert _route(origin, way) == []


def test_a_class_built_in_a_callee_ends_there_the_route_from_the_call_after_it(origin):
    # Today's route lists the calls whose return the value is: make()'s, not Obj()'s.
    (way,), _stops = _ways(origin, "ob")
    assert (way.end.kind, way.at.line) == (END_OBJECT, _line("return Obj()"))
    assert _route(origin, way) == [_line("ob = make()")]


def test_a_call_closed_by_a_rule_with_no_target_stops_closed_with_the_rule(origin):
    # The map's reason (7.5 draft 3 section 3), not a bare "open" (the auditor's R106 2).
    ways, stops = _ways(origin, "bl")
    assert ways == ()
    assert [(stop.reason, stop.what) for stop in stops] == [
        (STOP_CLOSED, "python:no-corpus-dunder")
    ]


def test_a_call_the_map_raised_on_stops_map_raised_with_the_error(
    tmp_path, monkeypatch
):
    # B.8's "map raised" (a map defect), not a bare "open" (the auditor's R108 6).
    source = (
        "def g():\n    return 1\n\n\ndef f():\n    x = g()\n    if x:\n        pass\n"
    )
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "r.py").write_text(source)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: FsPath(root)}), {}))

    def broken(*args, **kwargs):
        raise KeyError("x")

    monkeypatch.setattr(calls, "callees", broken)
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    flow = FlowView(calls.index)
    origin = Origin(Entry(flow, sites))
    at = next(ref.key for ref in flow.stmts_of(_def("f")) if ref.key.line == 7)
    found = origin.sources_of_name("x", at)
    assert found.ways == ()
    assert [(stop.reason, stop.what) for stop in found.stops] == [
        (STOP_RAISED, "KeyError")
    ]


def test_a_name_carried_round_a_loop_into_a_call_returning_it_stops_cycle(origin):
    # m = keep(m, x) in a loop: the hand-in reads its own statement again.  It raised
    # RecursionError before the name key (the auditor's R108 2; today's _active mark).
    line = _line("    if m:")
    at = next(
        ref.key for ref in origin.view.stmts_of(_def("loop")) if ref.key.line == line
    )
    found = origin.sources_of_name("m", at)
    assert found.ways == ()
    assert sorted((stop.reason, stop.what) for stop in found.stops) == [
        (STOP_CYCLE, "m"),
        (STOP_EXPRESSION, "{}"),
        (STOP_EXPRESSION, "{}"),
    ]


def test_a_parameter_carried_round_a_loop_into_its_own_def_stops_cycle(origin):
    # acc = grow(one, acc) in grow's loop: handed_sources reads the hand-in's own
    # statement again (the auditor's R108 2).
    found = [s for _site, s in origin.handed_sources(_def("grow"), "acc")]
    assert [[way.end.kind for way in one.ways] for one in found] == [[END_PARAMETER]]
    assert sorted((stop.reason, stop.what) for one in found for stop in one.stops) == [
        (STOP_CYCLE, "acc"),
        (STOP_CYCLE, "grow"),
        (STOP_EXPRESSION, "{}"),
        (STOP_EXPRESSION, "{}"),
    ]


def test_a_read_does_not_hang_on_the_reads_before_it(origin):
    # ping returns pong(n - 1) and pong returns ping(n - 1): a cycle cuts where the read
    # came in, so an answer with a cycle in it is not stored (the auditor's R111).  On
    # 5ea771bf, b2 read after a2 got ping's stored cut: no way, a cycle at ping.
    line = _line("    if a2 or b2:")
    at = next(
        ref.key for ref in origin.view.stmts_of(_def("both")) if ref.key.line == line
    )

    def shape(one: Origin, name: str):
        found = one.sources_of_name(name, at)
        ways = [
            (
                way.end.kind,
                way.at.line,
                [int(x.rpartition(":")[2]) for x in one.route(way)],
            )
            for way in found.ways
        ]
        return sorted(ways), sorted((stop.reason, stop.what) for stop in found.stops)

    first = Origin(origin.entry)
    a_first, b_after = shape(first, "a2"), shape(first, "b2")
    second = Origin(origin.entry)
    b_first, a_after = shape(second, "b2"), shape(second, "a2")
    assert (a_first, b_first) == (a_after, b_after)
    assert b_first == (
        [
            (
                END_CONSTANT,
                _line("return 301"),
                [_line("return ping(n - 1)"), _line("b2 = pong(1)")],
            )
        ],
        [(STOP_CYCLE, "pong")],
    )


def _walrus_ways(origin: Origin, def_name: str, marker: str):
    line = _line(marker)
    at = next(
        ref.key for ref in origin.view.stmts_of(_def(def_name)) if ref.key.line == line
    )
    found = origin.sources_of_name("t", at)
    ways = [
        (
            way.end.kind,
            way.at.line,
            [int(x.rpartition(":")[2]) for x in origin.route(way)],
        )
        for way in found.ways
    ]
    return ways, [(stop.reason, stop.what) for stop in found.stops]


def test_a_name_its_test_binds_by_walrus_is_read_at_the_walrus(origin):
    # if t := const(): values_along at the if holds no t; the := is the binding the
    # test reads (B.9's In; the auditor's R119 2, a (c1); today's _walrus_before).
    assert _walrus_ways(origin, "wal", "    if t := const():") == (
        [(END_CONSTANT, _line("return 3"), [_line("    if t := const():")])],
        [],
    )


def test_a_walrus_in_the_test_is_read_not_the_binding_before_the_statement(origin):
    # t = 1 reaches the if's start; the test reads the := (and t > 1 after it).
    marker = "    if (t := const()) and t > 1:"
    assert _walrus_ways(origin, "wal2", marker) == (
        [(END_CONSTANT, _line("return 3"), [_line(marker)])],
        [],
    )


def test_a_walrus_value_reads_its_names_at_its_statement(origin):
    # The value is read in the if, not at the := itself (no statement there): the
    # argument uu reads what reaches the if, the 5.
    marker = "    if t := ident(uu):"
    assert _walrus_ways(origin, "wal3", marker) == (
        [(END_CONSTANT, _line("    uu = 5"), [_line(marker)])],
        [],
    )


@pytest.mark.xfail(
    strict=True,
    reason="R124 3 residue: a load in the :='s own value keeps the earlier binding"
    " beside the :=, which reads it again (cycle); 0 on the pins s / d / j",
)
def test_a_load_in_the_walrus_value_reads_the_binding_before_it(origin):
    marker = "    if t := ident(t):"
    assert _walrus_ways(origin, "wal4", marker) == (
        [(END_CONSTANT, _line("    t = 4"), [_line(marker)])],
        [],
    )


def test_a_load_before_the_walrus_in_its_statement_keeps_both_ways(origin):
    # t > 0 reads t = 6 (bindings_of keeps its read in the if); the record cannot say
    # which load it means, so both ways: a superset (the auditor's R126).
    marker = "    if t > 0 and (t := const()):"
    assert _walrus_ways(origin, "wal5", marker) == (
        [
            (END_CONSTANT, _line("return 3"), [_line(marker)]),
            (END_CONSTANT, _line("    t = 6"), []),
        ],
        [],
    )


def test_a_walrus_that_may_not_run_first_keeps_the_binding_before(origin):
    # With h true the := does not run, so the later t may be the 0 (R126).
    marker = "    if (h or (t := const())) and t:"
    assert _walrus_ways(origin, "wal6", marker) == (
        [
            (END_CONSTANT, _line("return 3"), [_line(marker)]),
            (END_CONSTANT, _line("    t = 0"), []),
        ],
        [],
    )


def test_a_walrus_in_a_loop_is_read_once(origin):
    # The last turn's := reaches the if's start too; it is the same binding, read once.
    marker = "        if (t := const()) is not None and t == 0:"
    assert _walrus_ways(origin, "wal8", marker) == (
        [(END_CONSTANT, _line("return 3"), [_line(marker)])],
        [],
    )


def test_a_read_in_a_comprehension_keeps_the_binding_before_the_walrus(origin):
    # [t for _ in xs] reads t = 5 before the := runs.  The view places that read on t = 5's
    # bindings_of reads, so _read_in keeps it beside the := (R806 / R807: pinned, no fix).
    marker = "    if [t for _ in xs] + [(t := const())]:"
    assert _walrus_ways(origin, "wal9", marker) == (
        [
            (END_CONSTANT, _line("return 3"), [_line(marker)]),
            (END_CONSTANT, _line("    t = 5"), []),
        ],
        [],
    )


def test_a_walrus_inside_a_comprehension_stops_the_name(origin):
    # [(t := x) for x in xs] binds t in the function (PEP 572) from inside a nested scope:
    # values_along stops t (scope-not-read) and the :='s value x is the comprehension's own,
    # unreached at the statement.  Two stops, no way: fail-closed (R806 / R807: pinned).
    marker = "    if [(t := x) for x in xs] and t:"
    assert _walrus_ways(origin, "wal10", marker) == (
        [],
        [("name-unreached", "x"), ("scope-not-read", "t")],
    )


def test_a_lambda_read_before_the_walrus_stops_the_binding_before(origin):
    # (lambda: t)() reads t = 8 before the := runs, in a scope the view leaves unplaced
    # (bindings ()): values_along gives t's earlier write as a scope-not-read stop, which
    # _read_in keeps (no Binding), so it is a stop, never dropped (R806 / R807: pinned).
    marker = "    if [(lambda: t)()] + [(t := const())]:"
    assert _walrus_ways(origin, "wal11", marker) == (
        [(END_CONSTANT, _line("return 3"), [_line(marker)])],
        [("scope-not-read", "t")],
    )


def test_a_walrus_certain_to_run_first_replaces_the_parameter(origin):
    # The := runs before the later t, so the parameter t reaches no read in the if.
    marker = "    if (t := const()) and t > 2:"
    assert _walrus_ways(origin, "wal7", marker) == (
        [(END_CONSTANT, _line("return 3"), [_line(marker)])],
        [],
    )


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


def test_an_unpacking_by_index_composes_through_display_element(origin):
    # value_of's unpacked stop (spec v0.27) gives pair() and (0,): the callee's returned display's element 0.
    (way,), stops = _ways(origin, "m")
    assert stops == ()
    assert (way.end.kind, way.at.line) == (END_CONSTANT, _line("return (1, 2)"))
    assert origin.stand_in.expr_facts(way.end.expr).text == "1"
    assert _route(origin, way) == [_line("m, n = pair()")]
    (other,), _stops = _ways(origin, "n")
    assert origin.stand_in.expr_facts(other.end.expr).text == "2"


def test_a_starred_target_stops_unpacked_and_the_one_before_it_composes(origin):
    (way,), stops = _ways(origin, "first")
    assert stops == () and origin.stand_in.expr_facts(way.end.expr).text == "1"
    ways, stops = _ways(origin, "rest")
    assert ways == ()
    assert [stop.reason for stop in stops] == [STOP_UNPACKED]


def test_a_nested_target_takes_one_element_a_step(origin):
    (way,), stops = _ways(origin, "xx")
    assert stops == ()
    assert (way.end.kind, way.at.line) == (
        END_CONSTANT,
        _line("aa, (xx, yy) = (0, (5, 6))"),
    )
    assert origin.stand_in.expr_facts(way.end.expr).text == "5"
    assert _route(origin, way) == []


def test_an_element_of_a_display_a_callee_s_local_holds_is_taken_where_it_is_written(
    origin,
):
    (way,), stops = _ways(origin, "u3")
    assert stops == ()
    assert (way.at.line, origin.stand_in.expr_facts(way.end.expr).text) == (
        _line("t = (3, 4)"),
        "3",
    )
    assert _route(origin, way) == [_line("u3, u4 = pair2()")]


def test_a_callee_s_parameter_with_an_element_left_is_read_on_in_the_caller_at_it(
    origin,
):
    # The auditor's R92 A1: ident returns v; the way ends at v with steps (0,), and the caller's argument (7, 8)
    # is read at them, as today's _returned_at hands its step [index] out.
    (way,), stops = _ways(origin, "g1")
    assert stops == ()
    assert (way.end.kind, way.at.line, way.steps) == (
        END_CONSTANT,
        _line("g1, g2 = ident((7, 8))"),
        (),
    )
    assert origin.stand_in.expr_facts(way.end.expr).text == "7"
    assert _route(origin, way) == [_line("g1, g2 = ident((7, 8))")]


def test_the_steps_go_through_a_chain_of_forwarders(origin):
    # fwd hands its w to ident, which returns it: (0,) rides out through both parameters to the caller's (9, 10).
    (way,), stops = _ways(origin, "h1")
    assert stops == ()
    assert origin.stand_in.expr_facts(way.end.expr).text == "9"
    assert way.at.line == _line("h1, h2 = fwd((9, 10))")
    assert _route(origin, way) == [
        _line("return ident(w)"),
        _line("h1, h2 = fwd((9, 10))"),
    ]


def test_a_parameter_of_the_def_read_ends_the_way_with_the_steps_left_on_it(origin):
    (way,), stops = _ways(origin, "p1")
    assert stops == ()
    assert (way.end.kind, way.end.parameter, way.end.def_, way.steps) == (
        END_PARAMETER,
        "args",
        _def("use"),
        (0,),
    )


def test_an_end_that_is_no_display_with_an_element_left_stops_unpacked(origin):
    ways, stops = _ways(origin, "k1")
    assert ways == ()
    assert [(stop.reason, stop.what) for stop in stops] == [(STOP_UNPACKED, "3[0]")]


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


def _entries(found) -> list:
    """handed_sources' entries as (the caller's line or None, its stops as (reason, what), its ways' end kinds)."""
    return [
        (
            None if site is None else site.span.line,
            [(stop.reason, stop.what) for stop in sources.stops],
            [way.end.kind for way in sources.ways],
        )
        for site, sources in found
    ]


def test_a_def_no_placed_call_reaches_stops_callers_not_known(origin):
    # ``use`` is called nowhere: whoever calls it is not known, and so is what it is handed -- not "nothing" (the
    # bind reader's "no caller").  2.1 says "no-caller"; the entry has no caller (R94 r2, the lock's own case).
    found = origin.handed_sources(_def("use"), "flag")
    assert _entries(found) == [(None, [(STOP_CALLERS, "no-caller")], [])]


def test_a_call_by_the_def_s_name_placed_nowhere_stops_callers_not_known(origin):
    # unknown.reached(2) is spelled with Far.reached's name and placed nowhere: it may reach Far.reached, so its
    # callers are not known (2.1's "missed:<name>"), and none is placed.
    found = origin.handed_sources(_def("Far.reached"), "level")
    assert _entries(found) == [
        (None, [(STOP_CALLERS, "missed:reached; no-caller")], [])
    ]


def test_a_def_handed_as_a_value_keeps_its_caller_and_stops_callers_not_known(origin):
    # hand(seen) hands seen as a value, a site that is no call and no launch: seen(1)'s hand-in is read, and the
    # callers are not said to be every one (2.1's "site:handed").
    found = origin.handed_sources(_def("seen"), "level")
    assert _entries(found) == [
        (_line("    seen(1)"), [], [END_CONSTANT]),
        (None, [(STOP_CALLERS, "site:handed")], []),
    ]


def test_a_list_whole_by_what_origin_cannot_say_stops_callers_not_known(origin, monkeypatch):
    # 3.15.138: no way and no stop here carries a premise, so what the list is every one by stands in the stop
    real = origin.entry.sites.callers_of
    plain = origin.handed_sources(_def("target"), "p")
    assert all(site is not None for site, _ in plain)

    def entries(**more) -> list:
        monkeypatch.setattr(origin.entry.sites, "callers_of", lambda key: replace(real(key), **more))
        return _entries(Origin(origin.entry).handed_sources(_def("target"), "p"))

    assert entries(closed_by=("object_init_runs_nothing",)) == _entries(plain)
    assert entries(closed_by=("no_runtime_methods", "object_init_runs_nothing"), premises=("mcp-dated",)) == [
        *_entries(plain), (None, [(STOP_CALLERS, "mcp-dated; no_runtime_methods")], [])]  # fmt: skip


def test_a_decorator_s_call_at_the_module_top_is_read_at_the_def_it_decorates(origin):
    # @deco(4) at the module's top runs when the def statement it decorates runs.  8.3 statement_of places it there
    # since the map's v0.34, so it hands 4 as any caller does (the auditor's R142; it stopped map-raised before).
    found = origin.handed_sources(_def("deco"), "level")
    assert _entries(found) == [(_line("@deco(4)"), [], [END_CONSTANT])]


def test_a_caller_no_statement_holds_stops_map_raised_and_the_others_are_read(
    tmp_path, monkeypatch
):
    # The generic guard (the switch design's problem 1): where 8.3 statement_of raises for a caller, that caller
    # stops map-raised with the error and the other callers are read.  The map places every fixture call since
    # v0.34, so the error is made here, for target(3) alone.
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "r.py").write_text(textwrap.dedent(_SOURCE))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: FsPath(root)}), {}))
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    flow = FlowView(calls.index)
    origin = Origin(Entry(flow, sites))
    unplaced = _line("target(3)")
    real = FlowView.statement_of

    def statement_of(self, span):
        if span.line == unplaced:
            raise view.ViewError("made here")
        return real(self, span)

    monkeypatch.setattr(FlowView, "statement_of", statement_of)
    entries = {
        line: (stops, ways)
        for line, stops, ways in _entries(origin.handed_sources(_def("target"), "p"))
    }
    assert entries[unplaced] == ([(STOP_RAISED, "ViewError: made here")], [])
    assert entries[_line("target(const())")] == ([], [END_CONSTANT])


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
