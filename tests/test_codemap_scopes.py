"""The flow view's scope stop (step 5a-3; the auditor's R606 / R607 / R615 / R618 / R619, the querier's R612 shapes).

A read the view's binders leave out answers ``scope-not-read``, never the enclosing or the module binding:
(a) a read under a lambda or a comprehension whose name a function or an inner scope binds (the inner scope's own
parameter or target, an enclosing function's local read deferred or unplaced); (b) a read of a variable a nested scope
rebinds by ``nonlocal``.  ``values_along`` answers (a) with the stop alone and (b) with the writes beside the stop
(R619); ``name_stop`` answers a read by its Span.

Written as strict-xfail locks before the stop was built (each read ``flowview.SCOPE_NOT_READ`` first); the markers
came off in the change that built it.
"""

import ast
import textwrap

import pytest

from bamboo.codemap.core import expr as E
from bamboo.codemap.core import flowview
from bamboo.codemap.core.corpus import read_modules
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import Module, Span
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")

# The querier's R612 shapes (probe_scopes_r612.py's SOURCE, copied), with its marks.
_R612 = '''\
LEVEL = "module-value"


def g(value):
    return value


def outer5():
    LEVEL = "enclosing-value"
    def rebind():
        nonlocal LEVEL
        LEVEL = "rebound-value"
    def reader():
        return g(LEVEL)  # @r5
    rebind()
    return reader


def outer6():
    LEVEL = "enclosing-value"
    def rebind():
        nonlocal LEVEL
        LEVEL = "rebound-value"
    rebind()
    return g(LEVEL)  # @r6


def lam():
    LEVEL = "local-value"
    f = lambda LEVEL: g(LEVEL)  # @r7
    return f


def comp(items):
    LEVEL = "local-value"
    out = [g(LEVEL) for LEVEL in items]  # @r8
    return out


def comp_module(items):
    return [g(LEVEL) for LEVEL in items]  # @r9


def control():
    LEVEL = "local-value"
    return g(LEVEL)  # @r4
'''

# name_stop's arms, the class body (R618 addition 1) and `global` (R618 addition 2).
_ARMS = '''\
X = make()


def deferred():
    X = make()
    return lambda: X.info("deferred")  # @deferred


def generator():
    X = make()
    return (X.info(i) for i in range(2))  # @generator


def immediate():
    X = make()
    return [X.info(i) for i in range(2)]  # @immediate


def further():
    X = make()
    def inner():
        return [X.info(i) for i in range(2)]  # @further
    return inner


def module_only():
    return [X.info(i) for i in range(2)]  # @module_only


def declared_global():
    global X
    X = make()
    return [X.info(i) for i in range(2)]  # @declared_global


class C:
    X = make()
    Y = [X.info(i) for i in range(2)]  # @class_body


def plain():
    X = make()
    return X.info("plain")  # @plain
'''


def _view(source: str) -> tuple[FlowView, list[str]]:
    text = textwrap.dedent(source)
    return FlowView(read_modules([(M, text.encode())])), text.splitlines()


def _line(lines: list[str], mark: str) -> int:
    return next(i for i, one in enumerate(lines, start=1) if one.rstrip().endswith(mark))


def _statement(view: FlowView, line: int) -> Span:
    """The outermost statement starting at *line*."""
    for node in ast.walk(view.index.trees[M]):
        if isinstance(node, ast.stmt) and node.lineno == line:
            return Span(M, node.lineno, node.col_offset, node.end_lineno or node.lineno, node.end_col_offset or 0)
    raise AssertionError(f"no statement at {line}")


def _read(view: FlowView, line: int, name: str, last: bool = True) -> Span:
    """The Span of the last (or first) load of *name* on *line*."""
    found = [node for node in ast.walk(view.index.trees[M])
             if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load)
             and node.lineno == line]  # fmt: skip
    assert found, f"no load of {name} at {line}"
    node = max(found, key=lambda one: one.col_offset) if last else min(found, key=lambda one: one.col_offset)
    return Span(M, node.lineno, node.col_offset, node.end_lineno or node.lineno, node.end_col_offset or 0)


def _origin_place(reached: object) -> Span:
    """Where ORIGIN puts a stop (origin.py's ``write.stmt if hasattr(write, "stmt") else write``; R619 1)."""
    write = reached.write  # type: ignore[attr-defined]
    place: Span = write.stmt if hasattr(write, "stmt") else write
    return place


# --- values_along: (a) the stop alone, (b) the writes beside it; the controls unchanged (R619 2) -----------------


@pytest.mark.parametrize("mark", ["@r7", "@r8"])
def test_values_along_answers_an_inner_scope_binder_with_the_stop_alone(mark: str) -> None:
    stop = flowview.SCOPE_NOT_READ
    view, lines = _view(_R612)
    at = _statement(view, _line(lines, mark))
    (one,) = view.values_along([], at, local="LEVEL")["LEVEL"]
    assert (one.stop, one.value, one.binding) == (stop, None, None)
    assert _origin_place(one).line == at.line  # ORIGIN's SourceStop gets its place; check (v) prints it


def test_values_along_answers_a_nonlocal_rebind_with_the_write_beside_the_stop() -> None:
    stop = flowview.SCOPE_NOT_READ
    view, lines = _view(_R612)
    at = _statement(view, _line(lines, "@r6"))
    reached = view.values_along([], at, local="LEVEL")["LEVEL"]
    stops = [one for one in reached if one.stop == stop]
    writes = [one for one in reached if one.stop != stop]
    assert len(stops) == 1 and stops[0].value is None and _origin_place(stops[0]).line == at.line
    assert all(one.value is not None for one in writes)
    assert [view._expr(one.value).value for one in writes] == ["enclosing-value"]  # type: ignore[arg-type,attr-defined]


def test_values_along_keeps_the_controls() -> None:
    stop = flowview.SCOPE_NOT_READ
    view, lines = _view(_R612)
    (const,) = view.values_along([], _statement(view, _line(lines, "@r4")), local="LEVEL")["LEVEL"]
    assert const.stop != stop and const.value is not None
    assert view._expr(const.value).value == "local-value"  # type: ignore[attr-defined]
    for mark in ("@r5", "@r9"):  # a name the scope does not bind: no key, as today (ORIGIN: name-unreached)
        assert "LEVEL" not in view.values_along([], _statement(view, _line(lines, mark)), local="LEVEL")


def test_values_along_full_ask_carries_the_stop_under_the_local() -> None:
    stop = flowview.SCOPE_NOT_READ
    view, lines = _view(_R612)
    at = _statement(view, _line(lines, "@r7"))
    (one,) = view.values_along([], at)["LEVEL"]
    assert (one.stop, one.value) == (stop, None)


# --- name_stop: a read by its Span -----------------------------------------------------------------------------


@pytest.mark.parametrize("mark", ["@r5", "@r6", "@r7", "@r8", "@r9"])
def test_name_stop_stops_every_r612_shape_but_the_control(mark: str) -> None:
    stop = flowview.SCOPE_NOT_READ
    view, lines = _view(_R612)
    assert view.name_stop(_read(view, _line(lines, mark), "LEVEL")) == stop
    assert view.name_stop(_read(view, _line(lines, "@r4"), "LEVEL")) is None


@pytest.mark.parametrize("mark", ["@deferred", "@generator", "@immediate", "@further"])
def test_name_stop_stops_an_inner_scope_read_a_function_binds(mark: str) -> None:
    stop = flowview.SCOPE_NOT_READ
    view, lines = _view(_ARMS)
    assert view.name_stop(_read(view, _line(lines, mark), "X")) == stop


@pytest.mark.parametrize("mark", ["@module_only", "@declared_global", "@class_body", "@plain"])
def test_name_stop_leaves_a_module_only_name_and_a_plain_read(mark: str) -> None:
    """A comprehension in a class body does not see the class's names (R618 1); a function's ``global X`` store is the
    module's, not a function binding (R618 2): both stay module-only."""
    assert flowview.SCOPE_NOT_READ
    view, lines = _view(_ARMS)
    assert view.name_stop(_read(view, _line(lines, mark), "X")) is None


def test_read_bindings_give_nothing_for_a_stopped_read() -> None:
    """The by-read path: a stopped read's Name carries no bindings, on both arms (R619 2), so a reader following
    bindings fails closed; a reader that takes () as global asks name_stop first."""
    assert flowview.SCOPE_NOT_READ
    view, lines = _view(_R612)
    for mark in ("@r6", "@r7"):
        name = view.expr_of(_read(view, _line(lines, mark), "LEVEL"))
        assert isinstance(name, E.Name) and name.bindings == ()
    control = view.expr_of(_read(view, _line(lines, "@r4"), "LEVEL"))
    assert isinstance(control, E.Name) and control.bindings != ()


# (b) needs a store (R621 1): the pins' only nonlocal (pandamcp/mcp_utils.py:62) declares and reads -- no rebind.
_READS_ONLY = '''\
def make(func):
    url = "u"
    def wrapped():
        nonlocal url
        return g(url)  # @inner
    return g(url), wrapped  # @outer
'''


def test_a_nonlocal_that_only_reads_stops_nothing() -> None:
    view, lines = _view(_READS_ONLY)
    for mark in ("@inner", "@outer"):
        assert view.name_stop(_read(view, _line(lines, mark), "url")) is None
    at = _statement(view, _line(lines, "@outer"))
    assert all(one.stop != flowview.SCOPE_NOT_READ for one in view.values_along([], at, local="url")["url"])


# --- the shared part and the chain keys (R620) -----------------------------------------------------------------

_SHARED = '''\
def f(flag, parts):
    x = 1
    if flag:
        x = 2
    use(x)  # @plain
    y = [x for x in parts] + [x]  # @stopped
    return y


def chained():
    var_map = {}
    var_map[":status"] = "running"
    def reset():
        nonlocal var_map
        var_map = {":status": "x"}
    reset()
    run(var_map)  # @chain
'''


def test_reaching_bindings_answers_as_today_or_none_where_the_view_cannot_say(monkeypatch: pytest.MonkeyPatch) -> None:
    view, lines = _view(_SHARED)
    plain = view.expr_of(_read(view, _line(lines, "@plain"), "x"))
    assert isinstance(plain, E.Name) and len(plain.bindings) == 2
    at = _statement(view, _line(lines, "@plain"))
    by_hand = {one.write for one in view.values_along([], at, local="x")["x"] if isinstance(one.write, flowview.Binding)}
    assert view.reaching_bindings([], at, "x", plain.bindings) == [one for one in plain.bindings if one in by_hand]
    # the scope stop: the statement's comprehension binds x, so the outer read of x is covered too (the over-stop)
    stopped = view.expr_of(_read(view, _line(lines, "@stopped"), "x"))
    assert isinstance(stopped, E.Name) and len(stopped.bindings) == 2
    assert view.reaching_bindings([], _statement(view, _line(lines, "@stopped")), "x", stopped.bindings) is None
    # a ViewError (ArmsInconsistent among them)
    monkeypatch.setattr(view, "values_along", lambda *args, **kwargs: (_ for _ in ()).throw(flowview.ViewError("x")))
    assert view.reaching_bindings([], at, "x", plain.bindings) is None


def test_a_chain_key_under_a_rebound_local_carries_the_stop_beside_its_writes() -> None:
    view, lines = _view(_SHARED)
    held = view.values_along([], _statement(view, _line(lines, "@chain")))
    chains = [key for key in held if not isinstance(key, str) and key[0].name == "var_map"]
    assert chains and all(any(one.stop == flowview.SCOPE_NOT_READ for one in held[key]) for key in chains)
    assert all(any(one.stop != flowview.SCOPE_NOT_READ for one in held[key]) for key in chains)  # the writes stay


# --- the readers already fail closed on the stop, and sql.view's feed (R620) -------------------------------------

_FED = '''\
def f(cur, flag, parts):
    status = "a"
    if flag:  # @test
        status = "b"
    cur.execute("SELECT 1", {":s": status, ":p": [status for status in parts]})  # @run


def g(cur, parts):
    sql = "SELECT 1"
    cur.execute(sql, [sql for sql in parts])  # @literal


def h(cur, names, parts):
    first = True
    for name in [first for first in parts]:  # @loop
        first = False
'''


def _call_at(view: FlowView, line: int) -> ast.Call:
    (call,) = [one for one in ast.walk(view.index.trees[M]) if isinstance(one, ast.Call) and one.lineno == line
               and isinstance(one.func, ast.Attribute)]  # fmt: skip
    return call


def test_a_run_the_scope_stop_covers_is_fed_by_the_arm() -> None:
    """sql.view.runs_fed_by: the run's statement holds a comprehension binding status, so its writes are the stop
    alone -- the view cannot say what feeds it, and a run missed is the unsafe side (R620): the run is named."""
    from bamboo.codemap.core.keys import ArmKey, SiteKey
    from bamboo.codemap.sql import view as sql_view

    view, lines = _view(_FED)
    call = _call_at(view, _line(lines, "@run"))
    site = SiteKey(Span(M, call.lineno, call.col_offset, call.end_lineno or 0, call.end_col_offset or 0), "call")
    assert sql_view.runs_fed_by(view, ArmKey(_statement(view, _line(lines, "@test")), "body")) == [site]


def test_one_literal_says_nothing_under_the_scope_stop() -> None:
    """sqlruns.one_literal: the stop's value is None, so no literal is said (fail closed already; the over-stop covers
    the outer read of sql)."""
    from bamboo.codemap.core.keys import SiteKey
    from bamboo.codemap.panda.sqlruns import one_literal

    view, lines = _view(_FED)
    call = _call_at(view, _line(lines, "@literal"))
    site = SiteKey(Span(M, call.lineno, call.col_offset, call.end_lineno or 0, call.end_col_offset or 0), "call")
    assert one_literal(view, site, call) is None


def test_a_loop_s_first_value_says_nothing_under_the_scope_stop() -> None:
    """renderings' first-pass value of a name: a non-Binding write (the stop's Span) gives None (fail closed already)."""
    from bamboo.codemap.core.evaluator import renderings as R
    from bamboo.codemap.core.keys import DefKey

    view, lines = _view(_FED)
    loop = next(one for one in ast.walk(view.index.trees[M]) if isinstance(one, ast.For)
                and one.lineno == _line(lines, "@loop"))  # fmt: skip
    reader = R._Reader(view, R.Hooks(DefKey(M, "h")))
    assert reader._first_value(loop, "first") is None
