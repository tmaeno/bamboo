"""ORIGIN on the scopes core's flow view does not read as Python binds them (the map's M1 step 5a-3, spec v0.44.11
11.3 values_along rule 7; the auditor's R612 / R615 / R619 / R621; the querier's probe m1cs/probe_scopes_r625.py).

ORIGIN reads a name only through FlowView.values_along(local=name).  The flow view gives a lambda or a comprehension
no scope of its own and does not see a nested def's ``nonlocal`` store, so before 5a-3 ORIGIN answered the enclosing
function's write for a name such a scope binds or reads late, and missed a nested ``nonlocal`` rebinding.  Now the
flow view answers a ``scope-not-read`` stop at the statement: alone where the statement's lambda / comprehension binds
the name or reads it late, beside the enclosing writes for a nested ``nonlocal`` store.  ORIGIN passes the stop on
with the statement's line (its ``_read_in`` keeps a write that is no Binding).  The controls keep their answers.

Every case is read on the consumer's path, Origin.handed_sources(g, "value"), one caller each."""

from __future__ import annotations

import textwrap
from pathlib import Path as FsPath

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.flowview import SCOPE_NOT_READ
from bamboo.codemap.core.keys import DefKey, Module
from bamboo.codemap.core.view import FlowView
from bamboo.querier.entry import Entry
from bamboo.querier.origin import END_CONSTANT, STOP_UNREACHED, Origin
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
FILE = f"{PACKAGE}/h.py"
M = Module(FIXTURE, FILE)

_SOURCE = """\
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
    LEVEL = "enclosing-value"  # @w6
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
    LEVEL = "local-value"  # @w4
    return g(LEVEL)  # @r4


def outer10():
    LEVEL = "enclosing-value"  # @w10
    def peek():
        nonlocal LEVEL
        return LEVEL
    peek()
    return g(LEVEL)  # @r10


def late11():
    LEVEL = "early-value"
    f = lambda: g(LEVEL)  # @r11
    LEVEL = "late-value"
    return f()


def gen12(items):
    for LEVEL in items:
        if any(g(LEVEL) for x in items):  # @r12
            return LEVEL
"""


def _line(marker: str) -> int:
    for number, text in enumerate(_SOURCE.splitlines(), 1):
        if text.rstrip().endswith(marker):
            return number
    raise AssertionError(f"no line holds {marker!r}")


@pytest.fixture(scope="module")
def by_caller(
    tmp_path_factory,
) -> dict[int, tuple[list[tuple[str, int]], list[tuple[str, str, int]]]]:
    """handed_sources(g, "value"), per caller line: (ways as (end kind, the end's line), stops as (reason, name,
    line))."""
    root = tmp_path_factory.mktemp("fixture") / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "h.py").write_text(textwrap.dedent(_SOURCE))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: FsPath(root)}), {}))
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    origin = Origin(Entry(FlowView(calls.index), sites))
    found = {}
    for site, sources in origin.handed_sources(DefKey(M, "g"), "value"):
        assert site is not None
        ways = []
        for way in sources.ways:
            expr = way.end.expr
            assert expr is not None
            ways.append((way.end.kind, expr.line))
        ways.sort()
        stops = sorted((stop.reason, stop.what, stop.at.line) for stop in sources.stops)
        found[site.span.line] = (ways, stops)
    return found


def test_every_caller_of_g_is_read(by_caller) -> None:
    assert sorted(by_caller) == sorted(_line(f"@r{n}") for n in range(4, 13))


@pytest.mark.parametrize(
    ("read", "write"),
    [
        ("@r4", "@w4"),  # control: a local read where it is bound
        (
            "@r10",
            "@w10",
        ),  # a nested def that declares `nonlocal` and only reads stores nothing (R621)
    ],
)
def test_a_controls_answer_stays_its_write(by_caller, read, write) -> None:
    assert by_caller[_line(read)] == ([(END_CONSTANT, _line(write))], [])


@pytest.mark.parametrize(
    "read",
    [
        "@r5",  # a closure's free variable, rebound by a sibling's `nonlocal` store
        "@r9",  # a comprehension target only the module binds besides: no enclosing local
    ],
)
def test_a_name_no_statement_write_reaches_stops_unreached(by_caller, read) -> None:
    line = _line(read)
    assert by_caller[line] == ([], [(STOP_UNREACHED, "LEVEL", line)])


def test_a_nested_nonlocal_store_gives_the_enclosing_write_and_the_stop(
    by_caller,
) -> None:
    # 2b761f07 answered the enclosing write alone: the `nonlocal` rebinding was missed.
    line = _line("@r6")
    assert by_caller[line] == (
        [(END_CONSTANT, _line("@w6"))],
        [(SCOPE_NOT_READ, "LEVEL", line)],
    )


@pytest.mark.parametrize(
    "read",
    [
        "@r7",  # a lambda parameter with an enclosing local's name
        "@r8",  # a comprehension target with an enclosing local's name
        "@r11",  # a lambda body reads an enclosing local that is written after it (Python binds late)
        "@r12",  # a generator's element reads the loop target (db_read_handlers.py:252's form)
    ],
)
def test_a_name_an_inner_scope_binds_or_reads_late_stops_alone(by_caller, read) -> None:
    # 2b761f07 answered @r7, @r8 and @r11 with the enclosing write (wrong), and @r12 with loop-target.
    line = _line(read)
    assert by_caller[line] == ([], [(SCOPE_NOT_READ, "LEVEL", line)])
