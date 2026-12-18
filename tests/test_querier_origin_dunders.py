"""ORIGIN on a dunder's parameters handed by a builtin call (R912 / R913; the map's view fix fd80650a, R921 / R925).

``setattr(o, n, v)`` runs ``type(o).__setattr__(o, n, v)`` and ``getattr(o, n)`` runs ``type(o).__getattr__(o, n)``
where the attribute is missing.  Before the view fix, ``FlowView.arguments_at`` bound such a call's arguments to the
dunder's parameters shifted by one (``o`` to ``name``, ``n`` to ``value``), so ORIGIN followed the wrong argument:
``__setattr__``'s ``value`` ended at the attribute's name.  The probe that showed it is
querier-measure/p224/probe_setattr_bind.py; these tests pin ORIGIN's side of the fix.

Each answer also carries the callers-not-known stop the dunder's callers list gives (``implicit:<name>``, and
``site:setattr`` for the attribute store that runs ``__setattr__`` with no call), so no answer is a bare END.  The
store ``c.other = 7`` is no caller: it stops, and binds nothing."""

from __future__ import annotations

import textwrap
from pathlib import Path as FsPath

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.keys import DefKey, Module, Span
from bamboo.codemap.core.view import FlowView
from bamboo.querier.entry import Entry
from bamboo.querier.origin import END_CONSTANT, Origin
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
FILE = f"{PACKAGE}/h.py"
M = Module(FIXTURE, FILE)

_SOURCE = """\
class C:
    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)


class D:
    def __getattr__(self, name):
        return name


def f():
    c = C()
    setattr(c, "attr", 5)  # @s1
    c.other = 7  # @s2
    d = D()
    return getattr(d, "missing")  # @g1
"""


def _line(marker: str) -> int:
    for number, text in enumerate(_SOURCE.splitlines(), 1):
        if text.rstrip().endswith(marker):
            return number
    raise AssertionError(f"no line holds {marker!r}")


def _text(expr: Span) -> str:
    """The source text an END's expression starts at, to the end of its argument."""
    line = _SOURCE.splitlines()[expr.line - 1]
    return line[expr.col :].split(",")[0].split(")")[0]


@pytest.fixture(scope="module")
def answers(
    tmp_path_factory,
) -> dict[
    tuple[str, str], tuple[list[tuple[int, str, int, str]], set[tuple[str, str]]]
]:
    """handed_sources per (dunder, parameter): (ways as (caller line, end kind, end line, end text), stops as
    (reason, what))."""
    root = tmp_path_factory.mktemp("fixture") / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "h.py").write_text(textwrap.dedent(_SOURCE))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: FsPath(root)}), {}))
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    origin = Origin(Entry(FlowView(calls.index), sites))
    found = {}
    for qual, param in (
        ("C.__setattr__", "name"),
        ("C.__setattr__", "value"),
        ("D.__getattr__", "name"),
    ):
        ways: list[tuple[int, str, int, str]] = []
        stops: set[tuple[str, str]] = set()
        for site, sources in origin.handed_sources(DefKey(M, qual), param):
            for way in sources.ways:
                assert site is not None and way.end.expr is not None
                ways.append(
                    (
                        site.span.line,
                        way.end.kind,
                        way.end.expr.line,
                        _text(way.end.expr),
                    )
                )
            stops |= {(stop.reason, stop.what) for stop in sources.stops}
        found[(qual, param)] = (sorted(ways), stops)
    return found


@pytest.mark.parametrize(
    ("qual", "param", "marker", "text"),
    [
        ("C.__setattr__", "name", "@s1", '"attr"'),  # before the fix: o, closed at C()
        ("C.__setattr__", "value", "@s1", "5"),  # before the fix: the "attr" literal
        (
            "D.__getattr__",
            "name",
            "@g1",
            '"missing"',
        ),  # before the fix: o, closed at D()
    ],
)
def test_a_builtin_call_hands_each_dunder_parameter_its_own_argument(
    answers, qual, param, marker, text
) -> None:
    ways, _stops = answers[(qual, param)]
    assert ways == [(_line(marker), END_CONSTANT, _line(marker), text)]


@pytest.mark.parametrize(
    ("qual", "param", "what"),
    [
        ("C.__setattr__", "name", "site:setattr; implicit:__setattr__"),
        ("C.__setattr__", "value", "site:setattr; implicit:__setattr__"),
        ("D.__getattr__", "name", "implicit:__getattr__"),
    ],
)
def test_the_callers_not_known_stop_stays_beside_the_way(
    answers, qual, param, what
) -> None:
    """The store at @s2 is no caller: it is the ``site:setattr`` stop, never a way."""
    ways, stops = answers[(qual, param)]
    assert ("callers-not-known", what) in stops
    assert all(line != _line("@s2") for line, _kind, _end, _text_ in ways)
