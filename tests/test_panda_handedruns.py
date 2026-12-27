"""The statements run by a runner handed to a function (bamboo.codemap.panda.handedruns)."""

from __future__ import annotations

import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import unheld as U
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder, Closed, Outcome, Target
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.keys import DefKey, Module, SiteKey, Span
from bamboo.codemap.panda import handedruns, runnerargs
from bamboo.codemap.panda.leads import LeadingWords
from tests.codemap_roots import FIXTURE, fixture_roots

_M = """\
import asyncio
import contextlib
import functools
from typing import Any


def changes(made: Any) -> Any:
    return made


class P:
    cur: Any

    def trip(self, sql: str, binds: Any) -> Any:
        return self.cur.execute(sql, binds)

    def f(self, x: Any) -> Any:
        return {use}


class T:
    def by(self, run: Any, x: Any) -> Any:
        return run("SELECT 1 FROM t", x)

    def either(self, run: Any, x: Any) -> Any:
        return run("SELECT 1 FROM t", x)

    @staticmethod
    def still(run: Any, x: Any) -> Any:
        return run("SELECT 1 FROM t", x)

    @changes
    def changed(self, run: Any, x: Any) -> Any:
        return run("SELECT 1 FROM t", x)

    @contextlib.contextmanager
    def closing(self, run: Any, x: Any) -> Any:
        yield run("SELECT 1 FROM t", x)

    @classmethod
    def whole(cls, run: Any, x: Any) -> Any:
        return run("SELECT 1 FROM t", x)


class U(T):
    def either(self, run: Any, x: Any) -> Any:
        return run("UPDATE t SET x=1", x)


def a_t() -> T:
    return U()


def on(x: Any, run: Any) -> Any:
    return look(run, x)


@changes
def marked(run: Any, x: Any) -> Any:
    return run("SELECT 1 FROM t", x)


@functools.lru_cache(maxsize=None)
def kept(run: Any, x: Any) -> Any:
    return run("SELECT 1 FROM t", x)


def look(run: Any, x: Any) -> Any:
"""
_READS = 'return run("SELECT 1 FROM t WHERE x=:x" + " /* c */", x)'


def _follow(root: Path, use: str, body: str = _READS) -> handedruns.Followed:
    package = root / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "m.py").write_text(_M.replace("{use}", use) + textwrap.indent(textwrap.dedent(body), "    ") + "\n")
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": package}), {}))
    laid = runnerargs.lay({module.path: tree for module, tree in calls.index.trees.items()})
    builder = Builder(calls, calls.index)
    placed = builder.build()
    hits, _figures = U.unheld_references(calls.index.trees.items(), [], calls.index, calls.typed.mro, placed,
                                         builder.handed_nothing)  # fmt: skip
    sites = view.Sites(placed, calls.index, unheld=U.by_def(hits))
    flow = view.FlowView(calls.index)
    modules = {module.path: module for module in calls.index.trees}
    return handedruns.follow(laid.handed, flow, sites, LeadingWords(flow, sites).of,
                             lambda path, node: span_of(modules[path], node))  # fmt: skip


def _why(root: Path, use: str, body: str = _READS) -> str:
    with pytest.raises(runnerargs.UnreadRunnerCalls) as raised:
        _follow(root, use, body)
    return str(raised.value)


@pytest.mark.parametrize("use, handing", [
    ("look(self.trip, x)", 1), ("look(run=self.trip, x=x)", 1), ("on(x, self.trip)", 2),
    ("T().by(self.trip, x)", 1), ("T.by(T(), self.trip, x)", 1), ("T.still(self.trip, x)", 1),
    ("T().still(self.trip, x)", 1), ("T.whole(self.trip, x)", 1),
])  # fmt: skip
def test_a_runner_handed_over_is_followed_to_the_selects_it_runs(tmp_path, use, handing):
    found = _follow(tmp_path, use)
    assert len(found.handing) == handing and len(found.running) == 1


def test_every_use_of_the_parameter_is_read(tmp_path):
    found = _follow(tmp_path, "look(self.trip, x)", """\
        for one in x:
            rows = [run("SELECT 2 FROM t", y) for y in x]
        if x:
            return look(run, rows)
        return run("select 3 from t", {})""")
    assert len(found.running) == 2 and len(found.handing) == 2


@pytest.mark.parametrize("body, why", [
    ('return run("UPDATE t SET x=1", x)', "its texts start with UPDATE"),
    ("return run(x, {})", "a statement run by run"),
    ('return run(sql="SELECT 1 FROM t")', "no statement at its place"),
    ('return run(*["SELECT 1 FROM t"])', "no statement at its place"),
    ("return run", "neither called nor handed on"),
    ("x.run = run", "neither called nor handed on"),
    ("go = run\nreturn go('UPDATE t SET x=1')", "neither called nor handed on"),
    ("return [run]", "neither called nor handed on"),
    ("return run is x", "neither called nor handed on"),
    ("run = x\nreturn run('SELECT 1 FROM t')", "bound again"),
    ("return lambda: run('SELECT 1 FROM t')", "read in a function inside"),
    ("def g():\n    return run('SELECT 1 FROM t')\nreturn g()", "read in a function inside"),
    ("return sorted(x, key=run)", "not placed at one function"),
    ("return x.unknown(run)", "not placed at one function"),
])  # fmt: skip
def test_any_other_use_stops_the_build(tmp_path, body, why):
    assert why in _why(tmp_path, "look(self.trip, x)", body)


@pytest.mark.parametrize("use, why", [
    ("map(self.trip, x)", "not placed at one function"),
    ("x(self.trip)", "not placed at one function"),
    ("(look if x else on)(self.trip, x)", "not placed at one function"),
    ("look(*x, self.trip)", "at no one parameter"), ("a_t().either(self.trip, x)", "not placed at one function"),
    ("T(self.trip)", "not placed at one function"),
    ("marked(self.trip, x)", "not placed at one function"),
    ("kept(self.trip, x)", "not placed at one function"),
    ("T().closing(self.trip, x)", "at no one parameter"), ("T().changed(self.trip, x)", ""),
    ("look(x, x, self.trip)", "at no one parameter"), ("look(x, runs=self.trip)", "at no one parameter"),
    ("asyncio.to_thread(look, self.trip, x)", "not placed at one function"),
])  # fmt: skip
def test_a_call_that_does_not_say_where_the_runner_goes_stops_the_build(tmp_path, use, why):
    assert why in _why(tmp_path, use)


_AT = Span(Module(FIXTURE, "pkg/m.py"), 1, 0, 1, 9)
_KEY = DefKey(_AT.module, "look")


@pytest.mark.parametrize("outcomes, placed", [
    ([Outcome(targets=(Target(_KEY),))], True),
    ([Outcome(targets=(Target(_KEY),)), Outcome(targets=(Target(_KEY),))], True),
    ([Outcome(targets=(Target(_KEY),)), Outcome(open="by-module")], False),
    ([Outcome(targets=(Target(_KEY),)), Outcome(placing="by-module")], False),
    ([Outcome(targets=(Target(_KEY),)), Outcome(closed=Closed("premise", "object_init_runs_nothing", "python:no-corpus-dunder"))], False),
    ([Outcome(targets=(Target(_KEY, mode="thread"),))], False),
    (None, False),
])  # fmt: skip
def test_the_call_a_runner_is_handed_to_reaches_one_def_and_nothing_else(outcomes, placed):
    """What the resolver says of a call beside its target may be another function, handed the same runner."""
    site = SiteKey(_AT, "call")
    found = [SimpleNamespace(site=site, outcomes=tuple(outcomes))] if outcomes is not None else []
    reader = handedruns._Follower(None, SimpleNamespace(found=found), None)  # type: ignore[arg-type]
    assert (reader._target(_AT) is not None) is placed
