"""``bamboo.codemap.core.view``: spec 2.3's views on the CallSite records, and the interim views with today's
spellings (step 5, x13_cx/p219/design_step5.md)."""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import reach, view
from bamboo.codemap.core.callsites import Builder, build_index
from bamboo.codemap.core.keys import Corpus, DefKey, Module

PACKAGE = "pkg"
CORPUS = Corpus("panda", "panda-server")

_SOURCE = """\
import json

class Base:
    def run(self):
        self.step()

    def step(self):
        pass

class Child(Base):
    def step(self):
        json.dumps({})

def helper():
    pass

def start():
    Child().run()
    helper()
    helper()
    unknown.step()
    sorted([], key=lambda one: helper())
"""


def _key(qualname: str) -> DefKey:
    return DefKey(Module(CORPUS, f"{PACKAGE}/m.py"), qualname, 0)


def _sites(tmp_path: Path) -> tuple[view.Sites, calls_mod.Calls, Builder]:
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(_SOURCE))
    calls = calls_mod.Calls(calls_mod.Types({PACKAGE: root}, {}))
    index = build_index(calls.types)
    builder = Builder(calls, index)
    return view.Sites(builder.build(), index), calls, builder


def test_the_spec_views_read_the_records(tmp_path):
    sites, _calls, _builder = _sites(tmp_path)
    start = _key("start")
    kinds = sorted({one.site.kind for one in sites.calls_from(start)})
    assert kinds == ["call", "handed"]
    assert [outcome.open for _one, outcome in sites.holes_of(start)] == ["receiver-undeclared"]
    callers = sites.callers(_key("helper"))
    assert {one.site.span.line for one, _outcome, _target in callers} == {19, 20, 22}  # the lambda's call too
    assert sites.named(Module(CORPUS, f"{PACKAGE}/m.py"), "helper") == [_key("helper")]
    assert sites.closed_counts(name="outside_calls_back_only_handed")
    assert all(not outcome.targets for _one, outcome in sites.resolver_stops())


def test_the_closure_follows_targets_with_the_class_self_is(tmp_path):
    sites, _calls, _builder = _sites(tmp_path)
    reached = sites.closure([_key("start")])
    assert _key("Base.run") in reached and _key("helper") in reached
    classes, fewest = reached[_key("Child.step")]
    assert classes == frozenset({_key("Child")}) and fewest == 2  # start -> Base.run (as Child) -> Child.step
    assert _key("Base.step") not in reached  # Base.run runs as Child here


def test_the_interim_view_gives_today_s_edges_holes_and_settles(tmp_path):
    rows = view.reach_rows(*_sites(tmp_path)[1:2])
    row = next(one for one in rows if one.owner == f"{PACKAGE}/m.py::start")
    edges = view.edges_of(row)
    helper = [one for one in edges if one.to == f"{PACKAGE}/m.py::helper" and one.how == "call"]
    assert [(one.line, one.lines, one.callee) for one in helper] == [(20, [19, 20], "helper")]  # grouped, as today
    lambdas = [one for one in edges if one.how == "handed"]
    assert [one.to for one in lambdas] == [f"{PACKAGE}/m.py::start.<locals>.<lambda>"]  # a lambda handed: class C
    (hole,) = view.holes_in(row)
    assert (hole.line, hole.callee, hole.why) == (21, "unknown.step", "the receiver's class is not declared")
    assert view.settled_of(row) == {"object_init_runs_nothing": 1, "builtin_dunder_unchecked": 1}  # Child(), sorted
    record = reach.ReachGraph(rows)
    came = record.closure([f"{PACKAGE}/m.py::start"])
    assert (f"{PACKAGE}/m.py::start.<locals>.<lambda>", "") in came  # the closure enters a lambda handed


def test_a_row_read_from_a_dump_has_no_view():
    from bamboo.codemap.core.models import ReachNode

    row = ReachNode(name="n", map_id="m", derived_from="v", owner="pkg/m.py::f", function="f")
    with pytest.raises(LookupError):
        view.edges_of(row)


# --- carried to step 9 (the auditor's A38): the interim views go with today's spellings ---------------------------

_INTERIM = ("Spelled", "Edge", "Hole", "Stop", "edges_of", "holes_in", "settled_of", "pruned", "edited", "bind",
            "attach", "of", "spell_for", "reach_rows", "reach_record")  # fmt: skip


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="carried to step 9: the interim views with today's owner spellings are deleted when records carry keys",
)
def test_step9_no_interim_owner_views():
    assert [name for name in _INTERIM if hasattr(view, name)] == []
    root = Path(view.__file__).parents[2]
    pattern = re.compile(r"\bview\.(" + "|".join(_INTERIM) + r")\b")
    users = sorted(
        str(path.relative_to(root))
        for path in root.rglob("*.py")
        if "querier" not in path.parts and pattern.search(path.read_text())
    )
    assert users == []


# --- the reach record's gate on lambdas (tmaeno, 2026-12-06) ----------------------------------------------------------

_LAMBDAS = """\
def helper():
    pass

def start(items):
    items.sort(key=lambda one: helper())

def risky(items):
    items.sort(key=lambda one: unknown.step())

class Job:
    def step(self):
        pass
"""


def _lambda_record(tmp_path: Path) -> tuple[reach.ReachGraph, calls_mod.Calls]:
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(_LAMBDAS)
    calls = calls_mod.Calls(calls_mod.Types({PACKAGE: root}, {}))
    return view.reach_record(calls), calls


def test_an_edge_into_a_lambda_needs_no_row_but_a_hole_in_a_lambda_fails_the_gate(tmp_path):
    from bamboo.codemap.core import gates
    from bamboo.codemap.core.models import MapFragment

    record, _calls = _lambda_record(tmp_path)
    assert f"{PACKAGE}/m.py::start.<locals>.<lambda>" not in record.rows  # rows are per function
    fragment = MapFragment(map_id="m", derived_from="v", reach_graph=list(record.rows.values()))
    view.attach(fragment, record.spelled)
    result = gates.reach_records_resolve(fragment)
    # start's lambda only calls helper: its edge passes.  risky's holds a hole a reader by line cannot see.
    assert result.failures == [
        f"{PACKAGE}/m.py::risky.<locals>.<lambda>:8 a hole in a lambda: a reader by line reads it as the function's"
        " around it"
    ]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="carried to step 9: a reader by line asks a call's own scope by its position or key (a line can hold a "
    "function's code and a lambda's)",
)
def test_step9_a_line_of_a_lambda_is_asked_by_its_own_scope(tmp_path):
    import ast

    record, calls = _lambda_record(tmp_path)
    tree = calls.types.tree(f"{PACKAGE}/m.py")
    (inside,) = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "unknown.step"
    ]  # fmt: skip
    # Line 8 holds risky's own call (items.sort) and its lambda's (unknown.step): the hole is the lambda's.
    assert record.hole_at(f"{PACKAGE}/m.py", inside) is not None
