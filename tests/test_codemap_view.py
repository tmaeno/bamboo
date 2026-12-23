"""``bamboo.codemap.core.view``: spec 2.3's views on the CallSite records, and the interim views with today's
spellings (step 5, x13_cx/p219/design_step5.md)."""

from __future__ import annotations

import ast
import textwrap
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import callsites as callsites_mod
from bamboo.codemap.core import reach, view
from bamboo.codemap.core.callsites import Builder, CallSite, Closed
from bamboo.codemap.core.keys import DefKey, Module
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
CORPUS = FIXTURE  # the fixture's "pkg" names its corpus (tests/codemap_roots.py)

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
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    index = calls.index
    builder = Builder(calls, index)
    return view.Sites(builder.build(), index, unheld={}), calls, builder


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
    # Child(), sorted([]): a list runs no corpus dunder, checked per site with mypy's types (step 6a)
    assert view.settled_of(row) == {"object_init_runs_nothing": 1, "builtin_runs_no_corpus_code": 1}
    record = reach.ReachGraph(rows)
    came = record.closure([f"{PACKAGE}/m.py::start"])
    assert (f"{PACKAGE}/m.py::start.<locals>.<lambda>", "") in came  # the closure enters a lambda handed


def test_a_row_read_from_a_dump_has_no_view():
    from bamboo.codemap.core.models import ReachNode

    row = ReachNode(name="n", map_id="m", derived_from="v", owner="pkg/m.py::f", function="f")
    with pytest.raises(LookupError):
        view.edges_of(row)


def test_view_of_a_fragment_read_from_a_dump_makes_no_unguarded_sites():
    """view.of builds no Sites (R1040): on a fragment read from a dump it raises where a row has no view, and with no
    rows it gives the empty view, whose lists all stop (no-caller).  So sites_from_dump, guarded unless the dump's
    hand_ins are given, is the one load path that makes a Sites (design hand-ins d2 section 3)."""
    from bamboo.codemap.core.keys import DefKey, Module
    from bamboo.codemap.core.models import MapFragment, ReachNode
    from tests.codemap_roots import FIXTURE

    row = ReachNode(name="n", map_id="m", derived_from="v", owner="pkg/m.py::f", function="f")
    with pytest.raises(LookupError, match="a dump read has none"):
        view.of(MapFragment(map_id="m", derived_from="v", reach_graph=[row]))
    empty = view.of(MapFragment(map_id="m", derived_from="v")).sites
    said = empty.callers_of(DefKey(Module(FIXTURE, "pkg/m.py"), "f", 0))
    assert not said.complete and said.stops == ("no-caller",) and said.premises == ()


# --- carried to step 9 (the auditor's A38, A41 S3): the interim views go with today's spellings ------------------

#: What ``core.view`` may hold once records carry keys: spec 2.3's views (an allow-list, so an interim name added
#: later is caught without being listed).
_SPEC_VIEWS = frozenset({"Sites", "Scope"})
_VIEW_MODULE = "bamboo.codemap.core.view"


def _view_names_used(tree: ast.Module, package: str) -> set[str]:
    """Every name of ``core.view`` *tree* imports or reads off it, in any form.

    *package* is the dotted package the module sits in, against which a relative import is resolved.
    """
    used: set[str] = set()
    bound: dict[str, str] = {}  # a local name -> the module it holds
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")
                base = ".".join(parts[: len(parts) - node.level + 1] + ([node.module] if node.module else []))
            if base == _VIEW_MODULE:
                used |= {alias.name for alias in node.names}
            bound |= {alias.asname or alias.name: f"{base}.{alias.name}" for alias in node.names}
        elif isinstance(node, ast.Import):
            for alias in node.names:  # ``import a.b.c`` binds ``a``; ``import a.b.c as m`` binds ``m`` to a.b.c
                top = alias.name.split(".")[0]
                bound[alias.asname or top] = alias.name if alias.asname else top
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        head, _, rest = ast.unparse(node.value).partition(".")
        if head in bound and ".".join(filter(None, (bound[head], rest))) == _VIEW_MODULE:
            used.add(node.attr)
    return {name for name in used if not name.startswith("__")}  # a module's own dunders are no view


def _package_of(path: Path, root: Path) -> str:
    """The package a relative import in *path* starts from: its directory, for a module and an ``__init__`` alike."""
    return ".".join(path.relative_to(root).parent.parts)


@pytest.mark.parametrize(
    ("package", "source", "names"),
    [
        ("tests", "from bamboo.codemap.core.view import Spelled", {"Spelled"}),
        ("tests", "from bamboo.codemap.core import view\nview.edges_of(x)", {"edges_of"}),
        ("tests", "from bamboo.codemap.core import view as V\nV.edges_of(x)", {"edges_of"}),
        ("tests", "import bamboo.codemap.core.view as v\nv.built_view()", {"built_view"}),
        ("tests", "import bamboo.codemap.core.view\nbamboo.codemap.core.view.Spelled", {"Spelled"}),
        ("tests", "from bamboo.codemap import core\ncore.view.edges_of(x)", {"edges_of"}),
        ("bamboo.codemap.core", "from . import view\nview.edges_of(x)", {"edges_of"}),
        ("bamboo.codemap.core", "from .view import Spelled", {"Spelled"}),
        ("bamboo.codemap.panda", "from ..core import view as V\nV.edges_of(x)", {"edges_of"}),
        ("bamboo.codemap.panda", "from ..core.view import built_view", {"built_view"}),
        ("bamboo.codemap", "from .core import view\nview.Sites", {"Sites"}),
        ("bamboo.codemap.panda", "from . import view\nview.edges_of(x)", set()),  # panda's own view, not core's
        ("tests", "import bamboo.codemap.core.view as v\nimport os\nos.path.join(a)", set()),
    ],
)
def test_the_step9_scan_reads_every_import_form(package, source, names):
    assert _view_names_used(ast.parse(source), package) == names


def test_a_file_s_package_is_its_directory():
    root = Path("/r")
    assert _package_of(root / "bamboo/codemap/core/view.py", root) == "bamboo.codemap.core"
    assert _package_of(root / "bamboo/codemap/core/__init__.py", root) == "bamboo.codemap.core"
    assert _package_of(root / "tests/test_codemap_view.py", root) == "tests"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="carried to step 9: the interim views with today's owner spellings are deleted when records carry keys",
)
def test_step9_no_interim_owner_views(tmp_path):
    from bamboo.codemap.core.models import MapFragment, ReachNode

    view_tree = ast.parse(Path(view.__file__).read_text())
    defined: set[str] = set()
    for node in view_tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Assign):
            defined |= {one.id for one in node.targets if isinstance(one, ast.Name)}
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined.add(node.target.id)
    assert sorted(name for name in defined if not name.startswith("_")) == sorted(_SPEC_VIEWS)
    root = Path(view.__file__).parents[3]
    users = sorted(
        (str(path.relative_to(root)), name)
        for top in ("bamboo", "tests")
        for path in (root / top).rglob("*.py")
        if "querier" not in path.parts and path.name != "test_querier.py" and path != Path(view.__file__)
        for name in _view_names_used(ast.parse(path.read_text()), _package_of(path, root)) - _SPEC_VIEWS
    )
    assert users == []
    builder = _sites(tmp_path)[2]
    assert [name for name in ("texts", "routes") if hasattr(builder, name)] == []
    assert not hasattr(callsites_mod, "_text_node")  # it cuts today's callee texts only
    assert [model.__name__ for model in (ReachNode, MapFragment) if "_spelled" in model.__private_attributes__] == []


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
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    return view.reach_record(calls), calls


def test_an_edge_into_a_lambda_needs_no_row_and_its_hole_is_held_by_the_function_s_row(tmp_path):
    """tmaeno 2026-12-07 Q2 (rb6as: 7 holes in update_job's lambdas, pilot_api.py:550-560): a row holds the holes of
    the lambdas in its function as its own (``view.holes_in``, ``hole_at``) -- every reader by line agrees --, each
    marked with the lambda it is of (``Hole.held_by``); the gate passes them.  A lambda whose hole no function's row
    holds (at a module's top) fails it."""
    from bamboo.codemap.core import gates
    from bamboo.codemap.core.models import MapFragment

    record, _calls = _lambda_record(tmp_path)
    risky, its_lambda = f"{PACKAGE}/m.py::risky", f"{PACKAGE}/m.py::risky.<locals>.<lambda>"
    assert f"{PACKAGE}/m.py::start.<locals>.<lambda>" not in record.rows  # rows are per function
    held = [(hole.line, hole.held_by) for hole in view.holes_in(record.rows[risky]) if hole.callee == "unknown.step"]
    assert held == [(8, its_lambda)]
    assert [hole.held_by for hole in record.spelled.holes(its_lambda)] == [its_lambda]
    fragment = MapFragment(map_id="m", derived_from="v", reach_graph=list(record.rows.values()))
    view.attach(fragment, record.spelled)
    assert gates.reach_records_resolve(fragment).failures == []
    # The closure enters the lambda (the sort's key) and holds risky's row: the hole is said once.
    reached = record.reach([risky], reach.Destination({}, []), by_name=False)
    assert [one for one in reached.holes if " unknown.step -- " in one] == [
        f"{risky}:8 unknown.step -- " + held_why(record)
    ]


def held_why(record: reach.ReachGraph) -> str:
    (hole,) = record.spelled.holes(f"{PACKAGE}/m.py::risky.<locals>.<lambda>")
    return hole.why


def test_a_hole_in_a_lambda_no_function_s_row_holds_fails_the_gate(tmp_path):
    from bamboo.codemap.core import gates
    from bamboo.codemap.core.models import MapFragment

    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(
        "class Job:\n    def top(self):\n        pass\n\nON_TOP = sorted([1], key=lambda one: unknown.top())\n"
    )
    record = view.reach_record(calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {})))
    fragment = MapFragment(map_id="m", derived_from="v", reach_graph=list(record.rows.values()))
    view.attach(fragment, record.spelled)
    assert gates.reach_records_resolve(fragment).failures == [
        f"{PACKAGE}/m.py::<lambda>:5 a hole in a lambda no function's row holds: a reader by line reads it nowhere"
    ]


def test_a_map_with_rows_and_no_call_site_fails_the_call_site_gate(tmp_path):
    """From step 5 the CallSite records are every reader's calls: a build writing none would pass every gate on calls
    with nothing to check (auditor A41 S6)."""
    from bamboo.codemap.core import gates
    from bamboo.codemap.core.models import MapFragment

    record, _calls = _lambda_record(tmp_path)
    fragment = MapFragment(map_id="m", derived_from="v", reach_graph=list(record.rows.values()))
    result = gates.call_sites_are_well_formed(fragment)
    assert (result.passed, result.failures) == (
        False,
        ["no call site recorded, though the map holds 0 definition(s) and 4 row(s)"],
    )
    assert "call-sites-are-well-formed" in {one.gate for one in gates.run_all(fragment)}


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
    # Line 8 holds risky's own call (items.sort) and its lambda's (unknown.step): the hole is the lambda's, not one of
    # the function around it (auditor A41 b).
    assert record.hole_at(f"{PACKAGE}/m.py", inside) == (f"{PACKAGE}/m.py::risky.<locals>.<lambda>", 8, "unknown.step")


# --- carried to step 9b (T12 iii; auditor A41 S5): a decorator factory's wrapper runs on every call -------------------

_DECORATED = """\
def check(role):
    pass

def validated(role):
    def decorator(func):
        def wrapper(*args, **kwargs):
            check(role)
            return func(*args, **kwargs)
        return wrapper
    return decorator

@validated("production")
def endpoint():
    pass
"""


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="carried to step 9b: a function a corpus decorator factory decorates runs the wrapper the factory returns",
)
def test_step9b_a_decorated_function_reaches_its_wrapper_s_calls_or_says_it_cannot(tmp_path):
    """``@request_validation(...)`` (pandaserver/api/v1/common.py) returns a wrapper that runs on every request --
    ``get_dn``, ``has_production_role``, a SELECT on JEDI_Tasks -- before the endpoint.  From step 5 the factory's
    call is the module body's (class A), and the endpoint's record shows neither the wrapper's calls nor a hole."""
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(_DECORATED)
    record = view.reach_record(calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {})))
    endpoint = f"{PACKAGE}/m.py::endpoint"
    reached = {owner for owner, _cls in record.closure([endpoint])}
    holes = [hole.callee for hole in view.holes_in(record.rows[endpoint])]
    assert f"{PACKAGE}/m.py::check" in reached or any("validated" in callee for callee in holes)


_CALLERS_SOURCE = """\
import threading

def helper(x):
    return x

def worker():
    pass

def fed(fn):
    return fn

def start(unknown):
    helper(1)
    helper(2)
    threading.Thread(target=worker).start()
    fed(helper)
    unknown.handle()

def lonely():
    pass

class Svc:
    def handle(self):
        pass
"""


def _sites_of(tmp_path: Path, source: str) -> view.Sites:
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(source))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    return view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})


def test_callers_of_says_the_calls_into_a_def_and_whether_they_are_every_one(tmp_path):
    """The shared parts' 2.1 (x13_cx/p225/design.md): a call-kind site and a launch are callers, each site once; a
    handed definition that is no launch, a send and a call by the name placed nowhere stop the list; no call at all
    stops it too."""
    import dataclasses

    sites = _sites_of(tmp_path, _CALLERS_SOURCE)
    helper = sites.callers_of(_key("helper"))
    assert sorted(one.site.site.span.line for one in helper.calls) == [13, 14]
    assert {one.via for one in helper.calls} == {"instance"} and not any(one.launched for one in helper.calls)
    # fed(helper) hands helper as a value: a site that is no call and no launch.
    assert helper.stops == ("site:handed",) and not helper.complete
    worker = sites.callers_of(_key("worker"))
    assert [(one.site.site.span.line, one.launched) for one in worker.calls] == [(15, True)]
    assert worker.complete and worker.stops == ()
    # unknown.handle() is spelled with Svc.handle's name and placed nowhere (no rule closes it: a corpus method bears
    # the name): it may reach Svc.handle.  A call a rule closes is none (today's missed).
    handle = sites.callers_of(_key("Svc.handle"))
    assert handle.calls == () and handle.stops == ("missed:handle", "no-caller")
    fed = sites.callers_of(_key("fed"))
    assert [one.site.site.span.line for one in fed.calls] == [16] and fed.complete and fed.stops == ()
    lonely = sites.callers_of(_key("lonely"))
    assert lonely.calls == () and lonely.stops == ("no-caller",) and not lonely.complete
    # A send: the same call with its target's mode request is no caller, and stops the list.
    sent = [
        dataclasses.replace(
            one,
            outcomes=tuple(
                dataclasses.replace(
                    outcome,
                    targets=tuple(
                        dataclasses.replace(target, mode="request") if target.def_ == _key("fed") else target
                        for target in outcome.targets
                    ),
                )
                for outcome in one.outcomes
            ),
        )
        for one in sites.found
    ]
    by_send = view.Sites(sent, sites.index, unheld={}).callers_of(_key("fed"))
    assert by_send.calls == () and by_send.stops == ("request", "no-caller")


_DUNDER_SOURCE = """\
class Base:
    def __init__(self, x):
        self.x = x

    def __new__(cls, *args):
        return super().__new__(cls)

    def __setstate__(self, state):
        self.x = state

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)


class Sub(Base):
    pass


def make():
    b = Base(1)
    s = Sub(2)
    b.__setstate__(3)
    Base.__setattr__(b, "x", 4)
    Base.__new__(Base)
    return b, s


def plain():
    make()


class Held(Base):
    pass


class Solo:
    def __init__(self):
        self.y = 0


REGISTRY = {"held": Held}


def solo():
    return Solo()


def load(name, cname):
    mod = __import__(name)
    return getattr(mod, cname)()
"""


def test_a_dunder_s_callers_are_never_every_one(tmp_path):
    """R833 / R844: Python may call a dunder with no call written (a class value called, unpickling, an instance
    called, iterated, printed ...), by ways the sites do not all record, so its list stops with ``implicit:<name>`` --
    ``__init__`` and ``__new__`` included; its placed calls stay listed (a subclass's call at the inherited
    ``__init__`` too).  An ordinary def keeps its whole list."""
    sites = _sites_of(tmp_path, _DUNDER_SOURCE)
    init = sites.callers_of(_key("Base.__init__"))
    assert sorted(one.site.site.span.line for one in init.calls) == [20, 21]  # Base(1), and Sub(2) by C3
    # every __init__: a class read through strings may be any class; the stop lists the census's sites (R848 / R849)
    dynamic = [one for one in init.stops if one.startswith(view.INIT_DYNAMIC)]
    assert dynamic == [f"{view.INIT_DYNAMIC}: pkg/m.py:49, pkg/m.py:50"]
    # Held, a class handed on as a value, has no __init__: calling it runs Base's, resolved upward (R846)
    assert view.INIT_VALUE in init.stops and not init.complete
    solo = sites.callers_of(_key("Solo.__init__"))  # called, never handed on: the dynamic lookup only
    assert [one.site.site.span.line for one in solo.calls] == [45]
    assert dynamic[0] in solo.stops and view.INIT_VALUE not in solo.stops and not solo.complete
    for name in ("__new__", "__setstate__", "__setattr__"):
        got = sites.callers_of(_key(f"Base.{name}"))
        assert got.calls and f"implicit:{name}" in got.stops and not got.complete, name
    plain = sites.callers_of(_key("make"))
    assert [one.site.site.span.line for one in plain.calls] == [29] and plain.complete and plain.stops == ()



_PICKLE_SOURCE = """\
from outside import Remote


class Rejected(Exception):
    def __init__(self, why):
        Exception.__init__(self, why)


class Narrower(Rejected):
    pass


class Plain:
    def __init__(self, x):
        self.x = x


class FromOutside(Remote):
    def __init__(self):
        pass


class Typed(dict):
    def __init__(self):
        dict.__init__(self)


class FromSet(set):
    def __init__(self, items=()):
        set.__init__(self, items)


class FromZip(zip):
    def __init__(self, *its):
        pass


class Meta(type):
    def __init__(cls, *args):
        type.__init__(cls, *args)


def run():
    class Inner(ValueError):
        def __init__(self):
            ValueError.__init__(self)
    return Inner, Narrower("x"), Plain(1)
"""


def test_an_exception_s_init_runs_under_the_pickle_and_copy_protocol(tmp_path):
    """R861: unpickling, copy and multiprocessing rebuild an exception by calling its class
    (``BaseException.__reduce__``), so the ``__init__`` its construction resolves to gets
    ``implicit:__init__ via the pickle / copy protocol`` -- a subclass's inherited one, a nested class's, and a class
    whose base is read as no corpus class nor builtin (fail-closed); a plain class's and a builtin container's do
    not.  A corpus ``__reduce__`` gives every ``__init__`` the stop (the callable it returns is not read)."""
    sites = _sites_of(tmp_path / "a", _PICKLE_SOURCE)
    pickled = {name: view.INIT_PICKLE in sites.callers_of(_key(f"{name}.__init__")).stops
               for name in ("Rejected", "Plain", "FromOutside", "Typed")}  # fmt: skip
    assert pickled == {"Rejected": True, "Plain": False, "FromOutside": True, "Typed": False}
    assert view.INIT_PICKLE in sites.callers_of(_key("run.<locals>.Inner.__init__")).stops
    reduced = _PICKLE_SOURCE + "\n\nclass Own:\n    def __reduce__(self):\n        return (Plain, (1,))\n"
    every = _sites_of(tmp_path / "b", reduced)
    assert view.INIT_PICKLE in every.callers_of(_key("Plain.__init__")).stops


def test_a_builtin_base_off_the_probed_safe_list_gets_the_pickle_stop(tmp_path):
    """R946 / R947: copy and unpickle call the class for a set, frozenset, bytearray, zip, enumerate, filter or map
    subclass (their reducers return the class), so a builtin base off the probed safe list (view._PICKLE_SAFE) gets
    the stop, fail-closed; dict and type are on it (copyreg's __newobj__; a class is handed back by reference)."""
    sites = _sites_of(tmp_path / "a", _PICKLE_SOURCE)
    pickled = {name: view.INIT_PICKLE in sites.callers_of(_key(f"{name}.__init__")).stops
               for name in ("FromSet", "FromZip", "Typed", "Meta")}  # fmt: skip
    assert pickled == {"FromSet": True, "FromZip": True, "Typed": False, "Meta": False}


def test_a_reducer_assigned_or_registered_gives_every_init_the_pickle_stop(tmp_path):
    """R991: a reducer given by assignment (``__reduce__ = f``) or registered through ``copyreg.pickle`` hands back a
    callable the view does not read, as a defined ``__reduce__`` does, so every ``__init__`` gets the stop."""
    assigned = _PICKLE_SOURCE + "\n\ndef _rebuild():\n    return Plain(1)\n\n\nclass Own:\n    __reduce__ = _rebuild\n"
    every = _sites_of(tmp_path / "a", assigned)
    assert view.INIT_PICKLE in every.callers_of(_key("Plain.__init__")).stops
    registered = _PICKLE_SOURCE + "\n\nimport copyreg as cr\n\ncr.pickle(Plain, lambda o: (Plain, (1,)))\n"
    every = _sites_of(tmp_path / "b", registered)
    assert view.INIT_PICKLE in every.callers_of(_key("Plain.__init__")).stops
    plain = _sites_of(tmp_path / "c", _PICKLE_SOURCE)
    assert view.INIT_PICKLE not in plain.callers_of(_key("Plain.__init__")).stops


def test_a_picklers_reducer_hook_gives_every_init_the_pickle_stop(tmp_path):
    """R992 3 / R994: ``copyreg.dispatch_table`` or a Pickler's ``dispatch_table``, a Pickler subclass's
    ``reducer_override``, and a ``setattr`` of a reducer by a constant name each hand the pickler a callable the view
    does not read, so every ``__init__`` gets the stop."""
    hooked = {
        "table": "\n\nimport copyreg\n\ncopyreg.dispatch_table[Plain] = lambda o: (Plain, (1,))\n",
        "pickler": "\n\nimport io\nimport pickle\n\nwriter = pickle.Pickler(io.BytesIO())\n"
                   "writer.dispatch_table = {Plain: lambda o: (Plain, (1,))}\n",
        "override": "\n\nimport pickle\n\n\nclass Writer(pickle.Pickler):\n"
                    "    def reducer_override(self, obj):\n        return (Plain, (1,))\n",
        "setattr": "\n\n\nclass Own:\n    pass\n\n\nsetattr(Own, '__reduce__', lambda self: (Plain, (1,)))\n",
        "builtins": "\n\nimport builtins\n\n\nclass Own:\n    pass\n\n\n"
                    "builtins.setattr(Own, '__reduce__', lambda self: (Plain, (1,)))\n",
    }
    for name, tail in hooked.items():
        every = _sites_of(tmp_path / name, _PICKLE_SOURCE + tail)
        assert view.INIT_PICKLE in every.callers_of(_key("Plain.__init__")).stops, name


_SUBCLASS_SOURCE = """\
class Base:
    def __init__(self, v):
        self.v = v


class Sub(Base):
    pass


class Own(Base):
    def __init__(self, v):
        Base.__init__(self, v)


class Other:
    def __init__(self):
        self.v = 0


def make(Sub):
    return Sub(1)


def plain():
    return Base(2)
"""


def test_an_unplaced_call_by_a_subclass_name_stops_the_inherited_init(tmp_path):
    """Design d2 problem 1 / section 6: ``Sub(1)`` placed nowhere (in the pins: workflow_core's MsgProcAgent, a class
    from a constant import; here its outcome is set so) runs ``Base.__init__``, which Sub inherits, so Base.__init__'s
    list stops on it by Sub's name, and Own's (which defines its own) does not.  A call spelled ``__init__`` placed
    nowhere stops the ``__init__`` its receiver names, and every one where its receiver is no name (Q332 2)."""
    import dataclasses

    sites = _sites_of(tmp_path, _SUBCLASS_SOURCE)
    assert sites._construction_names(_key("Base.__init__")) == ["Base", "Sub"]
    assert sites._construction_names(_key("Own.__init__")) == ["Own"]

    def callee(site) -> str:
        held = site.callee or {}
        return held.get("id") or held.get("attr") or ""

    def unplace(name: str) -> None:
        one = next(site for site in sites.found if callee(site) == name)
        nowhere = dataclasses.replace(one.outcomes[0], targets=(), placing="name-not-function", open=None)
        sites.found[sites.found.index(one)] = dataclasses.replace(one, outcomes=(nowhere,))
        sites._by_name = None

    assert not any(stop.startswith("missed:") for stop in sites.callers_of(_key("Base.__init__")).stops)
    unplace("Sub")
    assert "missed:Sub" in sites.callers_of(_key("Base.__init__")).stops
    assert not any(stop.startswith("missed:") for stop in sites.callers_of(_key("Own.__init__")).stops)
    sites.found[:] = [one for one in sites.found if callee(one) != "Sub"]
    unplace("__init__")  # Own's ``Base.__init__(self, v)``
    assert "missed:__init__" in sites.callers_of(_key("Base.__init__")).stops
    assert not any(stop.startswith("missed:") for stop in sites.callers_of(_key("Other.__init__")).stops)
    spelled = next(one for one in sites.found if callee(one) == "__init__")
    unread = dict(spelled.callee or {}, value={"node": "Call"})  # as ``super().__init__(v)``
    sites.found[sites.found.index(spelled)] = dataclasses.replace(spelled, callee=unread)
    sites._by_name = None
    assert "missed:__init__" in sites.callers_of(_key("Other.__init__")).stops


_LIFT_SOURCE = """\
class A:
    def __init__(self, v):
        self.v = v


class B:
    def __init__(self, v):
        self.v = v


def make():
    return A(1), B(2)
"""


def test_the_lift_puts_the_stop_back_only_where_a_bound_class_resolves_and_names_its_premises(tmp_path):
    """Design d1 section 3 / d2 section 6: with no lift the stop is today's on every ``__init__``; with a site unbound
    the lift's whole stop stays on every one; with every site bound, only the ``__init__`` a bound class resolves to
    keeps a stop (naming the site and the premise), every other list is complete, and its premises are named."""
    sites = _sites_of(tmp_path, _LIFT_SOURCE)
    a, b = _key("A.__init__"), _key("B.__init__")
    today = sites.callers_of(b)
    assert not today.complete and today.stops[0].startswith(view.INIT_DYNAMIC) and today.premises == ()
    sites.lift = view.Lift(f"{view.INIT_DYNAMIC}: unbound pkg/m.py:9 (no row)", {}, ("loader-jedi",))
    assert sites.callers_of(b).stops == (f"{view.INIT_DYNAMIC}: unbound pkg/m.py:9 (no row)",)
    assert sites.callers_of(b).premises == ()
    put_back = f"{view.INIT_DYNAMIC}: pkg/m.py:9 (premise loader-jedi)"
    sites.lift = view.Lift("", {a: (put_back,)}, ("loader-jedi", "eval"))
    lifted_a, lifted_b = sites.callers_of(a), sites.callers_of(b)
    assert (lifted_a.complete, lifted_a.stops, lifted_a.premises) == (False, (put_back,), ())
    assert (lifted_b.complete, lifted_b.stops, lifted_b.premises) == (True, (), ("loader-jedi", "eval"))


_ROUTES_SOURCE = """\
def inner(x):
    return x

def middle(y):
    return inner(y)

def outer():
    return middle(3)

def other():
    return middle(4)

def rebinder(y):
    y = 2
    return inner(y)

def l1(v):
    return inner(v)

def l2(v):
    return l1(v)

def l3():
    return l2(5)

def ping(n):
    return pong(n)

def pong(n):
    return ping(n)
"""


def test_routes_go_outward_while_a_caller_hands_on_its_own_parameter(tmp_path):
    """The shared parts' 2.3 (x13_cx/p225/design.md): from each call into a def, outward through the callers of its
    function while that call hands the def one of the function's own parameters unchanged, up to the hop cap; a
    parameter bound again is no forward, and a forwarder no caller reaches ends its routes."""
    sites = _sites_of(tmp_path, _ROUTES_SOURCE)
    flow = view.FlowView(sites.index)

    def lines(found):
        return sorted(tuple(one.site.site.span.line for one in route.calls) for route in found)

    assert lines(view.routes(flow, sites, _key("inner"))) == [(5, 8), (5, 11), (15,), (18, 21, 24)]
    assert lines(view.routes(flow, sites, _key("inner"), hops=2)) == [(5, 8), (5, 11), (15,), (18, 21)]
    assert lines(view.routes(flow, sites, _key("inner"), hops=1)) == [(5,), (15,), (18,)]
    # Under the cap a route passes a function again, as today's routes keep such chains.
    assert lines(view.routes(flow, sites, _key("ping"))) == [(30, 27, 30, 27)]
    by_line = {one.site.site.span.line: one for one in sites.callers_of(_key("inner")).calls}
    assert view.forwards(flow, by_line[5], _key("inner")) and not view.forwards(flow, by_line[15], _key("inner"))
    assert view.rebinds(flow, _key("rebinder"), "y") and not view.rebinds(flow, _key("middle"), "y")


def test_a_subscripted_base_resolves_upward_by_its_name(tmp_path):
    """R884 4: a base read through a subscript (``Mixin[int]``) is read by its name, as every by-name resolver reads
    it (corpus.base_name): E is an exception with no __init__ of its own, so unpickling it runs Mixin's -- which gets
    the pickle / copy stop, though Mixin itself is no exception."""
    source = ("class Mixin:\n    def __init__(self):\n        pass\n\n\n"
              "class E(Mixin[int], Exception):\n    pass\n")  # fmt: skip
    sites = _sites_of(tmp_path, source)
    assert view.INIT_PICKLE in sites.callers_of(_key("Mixin.__init__")).stops


def test_a_call_that_cannot_hand_a_def_its_parameters_does_not_stop_its_callers(tmp_path):
    """``the_module.main(argv=..)`` is placed nowhere, and may run the main that takes ``argv``; one that takes nothing
    raises before its body runs.  A partial hands more than its call shows: the def read as a value stops the list by
    itself."""
    sites = _sites_of(
        tmp_path,
        """\
        import functools

        def launch(module, given):
            module.start(argv=given)
            module.stop(1, 2, 3)
            module.close(*given)

        class A:
            def start(self, argv):
                pass
            def stop(self, one):
                pass
            def close(self):
                pass

        class B:
            def start(self):
                pass

        def held(one, two, three, four):
            pass

        def bind(box):
            box.held = functools.partial(held, 1)
            box.held(2, 3)
        """,
    )

    def stops(name):
        return sites.callers_of(_key(name)).stops

    assert "missed:start" in stops("A.start") and "missed:close" in stops("A.close")
    assert [one for name in ("B.start", "A.stop") for one in stops(name) if one.startswith("missed:")] == []
    assert "site:handed" in stops("held") and not sites.callers_of(_key("held")).complete


_BESIDE = """\
import unknown_library
from typing import Any


class Api:
    def __init__(self, url: str) -> None:
        self.url = url

    def get_metadata(self, scope: str) -> Any:
        client = unknown_library.Client()
        return client.get_metadata(scope)

    def get(self, name: str) -> Any:
        return self.get_metadata(name)

    def alone(self) -> Any:
        return self.get("a")


def reads(held: dict[str, str]) -> Any:
    client = unknown_library.Client()
    client.get_metadata("a", deep=True)
    client.alone(1, 2)
    held.get("a")
    return unknown_library.Api("a")


def reads_whole() -> Any:
    client = unknown_library.Client()
    return client.get_metadata("a")
"""


def test_a_caller_list_names_the_rules_that_close_a_call_of_its_name_elsewhere(tmp_path: Path) -> None:
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")

    def sites_of(source: str) -> tuple[list[CallSite], Any]:
        (root / "m.py").write_text(source)
        calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
        return Builder(calls, calls.index).build(), calls.index

    def closed_by(source: str, qualname: str) -> tuple[str, ...]:
        built, index = sites_of(source)
        found = view.Sites(built, index, unheld={}).callers_of(_key(qualname))
        assert found.complete == (qualname != "Api.__init__"), found.stops
        return found.closed_by

    assert closed_by(_BESIDE, "Api.get_metadata") == ("outside_returns_outside",)
    assert closed_by(_BESIDE, "Api.get") == ("outside_calls_back_only_handed",)
    # a constructor's by its class's name
    assert closed_by(_BESIDE, "Api.__init__") == ("outside_calls_back_only_handed",)
    # a call that hands what the def does not take is no caller by any rule
    assert closed_by(_BESIDE + "\n\nApi('a').alone()\n", "Api.alone") == ()
    # nor is one inside the def itself, nor one placed at it
    without = _BESIDE[: _BESIDE.index("def reads_whole")]
    assert closed_by(without, "Api.get_metadata") == ()

    # a call placed at the def, with a second way that a rule closes, is in the list: the rule keeps nothing out of it
    built, index = sites_of(_BESIDE)
    key, line = _key("Api.get_metadata"), _BESIDE.splitlines().index('    return client.get_metadata("a")') + 1
    [at] = [n for n, one in enumerate(built) if one.site.span.line == line and (one.callee or {}).get("attr")]
    outside = built[at].outcomes[0]
    [placed] = [outcome for one in built for outcome in one.outcomes if key in [two.def_ for two in outcome.targets]]
    other = replace(outside, closed=Closed("assumption", "no_runtime_methods", "name:get_metadata"))
    both = ("no_runtime_methods", "outside_returns_outside")
    for outcomes, rules in (((placed, outside), ()), ((outside, other), both)):
        built[at] = replace(built[at], outcomes=outcomes)
        assert view.Sites(built, index, unheld={}).callers_of(key).closed_by == rules
