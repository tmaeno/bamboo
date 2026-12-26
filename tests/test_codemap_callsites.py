"""The sites of ``bamboo.codemap.core.callsites`` read from the source: each with its key and the scope Python runs it
in (spec v0.8 2.1; design p216 5.1)."""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core.callsites import (
    Builder,
    Outcome,
    Target,
    defined_methods,
    sites,
)
from bamboo.codemap.core.corpus import read_modules
from bamboo.codemap.core.keys import (
    ClassBody,
    DefKey,
    Module,
    ModuleBody,
    OutsideType,
    Span,
)
from tests.codemap_roots import FIXTURE, fixture_roots, write_pin_pyproject

CORPUS = FIXTURE  # the fixture's "pkg" names its corpus (tests/codemap_roots.py)
M = Module(CORPUS, "pkg/m.py")


def _read(source: str, module: Module = M):
    text = textwrap.dedent(source)
    index = read_modules([(module, text.encode())])
    return text, sites(index, module, defined_methods(index))


def _at(found, text: str, line_text: str, kind: str):
    """The sites of *kind* on the line holding *line_text*."""
    lines = [n for n, one in enumerate(text.splitlines(), start=1) if line_text in one]
    assert len(lines) == 1, (line_text, lines)
    return [site for site in found if site.key.kind == kind and site.key.span.line == lines[0]]


def _scope_of(found, text: str, line_text: str, kind: str = "call"):
    at = _at(found, text, line_text, kind)
    assert len(at) == 1, (line_text, kind, at)
    return at[0].scope


def _d(name: str, ordinal: int = 0) -> DefKey:
    return DefKey(M, name, ordinal)


def test_module_class_and_function_bodies_are_scopes():
    text, found = _read(
        """\
        setup()

        class C:
            built = make()

            def m(self):
                self.go()

        def f():
            run()
        """
    )
    assert _scope_of(found, text, "setup()") == ModuleBody(M)
    assert _scope_of(found, text, "built = make()") == ClassBody(_d("C"))
    assert _scope_of(found, text, "self.go()") == _d("C.m")
    assert _scope_of(found, text, "run()") == _d("f")


def test_a_def_s_header_runs_in_the_scope_around_it():
    text, found = _read(
        """\
        def outer():
            @deco(1)
            def inner(x=default(), *, y=other()) -> ret():
                pass

        class C(base(), metaclass=meta()):
            @staticmethod
            def m(z: hint()):
                pass
        """
    )
    for line_text in ("@deco(1)", "def inner(x=default()"):
        for one in _at(found, text, line_text, "call"):
            assert one.scope == _d("outer"), line_text
    decorate = _at(found, text, "@deco(1)", "decorate")
    assert [one.scope for one in decorate] == [_d("outer")]
    assert decorate[0].key.span == _at(found, text, "@deco(1)", "call")[0].key.span  # one Span, two kinds
    assert {one.scope for one in _at(found, text, "class C(base()", "call")} == {ModuleBody(M)}
    assert [one.scope for one in _at(found, text, "@staticmethod", "decorate")] == [ClassBody(_d("C"))]
    assert _scope_of(found, text, "def m(z: hint())") == ClassBody(_d("C"))


def test_annotations_run_only_where_python_evaluates_them():
    plain = """\
        def f(x: hint()) -> ret():
            local: inner() = 1

        top: modhint() = 2
        """
    text, found = _read(plain)
    assert _at(found, text, "def f(x: hint())", "call")  # parameter and return annotations: evaluated
    assert not _at(found, text, "local: inner() = 1", "call")  # a local variable's: never
    assert _at(found, text, "top: modhint() = 2", "call")
    text, found = _read("from __future__ import annotations\n" + textwrap.dedent(plain))
    assert not any(site.key.kind == "call" for site in found)


def test_a_lambda_is_a_scope_and_its_defaults_are_not():
    text, found = _read(
        """\
        def f():
            g = lambda x=start(): work(x)
        """
    )
    calls = {site.node.func.id: site.scope for site in _at(found, text, "lambda x=start()", "call")}
    assert calls == {"start": _d("f"), "work": _d("f.<locals>.<lambda>")}


def test_comprehensions_are_their_enclosing_scope_s():
    text, found = _read(
        """\
        class C:
            names = [label(one) for one in items()]

        def f():
            return {key(one): one for one in rows()}
        """
    )
    assert {site.scope for site in _at(found, text, "names = [label(one)", "call")} == {ClassBody(_d("C"))}
    assert {site.scope for site in _at(found, text, "return {key(one)", "call")} == {_d("f")}


def test_handed_values():
    text, found = _read(
        """\
        def f(self):
            Thread(target=self.run, args=(job,)).start()
            pool.map(work, [first, second], *more, key=lambda x: x)
            print(1, "a", g())
        """
    )
    handed = {
        type(site.node).__name__ + ":" + getattr(site.node, "id", getattr(site.node, "attr", "")): site
        for site in found
        if site.key.kind == "handed"
    }
    assert set(handed) == {
        "Attribute:run", "Name:job", "Name:work", "Name:first", "Name:second", "Name:more", "Lambda:",
    }  # fmt: skip
    assert handed["Attribute:run"].receiving.func.id == "Thread"
    assert all(site.scope == _d("f") for site in handed.values())


def test_attribute_stores():
    text, found = _read(
        """\
        def f(self, job, a, b, t):
            self.status = "done"
            job.count += 1
            a.x, b.y = t
            setattr(job, "state", "closed")
        """
    )
    status = _at(found, text, 'self.status = "done"', "setattr")
    assert len(status) == 1 and status[0].arguments[0].value == "status" and status[0].arguments[1].value == "done"
    assert len(_at(found, text, "job.count += 1", "setattr")) == 1
    unpacked = _at(found, text, "a.x, b.y = t", "setattr")
    assert sorted(one.arguments[0].value for one in unpacked) == ["x", "y"]
    assert all(one.arguments[1] is None for one in unpacked)  # an unpacking gives no target its own value
    named = _at(found, text, 'setattr(job, "state", "closed")', "setattr")
    assert len(named) == 1 and named[0].key.span == _at(found, text, "setattr(job", "call")[0].key.span


def test_operators_and_withs_count_where_a_corpus_class_defines_the_dunder():
    text, found = _read(
        """\
        class Share:
            def __mul__(self, other):
                return self

            def __rmul__(self, other):
                return self

            def __enter__(self):
                return self

        def f(share, n, m):
            share * 2
            share *= n
            n + m
            with share, open("x") as handle:
                pass
        """
    )
    assert sorted(site.key.kind for site in _at(found, text, "share * 2", "operator:__mul__")) == ["operator:__mul__"]
    assert len(_at(found, text, "share * 2", "operator:__rmul__")) == 1
    line = _at(found, text, "share *= n", "operator:__mul__")[0].key.span.line
    augmented = sorted(site.key.kind for site in found if site.key.span.line == line)
    assert augmented == ["operator:__mul__", "operator:__rmul__"]  # no __imul__ defined: the forward one runs
    assert not [site for site in found if site.key.kind.startswith("operator:__add")]  # no corpus class defines it
    withs = _at(found, text, "with share, open", "enter")
    assert len(withs) == 2 and not _at(found, text, "with share, open", "exit")  # __exit__ defined by none


def test_every_site_key_is_unique_and_sorted():
    text, found = _read(
        """\
        @deco(1)
        def f(self):
            g(h(1), self.x)(lambda: k())
            self.a = b = c()
        """
    )
    keys = [site.key for site in found]
    assert len(keys) == len(set(keys))
    order = [(k.span.line, k.span.col, k.span.end_line, k.span.end_col, k.kind) for k in keys]
    assert order == sorted(order)


# --- outcomes on today's resolver (part 2) ---------------------------------------------------------------------

PACKAGE = "pkg"

_THREADS = {
    "threads": (
        "import threading\n\n"
        "class WorkerThread(threading.Thread):\n"
        "    def runImpl(self):\n"
        "        raise NotImplementedError\n\n"
        "    def run(self):\n"
        "        self.runImpl()\n"
    ),
    "gen": (
        "from pkg.threads import WorkerThread\n\n"
        "class JobGeneratorThread(WorkerThread):\n"
        "    def runImpl(self):\n"
        "        return 'gen'\n\n"
        "def generate():\n"
        "    thr = JobGeneratorThread()\n"
        "    thr.start()\n"
    ),
}


def _built(tmp_path: Path, **files: str):
    root = tmp_path / PACKAGE
    root.mkdir(parents=True, exist_ok=True)
    (root / "__init__.py").write_text("")
    for name, text in files.items():
        (root / f"{name}.py").write_text(textwrap.dedent(text))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    builder = Builder(calls, calls.index)
    return builder, builder.build()


def _key(file: str, qualname: str, ordinal: int = 0) -> DefKey:
    return DefKey(Module(CORPUS, f"{PACKAGE}/{file}.py"), qualname, ordinal)


def _sites_in(found, file: str, line: int, kind: str = "call"):
    path = f"{PACKAGE}/{file}.py"
    return [
        one for one in found if (one.site.span.module.path, one.site.span.line, one.site.kind) == (path, line, kind)
    ]


def test_a_thread_start_and_self_calls_grouped_by_class(tmp_path):
    _builder, found = _built(tmp_path, **_THREADS)
    (start,) = _sites_in(found, "gen", 9)
    (outcome,) = start.outcomes
    started = Target(
        _key("threads", "WorkerThread.run"), (_key("gen", "JobGeneratorThread"),), "thread", "python:override-inherited"
    )
    assert outcome.targets == (started,)
    (inside,) = _sites_in(found, "threads", 8)
    assert inside.scope == _key("threads", "WorkerThread.run")
    by_class = {one.for_classes: one.targets for one in inside.outcomes}
    assert by_class[(_key("gen", "JobGeneratorThread"),)] == (
        Target(_key("gen", "JobGeneratorThread.runImpl"), (_key("gen", "JobGeneratorThread"),)),
    )
    assert (_key("threads", "WorkerThread"),) in by_class


def test_handed_values_setattr_operators_and_module_bodies(tmp_path):
    _builder, found = _built(
        tmp_path,
        m="""\
        import threading

        class Job:
            def __setattr__(self, name, value):
                object.__setattr__(self, name, value)

            def __mul__(self, other):
                return self

        def work():
            pass

        def go(job: Job):
            threading.Thread(target=work).start()
            job.status = "done"
            job * 2

        go(Job())
        """,
    )
    (handed,) = _sites_in(found, "m", 14, "handed")
    assert [t.def_ for o in handed.outcomes for t in o.targets] == [_key("m", "work")]
    (stored,) = _sites_in(found, "m", 15, "setattr")
    assert [t.def_ for o in stored.outcomes for t in o.targets] == [_key("m", "Job.__setattr__")]
    (operated,) = _sites_in(found, "m", 16, "operator:__mul__")
    assert [t.def_ for o in operated.outcomes for t in o.targets] == [_key("m", "Job.__mul__")]
    top = {one.site.span.col: one for one in _sites_in(found, "m", 18)}
    assert all(one.scope == ModuleBody(Module(CORPUS, f"{PACKAGE}/m.py")) for one in top.values())
    assert [t.def_ for o in top[0].outcomes for t in o.targets] == [_key("m", "go")]


def test_decorators_and_reasons(tmp_path):
    _builder, found = _built(
        tmp_path,
        m="""\
        def deco(f):
            return f

        def factory(n):
            return deco

        @deco
        @factory(1)
        def g():
            pass
        """,
    )
    (plain,) = _sites_in(found, "m", 7, "decorate")
    assert [t.def_ for o in plain.outcomes for t in o.targets] == [_key("m", "deco")]
    (made,) = _sites_in(found, "m", 8, "decorate")
    assert made.outcomes == (Outcome(placing="dynamic", open="dynamic"),)  # the value factory(1) returns is called
    (call,) = _sites_in(found, "m", 8, "call")
    assert [t.def_ for o in call.outcomes for t in o.targets] == [_key("m", "factory")]
    assert call.scope == ModuleBody(Module(CORPUS, f"{PACKAGE}/m.py"))


def test_a_failure_is_the_site_s_raised_outcome(tmp_path, monkeypatch):
    builder_files = {"m": "def f():\n    g()\n\ndef g():\n    pass\n"}
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(builder_files["m"])
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))

    def broken(*args, **kwargs):
        raise KeyError("x")

    monkeypatch.setattr(calls, "callees", broken)
    found = Builder(calls, calls.index).build()
    (site,) = _sites_in(found, "m", 2)
    assert site.outcomes == (Outcome(raised="KeyError"),)


# --- closing rules (part 3) ----------------------------------------------------------------------------------------


def _closed(site):
    (outcome,) = site.outcomes
    return (outcome.closed.by, outcome.closed.name, outcome.closed.rule) if outcome.closed else ("open", outcome.open)


def test_closing_rules_name_each_close(tmp_path):
    _builder, found = _built(
        tmp_path,
        m="""        import json
        import threading

        class Plain:
            pass

        class Worker(threading.Thread):
            pass

        class Holder:
            @property
            def value(self):
                return 1

            @value.setter
            def value(self, new):
                pass

        def f(cb, items):
            json.dumps(items)
            len(items)
            ValueError("x")
            eval("1")
            cb()
            Plain()
            Worker()
        """,
    )
    at = {line: _sites_in(found, "m", line) for line in range(20, 27)}
    assert _closed(at[20][0]) == ("assumption", "outside_calls_back_only_handed", "python:outside-receiver")
    assert _closed(at[21][0]) == ("premise", "builtin_runs_no_corpus_code", "python:no-corpus-dunder")  # step 6a
    assert _closed(at[22][0]) == ("premise", "builtin_runs_no_corpus_code", "python:builtin-runs-no-corpus-code")
    assert _closed(at[23][0]) == ("open", "dynamic")
    assert _closed(at[24][0]) == ("open", "local-called")
    assert _closed(at[25][0]) == ("premise", "object_init_runs_nothing", "python:object-init")
    assert _closed(at[26][0]) == ("assumption", "outside_calls_back_only_handed", "python:outside-init")
    builtin = ("premise", "builtin_runs_no_corpus_code", "python:builtin-runs-no-corpus-code")
    assert _closed(_sites_in(found, "m", 11, "decorate")[0]) == builtin  # @property
    assert _closed(_sites_in(found, "m", 15, "decorate")[0]) == builtin  # @value.setter


def test_database_leaves_close_with_panda_s_rules(tmp_path):
    from bamboo.codemap.panda import closing as panda_closing

    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text("def f(cur, proxy):\n    cur.execute('x')\n    proxy.run('y')\n")
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))

    def leaves(file, func, call, placed):
        if call.func.attr == "execute":
            return "database", panda_closing.DRIVER_TALKS_ONLY_TO_DB
        return "hole", "the statement is not read"

    found = Builder(calls, calls.index, leaves, panda_closing.database_rule).build()
    assert _closed(_sites_in(found, "m", 2)[0]) == ("assumption", "driver_talks_only_to_db", "name:cur")
    assert _closed(_sites_in(found, "m", 3)[0]) == ("open", "statement-not-read")


def test_step6a_a_driver_wrapper_built_is_named_by_the_class_it_builds(tmp_path):
    """tmaeno 2026-12-07 Q4 (D4's "read at the build"): ``WrappedCursor(self.conn)`` has no receiver; the driver rule
    names it by the class the call builds (mypy's callee), as before 6a -- not open (OraDBProxy.py:151 / 164 / 175 on
    pin s, ``database-unnamed-open`` 3 at rb6as)."""
    from bamboo.codemap.panda import closing as panda_closing

    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(
        "class WrappedCursor:\n    def __init__(self, conn):\n        self.conn = conn\n\n"
        "def f(conn):\n    return WrappedCursor(conn)\n"
    )
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))

    def leaves(file, func, call, placed):
        if isinstance(call.func, ast.Name) and call.func.id == "WrappedCursor":
            return "database", panda_closing.DRIVER_TALKS_ONLY_TO_DB
        return None

    found = Builder(calls, calls.index, leaves, panda_closing.database_rule).build()
    assert _closed(_sites_in(found, "m", 6)[0]) == (
        "assumption", "driver_talks_only_to_db", "class-declared:WrappedCursor"
    )


def test_a_reason_off_the_list_is_refused():
    import pytest

    with pytest.raises(ValueError, match="not an open reason"):
        Outcome(open="somewhere else")
    with pytest.raises(ValueError, match="not a placing code"):
        Outcome(placing="elsewhere")


# --- handed modes (part 4) -----------------------------------------------------------------------------------------


def _ways(found, line: int):
    (site,) = _sites_in(found, "m", line, "handed")
    return [(t.def_.qualname, t.mode, t.rule, o.open) for o in site.outcomes for t in o.targets]


def test_handed_modes_from_the_callee(tmp_path):
    _builder, found = _built(
        tmp_path,
        m="""\
        import atexit
        import somelib
        import threading

        def work():
            pass

        def calls_it(cb):
            cb()

        def keeps_it(self, cb):
            self.cb = cb

        def starts_it(cb):
            threading.Thread(target=cb).start()

        def ignores_it(cb):
            pass

        def go(xs):
            threading.Thread(target=work).start()
            sorted(xs, key=work)
            atexit.register(work)
            somelib.run(work)
            calls_it(work)
            keeps_it(None, work)
            starts_it(work)
            ignores_it(work)
            threading.Thread(target=lambda: work()).start()
        """,
    )
    # A launch (spec v0.23, 2.2): the starter's mode and python:launched, not the table's rule-less thread.
    assert _ways(found, 21) == [("work", "thread", "python:launched", None)]
    assert _ways(found, 22) == [("work", "inline", None, None)]
    assert _ways(found, 23) == [("work", "callback", None, None)]
    assert _ways(found, 24) == [("work", "callback", "assume:outside-handed-callback", None)]
    assert _ways(found, 25) == [("work", "inline", None, None)]
    assert _ways(found, 26) == [("work", "callback", "assume:stored-callable-called-later", None)]
    assert _ways(found, 27) == [("work", "thread", None, None)]
    assert _ways(found, 28) == [("work", "unread", None, "handed-mode-unread")]
    assert _ways(found, 29) == [("go.<locals>.<lambda>", "thread", None, None)]


def test_a_send_names_the_handler_of_its_route(tmp_path):
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    source = "import requests\n\ndef kill(ids):\n    requests.post('x/job/kill', ids)\n\ndef handler(ids):\n    pass\n"
    (root / "m.py").write_text(source)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    tree = calls.types.tree(f"{PACKAGE}/m.py")
    send = tree.body[1].body[0].value
    sends = [(f"{PACKAGE}/m.py", send, tree.body[2], "v1 job/submit")]
    found = Builder(calls, calls.index, sends=sends).build()
    (site,) = _sites_in(found, "m", 4)
    (outcome,) = site.outcomes
    assert Target(_key("m", "handler"), (), "request", "panda:sent") in outcome.targets
    assert outcome.closed is not None  # requests.post itself: outside, closed as before


# --- the dump beside the reach record (part 6) ---------------------------------------------------------------------


def _plugin_run(tmp_path):
    from bamboo.codemap.panda.plugin import PandaCodeMapPlugin

    sources = {
        "pandaserver/__init__.py": "",
        "pandaserver/jobs.py": (
            "import threading\n\n"
            "def work():\n    pass\n\n"
            "def start():\n    threading.Thread(target=work).start()\n    len([1])\n\n"
            "class Table:\n    names = [str(one) for one in range(3)]\n\n"
            "threading.Thread(target=work)\n"
        ),
    }
    for rel, text in sources.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    plugin = PandaCodeMapPlugin()
    write_pin_pyproject(tmp_path)  # the build checks its distribution table against the pin
    plugin.prepare(tmp_path, older_records=True)
    return plugin.run()


def test_the_dump_holds_the_call_sites_and_the_rows_lose_their_call_parts(tmp_path):
    # Step 5 (x13_cx/p219): call_sites and defs are ordinary dump parts; a row keeps no calls, holes or settles, and
    # the build's call stops are no dump part; the readers read them through core.view.
    import json

    from bamboo.codemap.core import reach, store, view
    from bamboo.codemap.core.models import MapFragment

    built = _plugin_run(tmp_path)
    assert built.call_sites and built.defs and built.reach_graph
    dumped = store.factored_json(built)
    raw = json.loads(dumped)
    held = raw.get("fragment", raw) if '"dump_format"' not in dumped else None
    sites = held["call_sites"] if held is not None else built.call_sites
    handed = [one for one in sites if one["site"]["kind"] == "handed"]
    assert handed and handed[0]["outcomes"][0]["targets"][0]["mode"] == "thread"
    assert MapFragment.model_validate_json(dumped).call_sites == built.call_sites
    for part in ("call_stops", "open_calls", "calls_considered"):
        assert f'"{part}"' not in dumped
    row = next(one for one in built.reach_graph if one.owner == "pandaserver/jobs.py::start")
    assert not {"calls", "holes", "settled"} & set(type(row).model_fields)
    edges = view.edges_of(row)
    assert ("pandaserver/jobs.py::work", "handed", True) in {(one.to, one.how, one.thread) for one in edges}
    assert reach.ReachGraph(built.reach_graph).closure(["pandaserver/jobs.py::start"])


def test_placed_nowhere_is_a_raised_defect(tmp_path, monkeypatch):
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text("def f():\n    g()\n")
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    monkeypatch.setattr(calls, "callees", lambda *args, **kwargs: calls_mod.Placed((), ""))
    builder = Builder(calls, calls.index)
    (site,) = _sites_in(builder.build(), "m", 2)
    assert site.outcomes == (Outcome(raised="PlacedNowhere"),)
    assert builder.report["placed-nowhere"] == 1


def test_classes_built_with_no_corpus_init_and_outside_decorator_factories(tmp_path):
    _builder, found = _built(
        tmp_path,
        m="""\
        import functools
        from dataclasses import dataclass, field

        def make():
            return []

        def mark(cls):
            return cls

        class Desc:
            def __set__(self, obj, value):
                pass

        class Base:
            def __setattr__(self, name, value):
                object.__setattr__(self, name, value)

        @dataclass(frozen=True)
        class Clean:
            x: int = 0

        @dataclass
        class Posted:
            def __post_init__(self):
                pass

        @dataclass
        class Made:
            items: list = field(default_factory=make)

        @dataclass
        class Set(Base):
            x: int = 0

        @dataclass(frozen=True)
        class FrozenSet(Base):
            x: int = 0

        @dataclass
        class Described:
            col: int = Desc()

        class Plain:
            pass

        @mark
        class Marked:
            pass

        def deco(f):
            @functools.wraps(f)
            def wrapper():
                return f()
            return wrapper

        def go():
            Clean()
            Posted()
            Made()
            Set()
            FrozenSet()
            Described()
            Plain()
            Marked()
        """,
    )
    premise = ("premise", "dataclass_init_runs_no_corpus_code", "python:dataclass-init")
    assert _closed(_sites_in(found, "m", 57)[0]) == premise  # Clean()
    assert _closed(_sites_in(found, "m", 58)[0]) == ("open", "no-init-in-corpus")  # Posted(): __post_init__
    assert _closed(_sites_in(found, "m", 59)[0]) == ("open", "no-init-in-corpus")  # Made(): a corpus factory
    assert _closed(_sites_in(found, "m", 60)[0]) == ("open", "no-init-in-corpus")  # Set(): a corpus __setattr__
    assert _closed(_sites_in(found, "m", 61)[0]) == premise  # FrozenSet(): frozen, object.__setattr__
    assert _closed(_sites_in(found, "m", 62)[0]) == ("open", "no-init-in-corpus")  # Described(): a descriptor
    assert _closed(_sites_in(found, "m", 63)[0]) == ("premise", "object_init_runs_nothing", "python:object-init")
    outside = ("assumption", "outside_calls_back_only_handed", "python:outside-init")
    assert _closed(_sites_in(found, "m", 64)[0]) == outside  # Marked(): a decorator of its own
    value = ("assumption", "outside_returns_outside", "python:outside-value")
    assert _closed(_sites_in(found, "m", 18, "decorate")[0]) == value  # @dataclass(frozen=True)
    assert _closed(_sites_in(found, "m", 51, "decorate")[0]) == value  # @functools.wraps(f)


def test_a_dataclass_s_inherited_fields_count(tmp_path):
    # dataclasses.fields(cls) holds a base's fields too: the child's generated __init__ runs their default_factory and
    # a descriptor's __set__ (spec v0.13 2.4, AB1).
    _builder, found = _built(
        tmp_path,
        m="""\
        from dataclasses import dataclass, field

        def make():
            return []

        class Desc:
            def __set__(self, obj, value):
                pass

        @dataclass
        class WithFactory:
            items: list = field(default_factory=make)

        @dataclass
        class ChildOfFactory(WithFactory):
            y: int = 0

        @dataclass
        class WithDescriptor:
            col: int = Desc()

        @dataclass
        class ChildOfDescriptor(WithDescriptor):
            y: int = 0

        def go():
            ChildOfFactory()
            ChildOfDescriptor()
        """,
    )
    assert _closed(_sites_in(found, "m", 27)[0]) == ("open", "no-init-in-corpus")
    assert _closed(_sites_in(found, "m", 28)[0]) == ("open", "no-init-in-corpus")


_FIELDS = """\
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import partial
from typing import ClassVar

def make():
    return []

class Desc:
    def __set__(self, obj, value):
        pass

SOME = 3

class PlainWithDescriptor:
    col: int = Desc()

@dataclass
class WithFactory:
    items: list = field(default_factory=make)

@dataclass
class DescribedByField:
    col: int = field(default=Desc())

@dataclass
class ByName:
    x: int = SOME

@dataclass
class Partial:
    items: list = field(default_factory=partial(make))

@dataclass
class OutsideFactory:
    held: dict = field(default_factory=OrderedDict)

@dataclass
class Literals:
    x: int = -1
    y: tuple = (1, 2)

@dataclass
class OverPlain(PlainWithDescriptor):
    y: int = 0

@dataclass
class Replaced(WithFactory):
    items: list = field(default_factory=list)

@dataclass
class Registry:
    reg: ClassVar[Desc] = Desc()

def go():
    DescribedByField()
    ByName()
    Partial()
    OutsideFactory()
    Literals()
    OverPlain()
    Replaced()
    Registry()
"""


def _line(text: str, needle: str) -> int:
    (found,) = [number for number, line in enumerate(text.splitlines(), 1) if line.strip() == needle]
    return found


def test_a_dataclass_s_fields_are_read_as_dataclasses_fields_reads_them(tmp_path):
    # Spec v0.13 2.4 and AB1: the fields are the annotated names of the class and its dataclass bases, not ClassVar,
    # a class's replacing its base's; a default or a factory the source cannot show safe fails the premise.
    _builder, found = _built(tmp_path, m=_FIELDS)
    premise = ("premise", "dataclass_init_runs_no_corpus_code", "python:dataclass-init")
    held = ("open", "no-init-in-corpus")
    expected = {
        "DescribedByField()": held,  # field(default=<a corpus data descriptor>)
        "ByName()": held,  # a default by a name: its value is not read
        "Partial()": held,  # a factory that is not a name
        "OutsideFactory()": premise,  # a factory from outside: T12 fails only a corpus callable
        "Literals()": premise,
        "OverPlain()": premise,  # a base that is no dataclass gives no field
        "Replaced()": premise,  # the class's field replaces its base's
        "Registry()": premise,  # a ClassVar is no field
    }
    got = {call: _closed(_sites_in(found, "m", _line(_FIELDS, call))[0]) for call in expected}
    assert got == expected


_CONSTRUCTS = """\
import threading

class Meta(type):
    def __call__(cls, *args, **kwargs):
        return super().__call__(*args, **kwargs)

class WithNew:
    def __new__(cls):
        return object.__new__(cls)

class ChildOfNew(WithNew):
    pass

class Metaed(metaclass=Meta):
    pass

class OutsideWithNew(threading.Thread):
    def __new__(cls):
        return object.__new__(cls)

class Plain:
    pass

def make_meta():
    return type

Made = make_meta()

class ByMadeMeta(metaclass=Made):
    pass

def go():
    WithNew()
    ChildOfNew()
    Metaed()
    OutsideWithNew()
    Plain()
    ByMadeMeta()
"""


def test_a_class_built_through_a_corpus_new_or_metaclass_runs_them_and_no_init_rule_closes_it(tmp_path):
    # tmaeno, 2026-12-06: object-init, dataclass-init and outside-init do not close a class whose construction runs a
    # corpus __new__ or a corpus metaclass's __call__; step 6a names those as targets (p216 4.4), and a metaclass the
    # source cannot name keeps the outcome open.
    builder, found = _built(tmp_path, m=_CONSTRUCTS)

    def reached(call: str) -> list[DefKey]:
        (site,) = _sites_in(found, "m", _line(_CONSTRUCTS, call))
        return [target.def_ for outcome in site.outcomes for target in outcome.targets]

    assert reached("WithNew()") == reached("ChildOfNew()") == [_key("m", "WithNew.__new__")]
    assert reached("Metaed()") == [_key("m", "Meta.__call__")]
    assert reached("OutsideWithNew()") == [_key("m", "OutsideWithNew.__new__")]
    got = {call: _closed(_sites_in(found, "m", _line(_CONSTRUCTS, call))[0]) for call in ("Plain()", "ByMadeMeta()")}
    assert got == {
        "Plain()": ("premise", "object_init_runs_nothing", "python:object-init"),
        "ByMadeMeta()": ("open", "no-init-in-corpus"),
    }
    assert builder.report["construct-through-corpus-open"] == 1


_MODULE_TOP = """\
import json

class SiteSpec:
    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)

class Mapper:
    def run(self):
        pass

class Size:
    def __rmul__(self, other):
        return self

DEFAULT_SITE = SiteSpec()
DEFAULT_SITE.sitename = "x"
LIMIT = 10 * Size()
mapper = Mapper()
mapper.run()
with open("f") as f:
    data = json.load(f)

class Holder:
    made = Mapper()
    made.run()
    mapper.run()
"""


def test_a_module_top_and_a_class_body_are_read_as_the_resolver_reads_a_module(tmp_path):
    # pin s's module and class bodies raised AttributeError / TypeError where the builder handed the resolver None for
    # the function; the resolver reads a module's own body with its ast.Module (Types._of_name).
    _builder, found = _built(tmp_path, m=_MODULE_TOP)
    raised = [(one.site.span.line, one.site.kind) for one in found for outcome in one.outcomes if outcome.raised]
    assert raised == []
    run = Target(_key("m", "Mapper.run"), (_key("m", "Mapper"),), "inline")
    for line in [number for number, text in enumerate(_MODULE_TOP.splitlines(), 1) if text.strip() == "mapper.run()"]:
        (site,) = _sites_in(found, "m", line)  # at the module's top and in the class body: the module's name
        assert [outcome.targets for outcome in site.outcomes] == [(run,)]
    # A class body's own names are read as the class body binds them (step 6a; mypy): test_step6_a_class_body_...
    (stored,) = _sites_in(found, "m", _line(_MODULE_TOP, 'DEFAULT_SITE.sitename = "x"'), "setattr")
    assert [target.def_ for outcome in stored.outcomes for target in outcome.targets] == [
        _key("m", "SiteSpec.__setattr__")
    ]


_DEFERRED = """\
class Runner:
    def run_sql(self, sql):
        pass

def bulk(cur, sqls):
    cur.run_sql(sqls["job"])
    cur.run_sql(sqls["file"])
"""


def test_a_runner_the_layer_above_reads_late_is_closed_by_its_rule(tmp_path):
    # objects.attach closes a runner running what its function's callees put (runner_runs_callees_sql) once every
    # function's records are; the builder takes those (file, line) from the plugin (design 5.2's callees row).
    from bamboo.codemap.core import reach
    from bamboo.codemap.panda import closing as panda_closing

    root = tmp_path / PACKAGE
    root.mkdir(parents=True, exist_ok=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(_DEFERRED)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))

    def leaves(file, func, call, placed):
        named = getattr(call.func, "attr", None) == "run_sql"
        return ("hole", f"{reach.HOLE_STATEMENT_NOT_READ}: unread") if named else None

    first, second = _line(_DEFERRED, 'cur.run_sql(sqls["job"])'), _line(_DEFERRED, 'cur.run_sql(sqls["file"])')
    late = {(f"{PACKAGE}/m.py", first): panda_closing.RUNNER_RUNS_CALLEES_SQL}
    found = Builder(calls, calls.index, leaves, panda_closing.database_rule, (), late).build()
    callees = ("assumption", "runner_runs_callees_sql", "panda:sql-runner:run_sql")
    assert _closed(_sites_in(found, "m", first)[0]) == callees
    assert _closed(_sites_in(found, "m", second)[0]) == ("open", "statement-not-read")


# --- carried to step 6 (tmaeno, 2026-12-06) and passed at step 6a: each was a strict xfail until then ---------------


def _chain(deep: bool) -> str:
    lines = ["import json", "", "def go():", "    a0 = json.loads('{}')"]
    lines += [f"    a{number} = a{number - 1}" for number in range(1, 17)]
    lines += ["    a16.foo()"] if deep else []
    return "\n".join([*lines, "    a6.foo()", ""])


def test_step6_a_receivers_kind_does_not_depend_on_what_was_asked_first(tmp_path):
    got = []
    for name, deep in (("deep", True), ("alone", False)):
        text = _chain(deep)
        _builder, found = _built(tmp_path / name, m=text)
        got.append(_closed(_sites_in(found, "m", _line(text, "a6.foo()"))[0]))
    assert got[0] == got[1]


_SIZED = """\
class Sized:
    def __len__(self):
        return 0

def go():
    len(Sized())
"""


def test_step6_a_builtin_that_runs_a_dunder_is_checked_per_site(tmp_path):
    _builder, found = _built(tmp_path, m=_SIZED)
    names = {outcome.closed.name for one in found for outcome in one.outcomes if outcome.closed}
    reached = {target.def_ for one in found for outcome in one.outcomes for target in outcome.targets}
    assert "builtin_dunder_unchecked" not in names
    assert _key("m", "Sized.__len__") in reached


_ROWS = """\
class Path:
    def __fspath__(self):
        return "p"

class Num:
    def __index__(self):
        return 3

class Shown:
    def __str__(self):
        return "s"

class Sized:
    def __iter__(self):
        return iter([])

    def __len__(self):
        return 0

class Mapping:
    def keys(self):
        return []

    def __getitem__(self, key):
        return key

class Sink:
    def write(self, text):
        pass

    def flush(self):
        pass

def my_opener(path, flags):
    return 0

def go(path: Path, num: Num, shown: Shown, sized: Sized, mapping: Mapping, sink: Sink, kw: dict):
    a = open(path)
    b = hex(num)
    c = input(shown)
    d = list(sized)
    e = sorted(sized)
    f = dict(mapping)
    print("x", file=sink)
    print("x", **kw)
    g = open("p", opener=my_opener)
"""


def test_the_fixed_rows_place_what_hex_input_open_list_sorted_dict_and_print_s_file_run(tmp_path):
    """R1336 B's row fix: hex, input and open run a dunder of their argument; list / sorted ask a length hint besides
    iterating; dict(m) reads m[k] for each key; print's file= runs write and flush, and a ``**`` spread may hold it;
    open's opener= runs what it is handed, inline (before: closed as running no corpus code, or short)."""
    _builder, found = _built(tmp_path, m=_ROWS)
    rule = "python:builtin-dunder"
    assert _state(found, _ROWS, "a = open(path)") == ("targets", (("Path.__fspath__", rule),))
    assert _state(found, _ROWS, "b = hex(num)") == ("targets", (("Num.__index__", rule),))
    assert _state(found, _ROWS, "c = input(shown)") == ("targets", (("Shown.__str__", rule),))
    assert _state(found, _ROWS, "d = list(sized)") == ("targets", (("Sized.__iter__", rule), ("Sized.__len__", rule)))
    assert _state(found, _ROWS, "e = sorted(sized)") == (
        "targets", (("Sized.__iter__", rule), ("Sized.__len__", rule)))
    assert _state(found, _ROWS, "f = dict(mapping)") == (
        "targets", (("Mapping.keys", rule), ("Mapping.__getitem__", rule)))
    assert _state(found, _ROWS, 'print("x", file=sink)') == ("targets", (("Sink.write", rule), ("Sink.flush", rule)))
    assert _state(found, _ROWS, 'print("x", **kw)') == ("open", "receiver-undeclared")
    (handed,) = _sites_in(found, "m", _line(_ROWS, 'g = open("p", opener=my_opener)'), "handed")
    assert [(target.def_.qualname, target.mode) for one in handed.outcomes for target in one.targets] == [
        ("my_opener", "inline")
    ]


_CONSTRUCTED = """\
class Meta(type):
    def __call__(cls, *args, **kwargs):
        return super().__call__(*args, **kwargs)

class WithNew:
    def __new__(cls):
        return object.__new__(cls)

    def __init__(self):
        pass

class Metaed(metaclass=Meta):
    def __init__(self):
        pass

def go():
    WithNew()
    Metaed()
"""


def test_step6_a_class_called_names_its_new_and_its_metaclass_call(tmp_path):
    _builder, found = _built(tmp_path, m=_CONSTRUCTED)

    def reached(call: str) -> set[DefKey]:
        (site,) = _sites_in(found, "m", _line(_CONSTRUCTED, call))
        return {target.def_ for outcome in site.outcomes for target in outcome.targets}

    assert _key("m", "WithNew.__new__") in reached("WithNew()")
    assert _key("m", "Meta.__call__") in reached("Metaed()")


def test_step6_a_class_body_reads_its_own_names(tmp_path):
    _builder, found = _built(tmp_path, m=_MODULE_TOP)
    (made,) = _sites_in(found, "m", _line(_MODULE_TOP, "made.run()"))
    assert [target.def_ for outcome in made.outcomes for target in outcome.targets] == [_key("m", "Mapper.run")]


_CONTAINS = """\
class Box:
    def __contains__(self, item):
        return False

def go(box: Box):
    return 1 in box
"""


def test_step6_an_in_test_on_a_corpus_class_is_a_contains_site(tmp_path):
    _builder, found = _built(tmp_path, m=_CONTAINS)
    sites = _sites_in(found, "m", _line(_CONTAINS, "return 1 in box"), "contains")
    assert [target.def_ for one in sites for outcome in one.outcomes for target in outcome.targets] == [
        _key("m", "Box.__contains__")
    ]
    # Keyed by the pair, from the left operand's start to the comparator's end (T8), as the auditor's counter keys it.
    (site,) = sites
    span = site.site.span
    assert (span.line, span.col, span.end_line, span.end_col) == (6, 11, 6, 19)


_COMPARED = """\
class Code:
    def __eq__(self, other):
        return True

def go(a: int, code: Code, c: int):
    return a == code == c
"""


def test_step6a_a_comparison_is_one_site_per_pair_keyed_by_the_pair(tmp_path):
    """T8 (spec v0.10 2.1; the auditor's E1 on rb6as): ``a == code == c`` is two pairs, each one ``compare:__eq__``
    site from its left operand's start to its comparator's end; ``code`` is in both, and its ``__eq__`` runs in both --
    reflected in the first (``int.__eq__`` gives NotImplemented), forward in the second.  Keyed at the operand, the two
    would share ``code``'s span."""
    _builder, found = _built(tmp_path, m=_COMPARED)
    line = _line(_COMPARED, "return a == code == c")
    sites = sorted(_sites_in(found, "m", line, "compare:__eq__"), key=lambda one: one.site.span.col)
    assert [(one.site.span.col, one.site.span.end_col) for one in sites] == [(11, 20), (16, 25)]
    for one in sites:
        assert [target.def_ for outcome in one.outcomes for target in outcome.targets] == [_key("m", "Code.__eq__")]


# --- the 6a build's fixes (rb6as, ledger 2026-12-07 05:50:15 UTC; the auditor's A62) --------------------------------

_HASHED = """\
from typing import Any

class Key:
    def __hash__(self):
        return 0

    def __len__(self):
        return 0

def go(xs: list, keys: list[str], anything: Any):
    a = set()
    b = dict()
    c = set(xs)
    d = any(keys)
    e = sorted(keys)
    return a, b, c, d, e
"""


def _state(found, text: str, needle: str, file: str = "m", kind: str = "call") -> tuple:
    site = min(_sites_in(found, file, _line(text, needle), kind), key=lambda one: one.site.span.col)  # the outermost
    (outcome,) = site.outcomes
    if outcome.open:
        return ("open", outcome.open)
    if outcome.closed is not None:
        return ("closed", outcome.closed.rule)
    return ("targets", tuple((target.def_.qualname, target.rule) for target in outcome.targets))


def test_step6a_a_builtin_s_element_dunders_open_only_where_the_corpus_defines_one(tmp_path):
    """C1 and tmaeno's Q1 (the auditor's clause): no argument runs no dunder (``set()``, ``dict()``); a set's
    elements are hashed, opening the call where a corpus class defines ``__hash__``; ``any`` tests its elements'
    truth (``__bool__``, else ``__len__``), ``sorted`` orders them (``__lt__`` / ``__gt__``, defined by no class
    here).  The element's class is not read at 6a (6b, locked)."""
    _builder, found = _built(tmp_path, m=_HASHED)
    assert _state(found, _HASHED, "a = set()") == ("closed", "python:no-corpus-dunder")
    assert _state(found, _HASHED, "b = dict()") == ("closed", "python:no-corpus-dunder")
    assert _state(found, _HASHED, "c = set(xs)") == ("open", "receiver-undeclared")
    assert _state(found, _HASHED, "d = any(keys)") == ("open", "receiver-undeclared")
    assert _state(found, _HASHED, "e = sorted(keys)") == ("closed", "python:no-corpus-dunder")


_COMPARED_BY_MAX = """\
from typing import Any

class Rank:
    def __lt__(self, other):
        return True

    def __iter__(self):
        return iter(())

def go(a: Any, b: int, rank: Rank):
    x = max(a, b)
    y = min(rank, b)
    z = max(a)
    return x, y, z
"""


def test_step6a_max_and_min_of_several_arguments_compare_them(tmp_path):
    """C1: ``max(a, b)`` compares its arguments (their ``__lt__`` / ``__gt__``), it iterates none: an argument mypy
    gives no class opens the call only where a corpus class defines one of them; ``max(a)`` iterates ``a``."""
    _builder, found = _built(tmp_path, m=_COMPARED_BY_MAX)
    assert _state(found, _COMPARED_BY_MAX, "x = max(a, b)") == ("open", "receiver-undeclared")
    assert _state(found, _COMPARED_BY_MAX, "y = min(rank, b)") == (
        "targets",
        (("Rank.__lt__", "python:builtin-dunder"),),
    )
    assert _state(found, _COMPARED_BY_MAX, "z = max(a)") == ("open", "receiver-undeclared")


_ARGUMENTS = """\
import json
from typing import Any

import nowhere_to_be_found

class Shown:
    def __str__(self):
        return ""

def go(text: str, anything: Any):
    a = str(json.loads(text))
    b = str(nowhere_to_be_found.value)
    c = str(anything)
    return a, b, c
"""


def test_step6a_an_argument_mypy_gives_no_class_is_read_as_a_receiver(tmp_path):
    """C1: a builtin's argument mypy gives no class is read by the receivers' rules -- what json makes is a builtin's
    (``python:json-values``), a value of a module mypy found nowhere outside the corpus --, and is open otherwise."""
    _builder, found = _built(tmp_path, m=_ARGUMENTS)
    assert _state(found, _ARGUMENTS, "a = str(json.loads(text))") == ("closed", "python:no-corpus-dunder")
    assert _state(found, _ARGUMENTS, "b = str(nowhere_to_be_found.value)") == ("closed", "python:no-corpus-dunder")
    assert _state(found, _ARGUMENTS, "c = str(anything)") == ("open", "receiver-undeclared")


_SPECIAL_FORMS = """\
from typing import Any, TypeVar, cast

T = TypeVar("T")

def go(value: Any) -> int:
    return cast(int, value)
"""


def test_step6a_a_special_form_imported_from_outside_is_outside(tmp_path):
    """C2: ``cast`` and ``TypeVar`` are names imported from outside the corpus; mypy reads their calls as special
    forms (``Unknown("special-form")``), and they are closed as outside, as a receiver imported from outside is --
    not ``local-called``."""
    _builder, found = _built(tmp_path, m=_SPECIAL_FORMS)
    assert _state(found, _SPECIAL_FORMS, 'T = TypeVar("T")')[0] == "closed"
    assert _state(found, _SPECIAL_FORMS, "return cast(int, value)")[0] == "closed"


_NARROWED_AWAY = """\
class Worker:
    def run(self) -> None:
        pass

class Holder:
    def __init__(self) -> None:
        self.worker: Worker | None = None

    def go(self) -> None:
        self.worker = None
        self.refill()
        if self.worker is not None:
            self.worker.run()

    def refill(self) -> None:
        self.worker = Worker()
"""


def test_step6a_an_attribute_call_in_code_mypy_finds_unreachable_is_placed_by_mypy_s_binding(tmp_path):
    """C3, then D3 (tmaeno 2026-12-07; the auditor's A66 / A67): mypy keeps ``self.worker``'s narrowing to ``None``
    across ``self.refill()`` and finds the branch unreachable; Python runs it.
    mypy checks none of the branch, but binds
    ``self.worker`` where it is declared (``Worker | None``): the call is placed by that, its rule
    ``python:mypy-unreachable`` (adder_gen.py:151 on pin s)."""
    _builder, found = _built(tmp_path, m=_NARROWED_AWAY)
    assert _state(found, _NARROWED_AWAY, "self.worker.run()") == (
        "targets",
        (("Worker.run", "python:mypy-unreachable"),),
    )


_UNCHECKED_RECEIVER = """\
class Mixin:
    def check(self) -> int:
        return 1

class Proxy(Mixin):
    pass

def go(proxy: Proxy) -> int:
    return proxy.check()
"""


_UNBOUND_UNREACHABLE = """\
class Worker:
    def run(self) -> None:
        pass

class Holder:
    def __init__(self) -> None:
        self.worker: Worker | None = None

    def make(self) -> Worker:
        return Worker()

    def go(self) -> None:
        self.worker = None
        self.refill()
        if self.worker is not None:
            self.make().run()

    def refill(self) -> None:
        self.worker = Worker()
"""


_UNREACHABLE_OUTSIDE = """\
import json
import sys

from nowhere_logging import make_logger

_logger = make_logger()

def serialize(value):
    return str(value)

class Worker:
    def debug(self, text: str) -> None:
        pass

class Holder:
    def __init__(self) -> None:
        self.worker: Worker | None = None

    def go(self) -> None:
        self.worker = None
        self.refill()
        if self.worker is not None:
            _logger.debug("x")
            json.dumps({}, default=serialize)
            ghost.debug("y")

    def refill(self) -> None:
        self.worker = Worker()

def windows() -> None:
    if sys.platform == "win32":
        import msvcrt

        msvcrt.setmode(1, 2)
"""


def test_step6a_d3_a_receiver_in_unreachable_code_closes_by_mypy_s_binding_or_the_source(tmp_path):
    """D1 and D3 (tmaeno 2026-12-07; the auditor's A65-A67), in code mypy finds unreachable:
    - ``_logger``: mypy binds it at the module's top to what ``make_logger`` returns, a module mypy found nowhere
      (missing-import) -- outside, as rb5cs closed the 18 loggers (pilot_api.py:1026, datasetManager.py ...);
    - ``json.dumps(..., default=serialize)``: a module imported from outside (D1, today's last rule restored) --
      outside, so the callable it is handed is a callback, not ``handed-mode-unread`` (workflow_core.py:2739);
    - ``msvcrt.setmode`` (a branch for another platform, no binding on this one): outside by the import (D1);
    - ``ghost``: no binding, no reading of the source -- unknown, not outside (the auditor's A65: an empty reading
      is unknown), open where the corpus defines the method.
    Each placing says ``typed: unreachable`` (A67 2)."""
    _builder, found = _built(tmp_path, m=_UNREACHABLE_OUTSIDE)
    assert _state(found, _UNREACHABLE_OUTSIDE, '_logger.debug("x")') == ("closed", "python:outside-value")
    assert _state(found, _UNREACHABLE_OUTSIDE, "msvcrt.setmode(1, 2)")[0] == "closed"
    assert _state(found, _UNREACHABLE_OUTSIDE, 'ghost.debug("y")') == ("open", "receiver-undeclared")
    (handed,) = _sites_in(found, "m", _line(_UNREACHABLE_OUTSIDE, "json.dumps({}, default=serialize)"), "handed")
    assert [(target.def_.qualname, target.mode) for o in handed.outcomes for target in o.targets] == [
        ("serialize", "callback")
    ]
    for needle in ('_logger.debug("x")', 'ghost.debug("y")'):
        (site,) = _sites_in(found, "m", _line(_UNREACHABLE_OUTSIDE, needle))
        assert [outcome.typed for outcome in site.outcomes] == ["unreachable"]


_IMPORTED_INSIDE = """\
def lock(cursor):
    from nowhere_driver.errors import LockNotAvailable

    raise LockNotAvailable("could not obtain lock on row")

def shadowed(LockNotAvailable):
    from nowhere_driver.errors import LockNotAvailable

    raise LockNotAvailable("x")
"""


def test_step6a_d2_a_name_imported_from_outside_inside_the_function_is_outside(tmp_path):
    """D2 (tmaeno 2026-12-07; the auditor's condition): a name the function binds only by an import of a module outside
    the corpus is outside (WrappedCursor.py:283-285 on pin s); one it binds another way too (here a parameter) stays
    a local called."""
    _builder, found = _built(tmp_path, m=_IMPORTED_INSIDE)
    assert _state(found, _IMPORTED_INSIDE, 'raise LockNotAvailable("could not obtain lock on row")')[0] == "closed"
    assert _state(found, _IMPORTED_INSIDE, 'raise LockNotAvailable("x")') == ("open", "local-called")


_NARROWED_ERROR = """\
class Result:
    def is_temporary(self) -> bool:
        return False

class Adder:
    def __init__(self) -> None:
        self.result: Result | None = None

    def run(self) -> None:
        self.result = None
        self.execute()
        self.result.is_temporary()

    def execute(self) -> None:
        self.result = Result()
"""


def test_step6a_an_attribute_mypy_narrowed_and_errs_on_is_read_as_declared(tmp_path):
    """tmaeno 2026-12-07 Q3a (the auditor's reading): mypy keeps ``self.result``'s narrowing to ``None`` across
    ``self.execute()`` and reports an error at ``is_temporary`` -- read as a builtin ``None``'s call, the call was
    closed (adder_gen.py:428 / 440 on pin s).  Where mypy errs so, the attribute's declared type, mypy's own
    declaration, places it; its rule ``python:attribute-declared-type``."""
    _builder, found = _built(tmp_path, m=_NARROWED_ERROR)
    assert _state(found, _NARROWED_ERROR, "self.result.is_temporary()") == (
        "targets",
        (("Result.is_temporary", "python:attribute-declared-type"),),
    )


_CACHED = """\
from functools import cache, lru_cache

@lru_cache(maxsize=1)
def trimmer() -> int:
    return 1

@cache
def table() -> dict:
    return {}

def go() -> int:
    table()
    return trimmer()
"""


def test_step6a_a_function_functools_caches_runs_when_its_wrapper_is_called(tmp_path):
    """tmaeno 2026-12-07 Q3b (the auditor's naming): mypy names the callee of ``trimmer()``
    ``functools._lru_cache_wrapper.__call__``, outside; the wrapper calls the function it wraps -- a library fact
    (``stdlib_facts.RUNS_THE_WRAPPED``), its own rule, counted apart from ``python:runs-what-it-was-built-with``
    (PandaUtils.py:173 on pin s)."""
    _builder, found = _built(tmp_path, m=_CACHED)
    rule = "python:functools-cache-runs-the-wrapped"
    assert _state(found, _CACHED, "return trimmer()") == ("targets", (("trimmer", rule),))
    assert _state(found, _CACHED, "table()") == ("targets", (("table", rule),))


def test_step6a_a_receiver_mypy_left_unchecked_with_a_callee_it_names(tmp_path, monkeypatch):
    """C4: where mypy gives the receiver no type (``with self.proxyPool.get() as proxy: proxy.checkBanUser(...)``,
    TaskBuffer.py:242 on pin s: ``not-checked``) but names the method the call runs, the call runs it on every object
    of the classes whose order holds it -- as if the receiver were declared the defining class."""
    from bamboo.codemap.core import types_mypy

    held = calls_mod.Calls.receiver_types

    def unchecked(self, file, node):
        if isinstance(node, ast.Name) and node.id == "proxy":
            return types_mypy.NOT_CHECKED
        return held(self, file, node)

    monkeypatch.setattr(calls_mod.Calls, "receiver_types", unchecked)
    _builder, found = _built(tmp_path, m=_UNCHECKED_RECEIVER)
    (site,) = _sites_in(found, "m", _line(_UNCHECKED_RECEIVER, "return proxy.check()"))
    (outcome,) = site.outcomes
    assert [(target.def_, target.runs_as) for target in outcome.targets] == [
        (_key("m", "Mixin.check"), (_key("m", "Mixin"), _key("m", "Proxy")))
    ]


_OVERRIDE = """\
import logging

class Handler(logging.Handler):
    def emit(self, record):
        pass

def go(logger: logging.Logger):
    logger.addHandler(Handler())
"""


def test_step6_an_outside_base_runs_the_corpus_override_it_is_handed(tmp_path):
    _builder, found = _built(tmp_path, m=_OVERRIDE)
    overrides = {
        (target.def_, target.rule)
        for one in found
        for outcome in one.outcomes
        for target in outcome.targets
        if target.rule in ("python:override-handed", "python:override-inherited")
    }
    assert {key for key, _rule in overrides} == {_key("m", "Handler.emit")}


_UNREACHABLE = """\
def target():
    pass

def go(x: int):
    if isinstance(x, str):
        target()
"""


def test_step6_a_call_mypy_finds_unreachable_says_so(tmp_path):
    # Python runs such a branch (an annotation may be wrong), so it is not dead (step 3); whether it is placed by the
    # source or left open is step 6's question -- either way its record names why mypy did not check it.
    _builder, found = _built(tmp_path, m=_UNREACHABLE)
    (site,) = _sites_in(found, "m", _line(_UNREACHABLE, "target()"))
    said = [
        text
        for outcome in site.outcomes
        for text in (outcome.open, outcome.placing, *(target.rule for target in outcome.targets))
        if text
    ]
    assert any("unreachable" in text for text in said)


# --- step 6a: the resolver on mypy's types (design x13_cx/p220/design_step6.md 3.3, 5) -------------------------------


def test_a_corpus_function_imported_by_name_is_read_one_hop_not_as_outside(tmp_path):
    # The auditor's A47 1: library_class named corpus imports too, so a callable handed to an imported corpus function
    # was read by the outside table; mypy names the callee a corpus definition, and its parameter's use decides.
    _builder, found = _built(
        tmp_path,
        lib="def runner(cb):\n    cb()\n",
        m="from pkg.lib import runner\n\ndef work():\n    pass\n\ndef go():\n    runner(work)\n",
    )
    assert _ways(found, 7) == [("work", "inline", None, None)]


_ENCODED = """\
import json

class Encoder(json.JSONEncoder):
    def default(self, o):
        return str(o)

def go(o):
    return json.dumps(o, cls=Encoder)
"""


def test_a_class_handed_to_json_dumps_as_cls_runs_its_overrides_inline(tmp_path):
    _builder, found = _built(tmp_path, m=_ENCODED)
    assert _ways(found, _line(_ENCODED, "return json.dumps(o, cls=Encoder)")) == [
        ("Encoder.default", "inline", "python:override-handed", None)
    ]


_BY_RECEIVER = """\
from concurrent.futures import ThreadPoolExecutor

def work(x=None):
    return 0

def go(xs: list, pool: ThreadPoolExecutor):
    xs.sort(key=work)
    pool.submit(work)
"""


def test_handed_modes_by_the_receiver_s_class_mypy_gives(tmp_path):
    # The handed tables' rows reached by mypy's receiver types (A45): list.sort's key, ThreadPoolExecutor.submit.
    _builder, found = _built(tmp_path, m=_BY_RECEIVER)
    assert _ways(found, _line(_BY_RECEIVER, "xs.sort(key=work)")) == [("work", "inline", None, None)]
    assert _ways(found, _line(_BY_RECEIVER, "pool.submit(work)")) == [("work", "thread", None, None)]


_PIPE = {
    "buf": (
        "class Task:\n"
        "    status = ''\n\n"
        "class JediTaskBuffer:\n"
        "    def getTask(self, task: Task) -> None:\n"
        "        task.status = 'read'\n"
    ),
    "iface": (
        "from multiprocessing import Pipe\n"
        "from typing import TYPE_CHECKING, Any\n\n"
        "from pkg.buf import JediTaskBuffer, Task\n\n"
        "if TYPE_CHECKING:\n"
        "    _Proxied: Any = JediTaskBuffer\n"
        "else:\n"
        "    _Proxied = object\n\n"
        "class CommandSendInterface:\n"
        "    def __init__(self, conn):\n"
        "        self.conn = conn\n\n"
        "    def __call__(self, *args, **kwargs):\n"
        "        self.conn.send((args, kwargs))\n"
        "        return self.conn.recv()\n\n"
        "class JediTaskBufferInterface(_Proxied):\n"
        "    def __init__(self) -> None:\n"
        "        self.parent, self.child = Pipe()\n\n"
        "    def __getattr__(self, name):\n"
        "        return CommandSendInterface(self.parent)\n\n"
        "def go(iface: JediTaskBufferInterface, task: Task) -> str:\n"
        "    iface.getTask(task)\n"
        "    return task.status\n"
    ),
}


def _piped(tmp_path):
    _builder, found = _built(tmp_path, **_PIPE)
    (site,) = _sites_in(found, "iface", _line(_PIPE["iface"], "iface.getTask(task)"))
    return [target for outcome in site.outcomes for target in outcome.targets]


def test_a_type_checking_alias_of_any_forwards_over_the_pipe_by_its_named_rule(tmp_path):
    # D1 (tmaeno 2026-12-06 D1 as recommended): mypy reads the base as Any; the kept rule places the call at the class
    # the
    # child process runs, named panda:jedi-taskbuffer-pipe, targets as before.
    assert [(one.def_.qualname, one.rule) for one in _piped(tmp_path)] == [
        ("JediTaskBuffer.getTask", "panda:jedi-taskbuffer-pipe")
    ]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="carried to 9b-9d: a call over the pipe hands copies")
def test_a_call_over_the_pipe_crosses_a_process(tmp_path):
    # The auditor's A51 condition, carried to 9b-9d's design (tmaeno 2026-12-06 D1 as recommended): the call runs in the
    # child process, so it is not inline, and a field the callee sets on an object handed across (task.status) does
    # not reach the caller's values afterwards.  The second clause is asserted here when 9b-9d's value view exists;
    # no reader states it before (Calls.writes reads a method's own object).  9b-9d input (the auditor's Q254): a
    # receiver of several classes labels its placing with one rule, chosen by spelling -- `JediTaskBufferInterface |
    # JediTaskBuffer` on pin j reads panda:forwarded-in-process though one class crosses the pipe; whether a call crosses
    # it is Placed.piped, never the label.
    assert all(one.mode != "inline" for one in _piped(tmp_path))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="carried to 9b-9d: what crosses the pipe is a copy")
def test_a_field_the_callee_sets_across_the_pipe_stays_out_of_the_caller_s_values(tmp_path):
    # The auditor's A51 condition's second clause, locked apart from the mode (A58 2: a fixed mode alone must not take
    # the lock off): ``getTask`` sets ``task.status = 'read'`` on its copy in the child process, so the caller's
    # ``task.status`` read after the call holds none of it.  Asked through 9b's value view by its name (spec 11.3's
    # values_along), as the path conditions' lock asks 9b's path_conditions.
    from bamboo.codemap.core import view

    builder, found = _built(tmp_path, **_PIPE)
    sites = view.Sites(found, builder.index, unheld={})
    values_along = getattr(sites, "values_along", None)
    assert values_along is not None, "carried to 9b"
    line = _line(_PIPE["iface"], "return task.status")
    (read,) = [
        node
        for node in ast.walk(ast.parse(_PIPE["iface"]))
        if isinstance(node, ast.Attribute) and node.lineno == line and ast.unparse(node) == "task.status"
    ]
    span = Span(
        Module(CORPUS, f"{PACKAGE}/iface.py"), read.lineno, read.col_offset, read.end_lineno, read.end_col_offset
    )
    assert "'read'" not in [str(one) for one in values_along(span)]


def _pipe_or_in_process(returned: str) -> dict[str, str]:
    """Pin j's shape (ContentsFeeder 157): a receiver that is the pipe proxy or the JEDI task buffer, which reaches
    DBProxy in-process through TaskBuffer's TYPE_CHECKING base.  *returned*: what JediTaskBuffer's own getTask returns,
    or "" where it defines none and DBProxy's is reached on both ways."""
    own = (
        f"    def getTask(self, task_id: int) -> tuple[bool, {returned}]:  # type: ignore[override]\n"
        f"        return True, {returned}()\n"
        if returned
        else "    pass\n"
    )
    return {
        "proxy": (
            "class Task:\n"
            "    def mark(self) -> None:\n"
            "        pass\n\n"
            "class Other:\n"
            "    def mark(self) -> None:\n"
            "        pass\n\n"
            "class DBProxy:\n"
            "    def getTask(self, task_id: int) -> tuple[bool, Task]:\n"
            "        return True, Task()\n"
        ),
        "buf": (
            "from typing import TYPE_CHECKING, Any\n\n"
            "from pkg.proxy import DBProxy, Other\n\n"
            "if TYPE_CHECKING:\n"
            "    _DBProxyAPI = DBProxy\n"
            "else:\n"
            "    _DBProxyAPI = object\n\n"
            "class TaskBuffer(_DBProxyAPI):\n"
            "    if not TYPE_CHECKING:\n"
            "        def __getattr__(self, name: str) -> Any:\n"
            "            return getattr(DBProxy(), name)\n\n"
            "class JediTaskBuffer(TaskBuffer):\n" + own
        ),
        "iface": (
            "from typing import TYPE_CHECKING, Any\n\n"
            "from pkg.buf import JediTaskBuffer, TaskBuffer\n\n"
            "if TYPE_CHECKING:\n"
            "    _Proxied: Any = JediTaskBuffer\n"
            "else:\n"
            "    _Proxied = object\n\n"
            "class JediTaskBufferInterface(_Proxied):\n"
            "    def __getattr__(self, name):\n"
            "        return None\n\n"
            "def go(\n"
            "    iface: 'JediTaskBufferInterface | JediTaskBuffer', buf: 'JediTaskBufferInterface | TaskBuffer'\n"
            ") -> None:\n"
            "    ok, task = iface.getTask(1)\n"
            "    task.mark()\n"
            "    ok, held = buf.getTask(1)\n"
            "    held.mark()\n"
        ),
    }


def _marked(found, files: dict[str, str], text: str) -> list[tuple[str, str | None]]:
    (site,) = _sites_in(found, "iface", _line(files["iface"], text))
    return [(target.def_.qualname, target.rule) for outcome in site.outcomes for target in outcome.targets]


def test_a_receiver_of_the_pipe_or_in_process_reads_what_the_pipe_hands_back(tmp_path):
    # The auditor's Q254 ((c1) on pin j, fix (A)): JediTaskBufferInterface crosses the pipe, JediTaskBuffer forwards to
    # DBProxy in-process; the placing is labelled panda:forwarded-in-process (min by spelling), and the value it
    # returns was left open.  Each class alone places task.mark (the next test); the two together must too.
    files = _pipe_or_in_process("")
    _builder, found = _built(tmp_path, **files)
    (call,) = _sites_in(found, "iface", _line(files["iface"], "ok, task = iface.getTask(1)"))
    assert [target.def_.qualname for outcome in call.outcomes for target in outcome.targets] == ["DBProxy.getTask"]
    assert _marked(found, files, "task.mark()") == [("Task.mark", "panda:jedi-taskbuffer-pipe")]


@pytest.mark.parametrize(
    ("kind", "rule"), [("JediTaskBufferInterface", "panda:jedi-taskbuffer-pipe"), ("JediTaskBuffer", None)]
)
def test_each_class_alone_places_what_its_call_returns(tmp_path, kind, rule):
    # The pipe proxy alone: the pipe's reading; JediTaskBuffer alone: mypy's types through the TYPE_CHECKING base.
    files = _pipe_or_in_process("")
    files["iface"] = files["iface"].replace("'JediTaskBufferInterface | JediTaskBuffer'", kind)
    _builder, found = _built(tmp_path, **files)
    assert _marked(found, files, "task.mark()") == [("Task.mark", rule)]


def test_ways_that_return_different_classes_leave_the_value_open(tmp_path):
    # The safe answer, locked (the auditor's Q255): where the pipe's way and the in-process way find different
    # definitions (JediTaskBuffer.getTask -> Other, DBProxy.getTask -> Task), Types.declared names no class (its
    # receiver of several classes must find one definition), so the value is not typed by one way alone; a union of
    # the two would widen declared for every such receiver, a new reading (0 such placings on pin j).
    files = _pipe_or_in_process("Other")
    _builder, found = _built(tmp_path, **files)
    (call,) = _sites_in(found, "iface", _line(files["iface"], "ok, held = buf.getTask(1)"))
    assert sorted(target.def_.qualname for outcome in call.outcomes for target in outcome.targets) == [
        "DBProxy.getTask",
        "JediTaskBuffer.getTask",
    ]
    (site,) = _sites_in(found, "iface", _line(files["iface"], "held.mark()"))
    assert [target for outcome in site.outcomes for target in outcome.targets] == []
    assert [outcome.placing for outcome in site.outcomes] == ["receiver-undeclared"]


_LAUNCHES = (
    "import multiprocessing\n"
    "import threading\n"
    "from concurrent.futures import ThreadPoolExecutor\n\n"
    "class ProcessWrapper(multiprocessing.Process):\n"
    "    def __init__(self, target, args):\n"
    "        multiprocessing.Process.__init__(self, target=self.wrapped)\n"
    "        self.target = target\n"
    "        self.args = args\n\n"
    "    def wrapped(self):\n"
    "        proc = multiprocessing.Process(target=self.target, args=self.args)\n"
    "        proc.start()\n\n"
    "class ThreadWrapper(threading.Thread):\n"
    "    def __init__(self, target, args):\n"
    "        threading.Thread.__init__(self, target=self.wrapped)\n"
    "        self.target = target\n"
    "        self.args = args\n\n"
    "    def wrapped(self):\n"
    "        thr = threading.Thread(target=self.target, args=self.args)\n"
    "        thr.start()\n\n"
    "def work(a, b=1):\n"
    "    pass\n\n"
    "def go(argv, opts):\n"
    "    multiprocessing.Process(target=work, args=(1, 'x'))\n"
    "    multiprocessing.Process(target=work, args=argv)\n"
    "    threading.Thread(target=work, kwargs={'a': 2})\n"
    "    threading.Thread(target=work, kwargs=opts)\n"
    "    ProcessWrapper(target=work, args=(3,))\n"
    "    ThreadWrapper(target=work, args=(4,))\n"
    "    threading.Timer(5, work, args=(5,))\n"
    "    ThreadPoolExecutor().submit(work, 6)\n"
)


def test_a_launch_s_handed_site_carries_the_starter_s_mode_and_python_launched(tmp_path):
    # Spec v0.23, 2.2's launch item (tmaeno 2026-12-09, the launch's (A)): a ``target=`` handed site of a construction
    # that starts a thread or process, by today's Calls.launched rule (target= a definition, no positional argument,
    # every keyword named), gets the starter's mode and rule python:launched -- Thread thread, Process process, a
    # class that starts its target its base starter's -- overriding the one-step reading and the handed-modes table
    # (pin j's JediMaster 117, ProcessWrapper: callback before).  Timer's positional and an executor's submit are no
    # launch: the table's mode, no rule.
    _builder, found = _built(tmp_path, m=_LAUNCHES)

    def ways(text: str, kind: str = "handed") -> list[tuple[str, str, object]]:
        line = _line(_LAUNCHES, text)
        return sorted(
            {
                (target.def_.qualname, target.mode, target.rule)
                for one in _sites_in(found, "m", line, kind)
                for outcome in one.outcomes
                for target in outcome.targets
            },
            key=str,
        )

    launched = "python:launched"
    assert ways("multiprocessing.Process(target=work, args=(1, 'x'))") == [("work", "process", launched)]
    assert ways("multiprocessing.Process(target=work, args=argv)") == [("work", "process", launched)]
    assert ways("threading.Thread(target=work, kwargs={'a': 2})") == [("work", "thread", launched)]
    assert ways("threading.Thread(target=work, kwargs=opts)") == [("work", "thread", launched)]
    assert ways("ProcessWrapper(target=work, args=(3,))") == [("work", "process", launched)]
    assert ways("ThreadWrapper(target=work, args=(4,))") == [("work", "thread", launched)]
    assert ways("threading.Timer(5, work, args=(5,))") == [("work", "thread", None)]
    assert ways("ThreadPoolExecutor().submit(work, 6)") == [("work", "thread", None)]


_READ_OUTSIDE = {
    "pandautils/__init__.py": "",
    "pandautils/PandaUtils.py": (
        "import datetime\n\n"
        "def naive_utcnow():\n"
        "    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)\n"
    ),
}


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="carried to step 7: each READ_OUTSIDE row decided")
def test_step7_decides_each_row_read_as_outside(tmp_path):
    # D3 (tmaeno 2026-12-06 D3 as recommended): READ_OUTSIDE is kept at 6a, named panda:read-outside, each row with its
    # reason; step 7 (pandacommon whole) follows each row through its body or keeps it with its reason, and this lock
    # is then rewritten for the rows kept.
    root = tmp_path / "pandacommon"
    for name, text in _READ_OUTSIDE.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    (root / "__init__.py").write_text("")
    (tmp_path / PACKAGE).mkdir()
    (tmp_path / PACKAGE / "__init__.py").write_text("")
    caller = "from pandacommon.pandautils.PandaUtils import naive_utcnow\n\ndef go():\n    return naive_utcnow()\n"
    (tmp_path / PACKAGE / "m.py").write_text(caller)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: tmp_path / PACKAGE, "pandacommon": root}), {}))
    found = Builder(calls, calls.index).build()
    (site,) = _sites_in(found, "m", 4)
    assert [outcome.closed.rule for outcome in site.outcomes if outcome.closed] != ["panda:read-outside"]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="carried to 9c-9e: the interim view's parts go")
def test_9c_to_9e_drop_the_interim_reclose_and_database_names():
    # Carried (design_changes.md, tmaeno's OK of step 6a's 3.4): Builder.reclose / _kept and Spelled.database_names
    # are interim parts of step 5's view, deleted at 9c-9e.
    from bamboo.codemap.core import view

    assert not hasattr(Builder, "reclose")
    assert "_kept" not in Builder.__init__.__code__.co_names
    assert not hasattr(view.Spelled, "database_names")


_MISSED = {
    "m": "from pkg.broken import make\n\ndef go():\n    held = make()\n    held.run()\n",
    "broken": "def make(:\n",  # the build cannot parse it, so mypy is not given it: an import mypy finds nowhere
}


def test_a_corpus_module_mypy_found_nowhere_fails_the_gate_and_missing_import_is_not_read_as_outside(tmp_path):
    # tmaeno 2026-12-06 missing-import read as outside, with the guard, the auditor's A56: missing-import is a value of
    # a module outside the
    # corpus only while mypy read every module the corpus reads as its own; one it did not is a defect the build fails
    # on.
    from bamboo.codemap.core import gates
    from bamboo.codemap.core.models import MapFragment

    builder, found = _built(tmp_path, **_MISSED)
    assert builder.calls.missed_corpus_modules() == ["pkg.broken"]
    (site,) = _sites_in(found, "m", 5)
    assert _closed(site) != ("assumption", "outside_returns_outside", "python:outside-value")
    fragment = MapFragment(map_id="m", derived_from="v", types_from="mypy", types_missed=["pkg.broken"])
    (gate,) = [one for one in gates.run_all(fragment) if one.gate == "types-read-every-corpus-module"]
    assert (gate.passed, gate.failures) == (False, ["pkg.broken"])


def test_a_module_outside_the_corpus_is_read_as_outside(tmp_path):
    _builder, found = _built(tmp_path, m="import nosuchlib\n\ndef go():\n    held = nosuchlib.make()\n    held.run()\n")
    (site,) = _sites_in(found, "m", 5)
    assert _closed(site) == ("assumption", "outside_returns_outside", "python:outside-value")


_CONTAINER_VALUE = """\
def go():
    held = {}
    held["names"] = []
    held["names"].append("x")
"""


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="carried to 9b: a container's value at a key")
def test_9b_reads_what_a_container_holds_at_a_key(tmp_path):
    # tmaeno 2026-12-06 carry them to 9b (the auditor's A55 1): what a dict holds at a key is what spec 11.3's value
    # views read
    # (built at 9b); until then the call on what is read back is H at 6a (mypy: Any), named "container value, carried
    # to 9b" in the build's classes -- not read through today's inference.
    _builder, found = _built(tmp_path, m=_CONTAINER_VALUE)
    (site,) = _sites_in(found, "m", _line(_CONTAINER_VALUE, 'held["names"].append("x")'))
    assert _closed(site) == ("assumption", "outside_calls_back_only_handed", "python:outside-receiver")


_TODAYS_TYPES = """\
from typing import Generic, Protocol, TypeVar


class _Plugin(Protocol):
    def refresh(self) -> None: ...


T = TypeVar("T", bound=_Plugin)


class FactoryBase(Generic[T]):
    def __init__(self) -> None:
        self.implMap: dict[str, T] = {}

    def getImpl(self, vo: str) -> T:
        tmpImpl = self.implMap[vo]
        tmpImpl.refresh()
        return tmpImpl


class Broker:
    def refresh(self) -> None:
        pass


class Brokers(FactoryBase[Broker]):
    pass


class Meta(type):
    def __call__(cls, *args, **kwargs):
        return super().__call__(*args, **kwargs)


class Metaed(metaclass=Meta):
    pass


def make():
    Metaed()
"""


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="carried to 6b: 6a's rules read today's Types")
def test_6b_reads_6a_s_rules_from_mypy_not_today_s_types(tmp_path, monkeypatch):
    _reads_6a_s_rules(tmp_path, monkeypatch, refuse=True)


def test_6a_s_rules_place_these_today(tmp_path, monkeypatch):
    _reads_6a_s_rules(tmp_path, monkeypatch, refuse=False)


def _reads_6a_s_rules(tmp_path, monkeypatch, refuse: bool) -> None:
    # The auditor's A58 3: 6a's rules call Types methods p216 4.3 drops -- the pipe's returns and a Protocol-bound type
    # variable (Types.declared), the bases only a type checker sees (Types.type_only), a metaclass named in a class's
    # header (Types.class_named).  6b reads each from mypy (the forwarded method's declared return, a subclass's base
    # arguments, the TypeInfo's metaclass) or Types cannot be cut; until then the placements below need them.  Since
    # the rebuild after rb6as (C3, D3): a receiver in code mypy finds unreachable and binds to no type -- a call's
    # value, a variable it left untyped (12 of 49 on pin s) -- is read by the source (Types.declared, Types.candidates;
    # rule python:mypy-unreachable): mypy gives no type there, so 6b decides how to read it.  The places are held as
    # a list per pin (tmaeno 2026-12-07 item 3; pin s: x13_cx/p220/source_reading_6a.json), checked by every build we
    # run; 6b's gate is "no place reads by the source".
    for name in ("declared", "candidates", "type_only", "class_named"):
        def refused(*args, _name=name, **kwargs):
            raise RuntimeError(f"Types.{_name} is cut at 6b")

        if refuse:
            monkeypatch.setattr(calls_mod.Types, name, refused)
    try:
        _builder, piped = _built(tmp_path / "pipe", **_PIPE)
        _builder, found = _built(tmp_path / "types", m=_TODAYS_TYPES)
        _builder, narrowed = _built(tmp_path / "unreachable", m=_UNBOUND_UNREACHABLE)
    except RuntimeError as error:
        raise AssertionError(str(error)) from error
    (site,) = _sites_in(piped, "iface", _line(_PIPE["iface"], "return task.status") - 1)

    def reached(text: str) -> list[str]:
        (one,) = _sites_in(found, "m", _line(_TODAYS_TYPES, text))
        return [target.def_.qualname for outcome in one.outcomes for target in outcome.targets]

    assert [target.def_.qualname for outcome in site.outcomes for target in outcome.targets] == [
        "JediTaskBuffer.getTask"
    ]
    assert reached("tmpImpl.refresh()") == ["Broker.refresh"]
    assert reached("Metaed()") == ["Meta.__call__"]
    unreachable = max(  # the outer call, .run(), of the two the line holds
        _sites_in(narrowed, "m", _line(_UNBOUND_UNREACHABLE, "self.make().run()")),
        key=lambda one: one.site.span.end_col,
    )
    assert [target.def_.qualname for outcome in unreachable.outcomes for target in outcome.targets] == ["Worker.run"]


_UNREACHABLE_MODULES = """\
import json
import os.path

import nowhere_tools

class Box:
    @property
    def size(self) -> int:
        return 1

def make(*args, **kwargs):
    return None

def go(o: int, box: Box) -> None:
    a = json.dumps(o, cls=make)
    p = os.path.join("a", "b")
    if isinstance(o, str):
        b = json.dumps(o, cls=make)
        q = os.path.join("a", "b")
        n = box.size
        nowhere_tools.run(o)
"""


def _call_at(builder, text: str, needle: str) -> tuple[str, ast.Call]:
    path = f"{PACKAGE}/m.py"
    line = _line(text, needle)
    tree = builder.calls.types.tree(path)
    calls = [one for one in ast.walk(tree) if isinstance(one, ast.Call) and one.lineno == line]
    return path, min(calls, key=lambda one: one.col_offset)  # the outer call of the line


def test_step6a_a_a_k_site_in_unreachable_code_says_its_origin(tmp_path):
    """A (tmaeno 2026-12-07; the auditor's A67 2): a K site has no placing, so in code mypy finds unreachable its
    targets say it -- ``box.size`` read where ``box`` is bound by mypy (D3) runs the property's getter under the rule
    python:mypy-unreachable (adder_gen.py:429, workflow_core.py:2708 on pin s)."""
    _builder, found = _built(tmp_path, m=_UNREACHABLE_MODULES)
    (site,) = _sites_in(found, "m", _line(_UNREACHABLE_MODULES, "n = box.size"), "getattr")
    assert [(t.def_.qualname, t.rule) for o in site.outcomes for t in o.targets] == [
        ("Box.size", "python:mypy-unreachable")
    ]


def test_step6a_b_a_module_s_function_in_unreachable_code_is_named_as_checked_code_names_it(tmp_path):
    """B (tmaeno 2026-12-07; the auditor's (ii'')): in code mypy finds unreachable, a call on an attribute of a module
    outside the corpus runs what semantic analysis binds the attribute to -- named as checked code names it
    (``posixpath.join``, not ``os.path.join``), so a table keyed by mypy's name applies there as in checked code:
    ``json.dumps(o, cls=make)`` runs ``make`` inline in both.  The placing still says ``typed: unreachable``."""
    builder, found = _built(tmp_path, m=_UNREACHABLE_MODULES)
    checked = builder.calls.callee_types(*_call_at(builder, _UNREACHABLE_MODULES, 'p = os.path.join("a", "b")'))
    unreachable = builder.calls.callee_types(*_call_at(builder, _UNREACHABLE_MODULES, 'q = os.path.join("a", "b")'))
    assert checked == unreachable == (OutsideType("posixpath.join"),)
    ways = [
        [(t.def_.qualname, t.mode) for o in handed.outcomes for t in o.targets]
        for needle in ("a = json.dumps(o, cls=make)", "b = json.dumps(o, cls=make)")
        for handed in _sites_in(found, "m", _line(_UNREACHABLE_MODULES, needle), "handed")
    ]
    assert ways == [[("make", "inline")], [("make", "inline")]]
    for needle in ("b = json.dumps(o, cls=make)", 'q = os.path.join("a", "b")'):
        (site,) = _sites_in(found, "m", _line(_UNREACHABLE_MODULES, needle))
        assert [outcome.typed for outcome in site.outcomes] == ["unreachable"]


_PLACED_UNREACHABLE = """\
class Box:
    def grow(self) -> int:
        return 1

def go(o: int, box: Box) -> None:
    a = box.grow()
    if isinstance(o, str):
        b = box.grow()
"""


def test_a_call_placed_in_unreachable_code_has_no_typed_reason_and_every_site_reads_back_as_built(tmp_path):
    """A67 2: a call placed in code mypy finds unreachable says its origin by its targets' rule, with no placing --
    and so with no typed reason, which goes with a placing only (Outcome.typed).  Before, the builder kept mypy's
    reason there, site_json (which writes it inside the placing) dropped it, and a dump-made view's site was not the
    build's (step B's whole-pin check: 17 sites on pin s, 18 on j).  Every site of the unreachable fixtures reads
    back from its dump row as the build made it."""
    from bamboo.codemap.core.callsites import site_json
    from bamboo.codemap.core.view import call_site_from_json

    _builder, found = _built(tmp_path / "placed", m=_PLACED_UNREACHABLE)
    (site,) = _sites_in(found, "m", _line(_PLACED_UNREACHABLE, "b = box.grow()"))
    (outcome,) = site.outcomes
    assert [(target.def_.qualname, target.rule) for target in outcome.targets] == [
        ("Box.grow", "python:mypy-unreachable")
    ]
    assert (outcome.placing, outcome.typed) == (None, None)
    for name, text in (("placed", _PLACED_UNREACHABLE), ("modules", _UNREACHABLE_MODULES),
                       ("outside", _UNREACHABLE_OUTSIDE)):  # fmt: skip
        _builder, built = _built(tmp_path / name, m=text)
        for one in built:
            assert call_site_from_json(site_json(one)) == one, one.site


def test_step6a_b_a_module_semantic_analysis_leaves_without_a_node_stays_outside(tmp_path):
    """The auditor's guard on B: an attribute of a module mypy found nowhere (a third-party missing import) has no
    definition to bind -- the call is read as before (mypy's binding of the name, missing-import; else D1's import
    rule): outside, closed."""
    _builder, found = _built(tmp_path, m=_UNREACHABLE_MODULES)
    assert _state(found, _UNREACHABLE_MODULES, "nowhere_tools.run(o)")[0] == "closed"


_UNREACHABLE_LITERALS = """\
class Shown:
    def __str__(self) -> str:
        return "shown"

def go(o: int) -> None:
    if isinstance(o, str):
        print("x")
        print(f"{o}")
"""


def test_step6a_2_a_literal_in_unreachable_code_is_of_its_own_class(tmp_path, monkeypatch):
    """Item 2 (tmaeno 2026-12-07; the auditor's A73): in code mypy finds unreachable a literal is of the class the
    language gives it -- ``"x"`` a ``str``, ``f"{o}"`` a ``str`` -- so C1 closes ``print(...)`` with no corpus dunder
    and without the source reading (get_panda_token.py:140-145 on pin s read their arguments by today's classes).
    ``Shown`` defines ``__str__``, so C1 asks what each argument is."""
    asked: list[str] = []
    for name in ("classes_by_source", "_by_source"):
        held = getattr(calls_mod.Calls, name)

        def recorded(self, file, *args, _name=name, _held=held, **kwargs):
            asked.append(_name)
            return _held(self, file, *args, **kwargs)

        monkeypatch.setattr(calls_mod.Calls, name, recorded)
    _builder, found = _built(tmp_path, m=_UNREACHABLE_LITERALS)
    for needle in ('print("x")', 'print(f"{o}")'):
        assert _state(found, _UNREACHABLE_LITERALS, needle) == ("closed", "python:no-corpus-dunder")
    assert asked == []


# --- carried with locks (tmaeno 2026-12-07): the element's class to 6b, the K kinds not built to 6c -----------------

_ELEMENTS = """\
class Key:
    def __hash__(self):
        return 0

    def __len__(self):
        return 0

def go(keys: list[Key], names: list[str]):
    a = set(keys)
    b = any(names)
    return a, b
"""


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="carried to 6b: a builtin's elements are read by mypy's type arguments (tmaeno 2026-12-07 Q1)",
)
def test_6b_a_builtin_s_elements_are_read_by_mypy_s_type_arguments(tmp_path):
    """tmaeno 2026-12-07 Q1 (the auditor's clause): at 6a a builtin iterating its argument opens the call where a corpus
    class defines the element's dunder, the element's class unread.  mypy's type arguments say it: ``set(keys)`` with
    ``keys: list[Key]`` hashes Keys (``Key.__hash__``, a target), ``any(names)`` with ``names: list[str]`` tests strs
    (no corpus code, closed)."""
    _builder, found = _built(tmp_path, m=_ELEMENTS)
    assert _state(found, _ELEMENTS, "a = set(keys)") == ("targets", (("Key.__hash__", "python:builtin-dunder"),))
    assert _state(found, _ELEMENTS, "b = any(names)") == ("closed", "python:no-corpus-dunder")


_K_LATER = """\
class Box:
    def __getitem__(self, key):
        return 0

    def __setitem__(self, key, value):
        pass

    def __delitem__(self, key):
        pass

    def __iter__(self):
        return self

    def __next__(self):
        raise StopIteration

    def __add__(self, other):
        return self

    def __delattr__(self, name):
        pass

def go(box: Box):
    box[1]
    box[1] = 2
    del box[1]
    for one in box:
        pass
    next(box)
    box + box
    del box.size
"""


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="carried to step 6c: the class-K kinds not built at 6a (tmaeno 2026-12-07 E2; spec 2.1, step 4's row)",
)
@pytest.mark.parametrize("kind", ["getitem", "setitem", "delitem", "iter", "next", "delattr"])
def test_6c_the_item_iteration_and_delete_kinds_are_sites(tmp_path, kind):
    """The auditor's E2 on rb6as: spec 2.1's table and step 4's row put these in class K for step 6; 6a built none
    (bounds on pin s where a corpus class defines the dunder: getitem 9,458, setitem 4,479, iter / next 2,970, del
    27).  6c builds them with its own design, commit and build.  (``operator:<dunder>`` is built since step 4, kept
    where a class mypy gives an operand binds the dunder: none on pin s --
    :func:`test_an_operator_s_dunder_is_a_site`.)"""
    _builder, found = _built(tmp_path, m=_K_LATER)
    assert kind in {one.site.kind for one in found}


def test_an_operator_s_dunder_is_a_site(tmp_path):
    _builder, found = _built(tmp_path, m=_K_LATER)
    (site,) = _sites_in(found, "m", _line(_K_LATER, "box + box"), "operator:__add__")
    assert [target.def_ for outcome in site.outcomes for target in outcome.targets] == [_key("m", "Box.__add__")]


def test_an_implicit_dunder_on_an_undeclared_receiver_is_kept_open(tmp_path):
    """tmaeno 2026-12-08: a store or an operator on a receiver whose class is not declared may land at a corpus
    dunder, so its site is closed as an ordinary call's is (spec A27: a value outside code returned, a value json
    makes) and else kept open (receiver-undeclared); a known receiver whose class defines no corpus dunder calls no
    corpus code and has no site."""
    _builder, found = _built(
        tmp_path,
        m="""\
        import json
        import nosuchlib

        class Job:
            def __setattr__(self, name, value):
                object.__setattr__(self, name, value)

        class Plain:
            pass

        def go(job, plain: Plain, typed: Job, text):
            job.status = "done"
            plain.status = "done"
            typed.status = "done"
            made = nosuchlib.make()
            made.status = "done"
            loaded = json.loads(text)
            loaded.status = "done"
        """,
    )
    (undeclared,) = _sites_in(found, "m", 12, "setattr")
    assert [(o.targets, o.placing) for o in undeclared.outcomes] == [((), "receiver-undeclared")]
    assert _closed(undeclared) == ("open", "receiver-undeclared")
    assert not _sites_in(found, "m", 13, "setattr")
    (typed,) = _sites_in(found, "m", 14, "setattr")
    assert [t.def_ for o in typed.outcomes for t in o.targets] == [_key("m", "Job.__setattr__")]
    (outside,) = _sites_in(found, "m", 16, "setattr")
    assert _closed(outside) == ("assumption", "outside_returns_outside", "python:outside-value")
    (json_value,) = _sites_in(found, "m", 18, "setattr")
    assert _closed(json_value) == ("assumption", "outside_calls_back_only_handed", "python:json-values")


def test_an_implicit_dunder_on_a_receiver_declared_object_is_kept_open(tmp_path):
    """A receiver declared ``object`` may be any class's object, so a store on it may run any corpus class's
    ``__setattr__``: its site is kept open with its own reason (spec v0.19, ``receiver-object``), and no corpus
    ``__setattr__`` is made its target -- one that cannot run would enter the must / may calls and the writes.  The
    FactoryBase forms: ``o.y = ...`` and ``setattr(o, "z", ...)``.  A receiver declared a corpus class still lands at
    its class's and its subclasses' ``__setattr__``."""
    _builder, found = _built(
        tmp_path,
        m="""\
        class Base:
            def __setattr__(self, name, value):
                object.__setattr__(self, name, value)

        class Sub(Base):
            def __setattr__(self, name, value):
                object.__setattr__(self, name, value)

        def stamp(o: object, b: Base):
            o.y = 2
            setattr(o, "z", 3)
            b.y = 2
        """,
    )
    (stored,) = _sites_in(found, "m", 10, "setattr")
    assert [(o.targets, o.placing) for o in stored.outcomes] == [((), "receiver-object")]
    assert _closed(stored) == ("open", "receiver-object")
    (named,) = _sites_in(found, "m", 11, "setattr")
    assert [(o.targets, o.placing) for o in named.outcomes] == [((), "receiver-object")]
    assert _closed(named) == ("open", "receiver-object")
    (based,) = _sites_in(found, "m", 12, "setattr")
    assert sorted(t.def_.qualname for o in based.outcomes for t in o.targets) == ["Base.__setattr__", "Sub.__setattr__"]


def test_a_site_whose_text_names_no_call_says_what_it_calls():
    """``callsites._called`` (``core.view.Hole.called``; tmaeno 2026-12-08, F2): a store's ``__setattr__``, an
    operator's and a ``with``'s dunder, and for class K the names ``Builder._k`` looks up -- a getattr's
    ``__getattribute__``, ``__getattr__``, ``__get__`` and the attribute's name, a dunder's chain and the reflected
    one's, every pickling chain --; a call's text names it: nothing."""
    from bamboo.codemap.core.callsites import _called

    text, found = _read(
        """\
        import copy

        class K:
            def __getattr__(self, name): return 1
            def __eq__(self, other): return True
            def __bool__(self): return True
            def __contains__(self, item): return True
            def __str__(self): return ""
            def __post_init__(self): pass
            def __reduce_ex__(self, protocol): return ()
            def __setattr__(self, name, value): pass
            def __mul__(self, other): return 1
            def __enter__(self): return self
            def __exit__(self, *exc): return False

        def go(k, other):
            k.attr
            k == other
            other in k
            if k: pass
            f"{k}"
            copy.deepcopy(k)
            k.x = 1
            k * 2
            with k: pass
            f(k)
        """
    )

    def called(line_text: str, kind: str) -> list[tuple[str, ...]]:
        return [_called(site) for site in _at(found, text, line_text, kind)]

    assert called("k.attr", "getattr") == [("__get__", "__getattr__", "__getattribute__", "attr")]
    assert called("k == other", "compare:__eq__") == [("__eq__",)]
    assert called("other in k", "contains") == [("__contains__", "__getitem__", "__iter__")]
    assert called("if k: pass", "truth") == [("__bool__", "__len__")]
    assert called('f"{k}"', "format") == [("__format__", "__repr__", "__str__")]
    assert called("copy.deepcopy(k)", "pickle") == [
        ("__copy__", "__deepcopy__", "__getstate__", "__reduce__", "__reduce_ex__")
    ]
    assert called("f(k)", "post_init") == [("__post_init__",)]
    assert called("k.x = 1", "setattr") == [("__setattr__",)]
    assert called("k * 2", "operator:__mul__") == [("__mul__",)]
    assert called("with k: pass", "enter") == [("__enter__",)]
    assert called("with k: pass", "exit") == [("__exit__",)]
    assert called("f(k)", "call") == [()]


def test_a_method_read_off_its_class_is_recorded_via_class(tmp_path):
    """Spec v0.22's Target.via: ``TaskRefinerBase.extractCommon(self, ...)`` -- an imported base's method read off
    the class -- is ``class``; ``self.m(...)`` is ``instance``, the default, not written in the dump; the record reads
    back the same."""
    from bamboo.codemap.core import view
    from bamboo.codemap.core.callsites import site_json as call_site_json

    _builder, found = _built(
        tmp_path,
        base="""\
        class Base:
            def extract(self, task_id, params):
                return task_id
        """,
        sub="""\
        from pkg.base import Base

        class Refiner(Base):
            def run(self, task_id, params):
                Base.extract(self, task_id, params)
                self.extract(task_id, params)
        """,
    )
    (read_off,) = _sites_in(found, "sub", 5)
    (on_self,) = _sites_in(found, "sub", 6)
    assert [t.via for o in read_off.outcomes for t in o.targets] == ["class"]
    assert [t.via for o in on_self.outcomes for t in o.targets] == ["instance"]
    written = [call_site_json(one) for one in (read_off, on_self)]
    assert [t.get("via") for one in written for o in one["outcomes"] for t in o["targets"]] == ["class", None]
    assert [view.call_site_from_json(one) for one in written] == [read_off, on_self]


@pytest.mark.parametrize(("more", "call", "closed"), [
    # the daemons' form: a module imported by a name, whose main runs (R1889)
    ("def main() -> None:\n    pass\n", "importlib.import_module(name).main()", False),
    ("def main() -> None:\n    pass\n", "held.main()", False), ("", "held.main()", True),
    # a module an import names, and an object of a declared class, are none
    ("def getsizeof() -> None:\n    pass\n", "sys.getsizeof(name)", True),
    ("def main() -> None:\n    pass\n", "name.main()", True), ("def main() -> None:\n    pass\n", "sys.main()", True),
    ("def main() -> None:\n    pass\n", "importlib.import_module(name).other()", True),
    ("def main() -> None:\n    pass\n", "sys.modules[name].main()", False),
    ("def main() -> None:\n    pass\n", "given.main()", False), ("", "given.main()", True),
    ("class C:\n    pass\n", "given.C()", False), ("from os import path as main\n", "given.main()", False),
    ("main = print\n", "given.main()", False), ("if True:\n    main = print\n", "given.main()", False),
    ("def g() -> None:\n    global main\n    main = print\n", "given.main()", False),
    # kept in an attribute: by a store, in a class body, by setattr
    ("class C:\n    def f(self) -> None:\n        self.main = print\n", "given.main()", False),
    ("class C:\n    main = print\n", "given.main()", False), ("setattr(C, 'main', print)\n", "given.main()", False),
    ("def g() -> None:\n    class C:\n        main = print\n", "given.main()", False),
    ("object.__setattr__(C, 'main', print)\n", "given.main()", False),
    # by a constant key into a namespace (R1894)
    ("globals()['main'] = print\n", "given.main()", False), ("vars(sys)['main'] = print\n", "given.main()", False),
    ("sys.__dict__['main'] = print\n", "given.main()", False),
    ("vars(sys).update(main=print)\n", "given.main()", False),
    ("globals().update({'main': print})\n", "given.main()", False),
    ("sys.__dict__.setdefault('main', print)\n", "given.main()", False),
    ("held = {}\nheld['main'] = print\nheld.update(main=print)\n", "given.main()", True),
    # a name of a def's own, and one of a call's keyword, are nobody's attribute
    ("def g() -> None:\n    main = print\n", "given.main()", True), ("print(main=1)\n", "given.main()", True),
    ("", "given.__class__()", False), ("", "given.upper()", True),
    ("class C:\n    pass\n", "C().__class__()", False), ("class C:\n    pass\n", "C().upper()", True),
])  # fmt: skip
def test_a_call_on_an_object_nothing_declares_is_closed_only_where_no_name_of_the_corpus_is_called(
        tmp_path: Path, more: str, call: str, closed: bool) -> None:  # fmt: skip
    held = "held = importlib.import_module(name)"
    source = "import importlib\nimport sys\nfrom typing import Any\ndef run(given: Any, name: str) -> None:\n"
    source += f"    {held}\n    {call}\n"
    _builder, found = _built(tmp_path, m=source + more)
    whole = [one for one in _sites_in(found, "m", 6) if one.site.span.end_col == 4 + len(call)]
    (outcome,) = whole[0].outcomes
    if closed:
        assert outcome.closed is not None and outcome.open is None
    else:
        assert outcome.closed is None and outcome.open is not None
