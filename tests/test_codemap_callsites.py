"""The sites of ``bamboo.codemap.core.callsites`` read from the source: each with its key and the scope Python runs it
in (spec v0.8 2.1; design p216 5.1)."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core.callsites import (
    Builder,
    Outcome,
    Target,
    build_index,
    defined_methods,
    sites,
)
from bamboo.codemap.core.corpus import read_modules
from bamboo.codemap.core.keys import ClassBody, Corpus, DefKey, Module, ModuleBody

CORPUS = Corpus("panda", "panda-server")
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
    calls = calls_mod.Calls(calls_mod.Types({PACKAGE: root}, {}))
    builder = Builder(calls, build_index(calls.types))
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
    started = Target(_key("threads", "WorkerThread.run"), (_key("gen", "JobGeneratorThread"),), "thread")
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
    calls = calls_mod.Calls(calls_mod.Types({PACKAGE: root}, {}))

    def broken(*args, **kwargs):
        raise KeyError("x")

    monkeypatch.setattr(calls, "callees", broken)
    found = Builder(calls, build_index(calls.types)).build()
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
    assert _closed(at[21][0]) == ("assumption", "builtin_dunder_unchecked", "assume:builtin-dunder-unchecked")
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
    calls = calls_mod.Calls(calls_mod.Types({PACKAGE: root}, {}))

    def leaves(file, func, call, placed):
        if call.func.attr == "execute":
            return "database", panda_closing.DRIVER_TALKS_ONLY_TO_DB
        return "hole", "the statement is not read"

    found = Builder(calls, build_index(calls.types), leaves, panda_closing.database_rule).build()
    assert _closed(_sites_in(found, "m", 2)[0]) == ("assumption", "driver_talks_only_to_db", "name:cur")
    assert _closed(_sites_in(found, "m", 3)[0]) == ("open", "statement-not-read")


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
    assert _ways(found, 21) == [("work", "thread", None, None)]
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
    calls = calls_mod.Calls(calls_mod.Types({PACKAGE: root}, {}))
    tree = calls.types.tree(f"{PACKAGE}/m.py")
    send = tree.body[1].body[0].value
    sends = [(f"{PACKAGE}/m.py", send, tree.body[2], "v1 job/submit")]
    found = Builder(calls, build_index(calls.types), sends=sends).build()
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
    plugin.prepare(tmp_path)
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
    calls = calls_mod.Calls(calls_mod.Types({PACKAGE: root}, {}))
    monkeypatch.setattr(calls, "callees", lambda *args, **kwargs: calls_mod.Placed((), ""))
    builder = Builder(calls, build_index(calls.types))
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

def go():
    WithNew()
    ChildOfNew()
    Metaed()
    OutsideWithNew()
    Plain()
"""


def test_a_class_built_through_a_corpus_new_or_metaclass_is_closed_by_no_init_rule(tmp_path):
    # tmaeno, 2026-12-06: object-init, dataclass-init and outside-init do not close a class whose construction runs a
    # corpus __new__ or a corpus metaclass's __call__; step 6 names those as targets.
    builder, found = _built(tmp_path, m=_CONSTRUCTS)
    held = ("open", "no-init-in-corpus")
    expected = {
        "WithNew()": held,
        "ChildOfNew()": held,
        "Metaed()": held,
        "OutsideWithNew()": held,
        "Plain()": ("premise", "object_init_runs_nothing", "python:object-init"),
    }
    got = {call: _closed(_sites_in(found, "m", _line(_CONSTRUCTS, call))[0]) for call in expected}
    assert got == expected
    assert builder.report["construct-through-corpus-open"] == 4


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
    # A limit until step 6: the resolver reads a class body's names as its module's, so a name the body binds is
    # undeclared there.
    (made,) = _sites_in(found, "m", _line(_MODULE_TOP, "made.run()"))
    assert _closed(made) == ("open", "receiver-undeclared")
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
    calls = calls_mod.Calls(calls_mod.Types({PACKAGE: root}, {}))

    def leaves(file, func, call, placed):
        named = getattr(call.func, "attr", None) == "run_sql"
        return ("hole", f"{reach.HOLE_STATEMENT_NOT_READ}: unread") if named else None

    first, second = _line(_DEFERRED, 'cur.run_sql(sqls["job"])'), _line(_DEFERRED, 'cur.run_sql(sqls["file"])')
    late = {(f"{PACKAGE}/m.py", first): panda_closing.RUNNER_RUNS_CALLEES_SQL}
    found = Builder(calls, build_index(calls.types), leaves, panda_closing.database_rule, (), late).build()
    callees = ("assumption", "runner_runs_callees_sql", "panda:sql-runner:run_sql")
    assert _closed(_sites_in(found, "m", first)[0]) == callees
    assert _closed(_sites_in(found, "m", second)[0]) == ("open", "statement-not-read")


# --- carried to step 6 (tmaeno, 2026-12-06): each fails today; strict, so step 6 cannot pass the suite while one is
# left (a fixed item passes its test, and a strict xfail that passes fails the suite until its mark is removed) ---


def _step6(reason: str) -> pytest.MarkDecorator:
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"carried to step 6: {reason}")


def _chain(deep: bool) -> str:
    lines = ["import json", "", "def go():", "    a0 = json.loads('{}')"]
    lines += [f"    a{number} = a{number - 1}" for number in range(1, 17)]
    lines += ["    a16.foo()"] if deep else []
    return "\n".join([*lines, "    a6.foo()", ""])


@_step6("a receiver's kind from mypy's type, not reach._Receivers, whose memo keeps a depth-cut answer")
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


@_step6("builtin_dunder_unchecked replaced by a per-site check with mypy's types (design 5.2.1 row 2)")
def test_step6_a_builtin_that_runs_a_dunder_is_checked_per_site(tmp_path):
    _builder, found = _built(tmp_path, m=_SIZED)
    names = {outcome.closed.name for one in found for outcome in one.outcomes if outcome.closed}
    reached = {target.def_ for one in found for outcome in one.outcomes for target in outcome.targets}
    assert "builtin_dunder_unchecked" not in names
    assert _key("m", "Sized.__len__") in reached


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


@_step6("a class called runs a corpus __new__ and a corpus metaclass's __call__ (p216 4.4's 'a class called' row)")
def test_step6_a_class_called_names_its_new_and_its_metaclass_call(tmp_path):
    _builder, found = _built(tmp_path, m=_CONSTRUCTED)

    def reached(call: str) -> set[DefKey]:
        (site,) = _sites_in(found, "m", _line(_CONSTRUCTED, call))
        return {target.def_ for outcome in site.outcomes for target in outcome.targets}

    assert _key("m", "WithNew.__new__") in reached("WithNew()")
    assert _key("m", "Meta.__call__") in reached("Metaed()")


@_step6("a class body's own names read as the class body binds them, not as its module's")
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


@_step6("the class-K implicit kinds (design 11: getattr, compare, contains, truth, format, pickle, post_init, del)")
def test_step6_an_in_test_on_a_corpus_class_is_a_contains_site(tmp_path):
    _builder, found = _built(tmp_path, m=_CONTAINS)
    sites = _sites_in(found, "m", _line(_CONTAINS, "return 1 in box"), "contains")
    assert [target.def_ for one in sites for outcome in one.outcomes for target in outcome.targets] == [
        _key("m", "Box.__contains__")
    ]


_OVERRIDE = """\
import logging

class Handler(logging.Handler):
    def emit(self, record):
        pass

def go(logger: logging.Logger):
    logger.addHandler(Handler())
"""


@_step6("design 5.2.2: an outside base calls the corpus override (python:override-handed / -inherited)")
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


@_step6("a call in a branch mypy finds unreachable from the annotations carries a reason of its own (P1 then)")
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
