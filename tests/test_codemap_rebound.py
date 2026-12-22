"""core.rebound and the resolver (the auditor's R521 / R522): a module's global another file stores -- JEDI's
`DBProxyPool.DBProxy = JediDBProxy` (a module through which a class is built) and `TaskBuffer.DBProxyPool = ...`
(a class built by name) -- is one more binding of it, so a constructor through it also runs the stored class's
__init__, in every process; a store not read leaves the call open; a function's `global` store is counted too."""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import rebound as RB
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.keys import Module
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"

_BASE = """\
class Proxy:
    def __init__(self):
        self.ready = True
"""
_JEDI = """\
from pkg import base


class Proxy(base.Proxy):
    def __init__(self):
        base.Proxy.__init__(self)
"""
_POOL = """\
from pkg import base as impl
from pkg.base import Proxy


def make():
    return impl.Proxy()


def build():
    return Proxy()
"""
_SWAP = """\
from pkg import jedi, pool

pool.impl = jedi
pool.Proxy = jedi.Proxy
"""
_FILES = {"base.py": _BASE, "jedi.py": _JEDI, "pool.py": _POOL}


def _sites(root: Path, files: dict[str, str]):
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    for name, source in files.items():
        (root / name).write_text(textwrap.dedent(source))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    trees = list(calls.index.trees.items())
    stores = RB.module_stores(trees, [module.path for module, _ in trees], [module for module, _ in trees])
    calls.set_rebound(stores)
    return stores, Builder(calls, calls.index).build()


def _at(found, path: str, text: str, source: str) -> list:  # type: ignore[no-untyped-def]
    line = next(i for i, one in enumerate(textwrap.dedent(source).splitlines(), start=1) if text in one)
    (site,) = [one for one in found if one.site.span.module.path == path and one.site.span.line == line]
    return [(sorted({(t.def_.module.path, t.def_.qualname) for t in o.targets}), o.placing) for o in site.outcomes]


def test_a_constructor_through_a_rebound_module_or_class_also_runs_the_stored_class_s_init(tmp_path: Path):
    stores, found = _sites(tmp_path / PACKAGE, {**_FILES, "swap.py": _SWAP})
    assert [(one.form, one.target, one.name) for one in stores] == [
        ("attribute store", "pkg/pool.py", "impl"), ("attribute store", "pkg/pool.py", "Proxy")]  # fmt: skip
    both = [("pkg/base.py", "Proxy.__init__"), ("pkg/jedi.py", "Proxy.__init__")]
    assert _at(found, "pkg/pool.py", "return impl.Proxy()", _POOL) == [(both, None)]  # through a module
    assert _at(found, "pkg/pool.py", "return Proxy()", _POOL) == [(both, None)]  # by name


def test_without_the_store_the_constructor_runs_its_own_class_alone(tmp_path: Path):
    """The control."""
    _stores, found = _sites(tmp_path / PACKAGE, _FILES)
    alone = [("pkg/base.py", "Proxy.__init__")]
    assert _at(found, "pkg/pool.py", "return impl.Proxy()", _POOL) == [(alone, None)]
    assert _at(found, "pkg/pool.py", "return Proxy()", _POOL) == [(alone, None)]


def test_a_store_not_read_leaves_the_call_open(tmp_path: Path):
    swap = "from pkg import pool\n\n\ndef rebind(name, value):\n    setattr(pool, name, value)\n"
    _stores, found = _sites(tmp_path / PACKAGE, {**_FILES, "swap.py": swap})
    for text in ("return impl.Proxy()", "return Proxy()"):
        assert _at(found, "pkg/pool.py", text, _POOL) == [([("pkg/base.py", "Proxy.__init__")], "open")], text


def test_a_function_s_global_store_is_a_store_of_its_module_s_own_global():
    """R522: `global X; X = v` in a function is no module binding otherwise; augmented, its value is unread."""
    source = textwrap.dedent("""\
        import logging
        _logger = None


        def init():
            global _logger
            _logger = logging.getLogger("x")


        def bump():
            global count
            count += 1


        def local():
            _logger = 3
    """)
    here = Module(FIXTURE, "pkg/g.py")
    found = RB.module_stores([(here, ast.parse(source))], ["pkg/g.py"], [here])
    assert [(one.line, one.form, one.target, one.name, one.value is not None) for one in found] == [
        (7, "global store", "pkg/g.py", "_logger", True), (12, "global store", "pkg/g.py", "count", False)]  # fmt: skip


_AB = """\
class A:
    def __init__(self):
        pass


class B:
    def __init__(self):
        pass
"""
_GLOBAL = """\
from pkg.ab import A, B

X = A


def setup():
    global X
    X = B
    return X()


def nested():
    global X

    def inner():
        return X()

    return inner


def other():
    return X()


def own():
    X = B
    return X()
"""


def _called_in(found, func: str) -> list:  # type: ignore[no-untyped-def]
    """The outcomes of the first ``X()`` after ``def func(`` in _GLOBAL."""
    lines = textwrap.dedent(_GLOBAL).splitlines()
    start = next(i for i, one in enumerate(lines) if one.lstrip().startswith(f"def {func}("))
    at = next(i for i in range(start, len(lines)) if lines[i].endswith("X()")) + 1
    (site,) = [one for one in found if one.site.span.module.path == "pkg/g.py" and one.site.span.line == at]
    return [(sorted({(t.def_.module.path, t.def_.qualname) for t in o.targets}), o.placing) for o in site.outcomes]


@pytest.mark.parametrize("func", ["setup", "inner", "other"])
def test_a_call_through_a_global_a_function_stores_lands_at_every_binding(func: str, tmp_path: Path):
    """A name a function declares ``global`` is the module's there and in what it nests: a call through it, in the
    storing function too, lands where the module's binding and the store do."""
    _stores, found = _sites(tmp_path / PACKAGE, {"ab.py": _AB, "g.py": _GLOBAL})
    assert _called_in(found, func) == [([("pkg/ab.py", "A.__init__"), ("pkg/ab.py", "B.__init__")], None)]


def test_a_function_s_own_binding_is_not_the_global(tmp_path: Path):
    """The control: a function that binds the name without ``global`` calls its own binding."""
    _stores, found = _sites(tmp_path / PACKAGE, {"ab.py": _AB, "g.py": _GLOBAL})
    assert _called_in(found, "own") == [([("pkg/ab.py", "B.__init__")], None)]


@pytest.mark.parametrize("name", ["impl", "Proxy"])
def test_the_census_names_each_rebound_global(name: str, tmp_path: Path):
    stores, _found = _sites(tmp_path / PACKAGE, {**_FILES, "swap.py": _SWAP})
    (one,) = [store for store in stores if store.name == name]
    assert one.module.path == "pkg/swap.py" and one.node is not None and one.value is not None


_USER = """\
import pkg.pool
from pkg import pool
from pkg.pool import Proxy, impl


def by_from_import():
    return Proxy()


def by_chain():
    return pkg.pool.Proxy()


def by_member():
    return pool.Proxy()


def module_by_from_import():
    return impl.Proxy()


def module_by_chain():
    return pkg.pool.impl.Proxy()


def module_by_member():
    return pool.impl.Proxy()
"""


def _user(found, func: str) -> list:  # type: ignore[no-untyped-def]
    lines = _USER.splitlines()
    at = lines.index(f"def {func}():") + 2
    (site,) = [one for one in found if one.site.span.module.path == "pkg/user.py" and one.site.span.line == at]
    return [(sorted({(t.def_.module.path, t.def_.qualname) for t in o.targets}), o.placing) for o in site.outcomes]


@pytest.mark.parametrize("func", ["by_from_import", "by_chain", "by_member"])
def test_a_rebound_global_read_by_a_from_import_or_a_chain_lands_at_both(func: str, tmp_path: Path):
    """R523: the stores into (M, X) apply wherever the call reaches M's global X -- a from-import copy of it (which
    copies the stored value where the storing file ran first), a dotted chain, a module member; the control alone."""
    _stores, found = _sites(tmp_path / "swap" / PACKAGE, {**_FILES, "swap.py": _SWAP, "user.py": _USER})
    assert _user(found, func) == [([("pkg/base.py", "Proxy.__init__"), ("pkg/jedi.py", "Proxy.__init__")], None)]
    _stores, alone = _sites(tmp_path / "control" / PACKAGE, {**_FILES, "user.py": _USER})
    assert _user(alone, func) == [([("pkg/base.py", "Proxy.__init__")], None)]


@pytest.mark.parametrize("func", ["module_by_from_import", "module_by_chain", "module_by_member"])
def test_a_module_held_by_another_module_s_global_is_not_placed_with_or_without_the_store(func: str, tmp_path: Path):
    """The boundary: a module reached through another module's global (``from pool import impl``, ``pool.impl``) is
    no module the resolver names, so the call is unplaced -- open, never the old module's member alone."""
    for files in ({**_FILES, "swap.py": _SWAP, "user.py": _USER}, {**_FILES, "user.py": _USER}):
        _stores, found = _sites(tmp_path / str(len(files)) / PACKAGE, files)
        ((targets, placing),) = _user(found, func)
        assert targets == [] and placing is not None


def test_loop_and_with_targets_and_every_global_binding_are_counted():
    """R533: a for / with / comprehension target on a corpus module (tuple forms too) is a store with its value unread;
    in a function declaring ``global X``, every own binding of X is a "global store" -- read for an assignment or a
    walrus, unread for a loop or with target, an import, a def or class.  A comprehension's own name is no store."""
    source = textwrap.dedent("""\
        from pkg import m


        def loops(xs, pairs, f):
            for m.a in xs:
                pass
            for m.b, other in pairs:
                pass
            with f() as m.c:
                pass
            with f() as (m.d, other):
                pass
            return [0 for m.e in xs]


        def rebinds(xs, f):
            global X
            for X in xs:
                pass
            with f() as X:
                pass
            (X := 1)
            import os as X
            def X():
                pass
            return [X for X in xs]


        m.f = 1
        setattr(m, "g", 2)
        m.__dict__["h"] = 3
    """)
    here = Module(FIXTURE, "pkg/n.py")
    found = RB.module_stores([(here, ast.parse(source))], ["pkg/m.py", "pkg/n.py"], [here])
    assert sorted((one.line, one.form, one.target, one.name, one.value is not None) for one in found) == [
        (5, "loop or with target", "pkg/m.py", "a", False), (7, "loop or with target", "pkg/m.py", "b", False),
        (9, "loop or with target", "pkg/m.py", "c", False), (11, "loop or with target", "pkg/m.py", "d", False),
        (13, "loop or with target", "pkg/m.py", "e", False),
        (18, "global store", "pkg/n.py", "X", False), (20, "global store", "pkg/n.py", "X", False),
        (22, "global store", "pkg/n.py", "X", True), (23, "global store", "pkg/n.py", "X", False),
        (24, "global store", "pkg/n.py", "X", False),
        (29, "attribute store", "pkg/m.py", "f", True), (30, "setattr", "pkg/m.py", "g", True),
        (31, "dict store", "pkg/m.py", "h", True),
    ]  # fmt: skip
    assert {one.form for one in found} == set(RB.MODULE_STORE_FORMS)  # every form, the stamp's list


def test_a_loop_target_on_a_module_leaves_a_call_through_it_open(tmp_path: Path):
    """R533: the stored value is not read, so a constructor through the global is open with its own target kept."""
    swap = "from pkg import pool\n\n\ndef rebind(classes):\n    for pool.Proxy in classes:\n        pass\n"
    _stores, found = _sites(tmp_path / PACKAGE, {**_FILES, "swap.py": swap})
    assert _at(found, "pkg/pool.py", "return Proxy()", _POOL) == [([("pkg/base.py", "Proxy.__init__")], "open")]


@pytest.mark.parametrize(("use", "said"), [
    ("globals()['h'] = 1", [("h", True)]), ("globals()['h'], x = made()", [("h", False)]),
    ("globals()[name] = 1", [(None, True)]), ("globals().update(more)", [(None, False)]),
    ("keep = globals()", [(None, False)]), ("del globals()['h']", [(None, False)]),
    ("def f():\n    globals()['h'] = 1", [("h", True)]), ("vars()['h'] = 1", [("h", True)]),
    ("def f():\n    locals()['h'] = 1", []),  # a function's own
    ("print(globals()['h'], 'h' in globals(), globals().get('h'))", []), ("eval(text, globals(), {})", []),
])  # fmt: skip
def test_a_store_through_the_file_s_own_globals_is_a_store_of_its_global(use: str, said: list) -> None:
    here = Module(FIXTURE, "pkg/m.py")
    found = RB.module_stores([(here, ast.parse(use + "\n"))], ["pkg/m.py"], [here])
    assert [(one.name, one.value is not None) for one in found] == said
    assert all(one.form == RB.GLOBAL_STORE and one.target == "pkg/m.py" for one in found)


@pytest.mark.parametrize(("store", "refused"), [
    ("base.range = list\n", True), ("setattr(base, 'str', repr)\n", True), ("base.__dict__['len'] = max\n", True),
    ("def f(name, value):\n    setattr(base, name, value)\n", True),  # a name not read may be any
    ("base.ranges = list\n", False), ("base.Proxy = object\n", False),
])  # fmt: skip
def test_a_store_under_a_builtin_s_name_from_another_file_refuses_the_build(store: str, refused: bool) -> None:
    """R1790 2: what reads ``range`` as Python's looks at its own file alone."""
    trees = [(Module(FIXTURE, "pkg/base.py"), ast.parse(_BASE)),
             (Module(FIXTURE, "pkg/other.py"), ast.parse("from pkg import base\n" + store))]  # fmt: skip
    found = RB.module_stores(trees, ["pkg/base.py", "pkg/other.py"], [one for one, _tree in trees])
    assert found
    if refused:
        with pytest.raises(RB.BuiltinRebound):
            RB.refuse_builtins(found)
    else:
        RB.refuse_builtins(found)
