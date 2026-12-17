"""core.byname (R864 2, R865, R868, R870): a method a corpus call reaches by a name computed at run time gets
``implicit:called by name at <path>:<line>, ...``; the receiver's classes are read as a superset, a module receiver is
no method receiver (a loader's ``cls(*args)`` never reaches the every-class fallback), and an exempt definition's
sites are kept apart."""

from __future__ import annotations

import textwrap
from pathlib import Path

from bamboo.codemap.core import byname
from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core.keys import DefKey, Module
from tests.codemap_roots import fixture_roots

PACKAGE = "pkg"

_SOURCE = """\
import importlib

try:
    from outside_lib import Remote
except ImportError:
    pass


class Client:
    def get(self, url):
        return url

    def post(self, url):
        return url


class Handler:
    def run(self, name):
        return getattr(self, f"do_{name}")()

    def do_a(self):
        return 1


class Special(Handler):
    def do_b(self):
        return 2


class Unrelated:
    def other(self):
        return 3


def call(method, url):
    client = Client()
    return getattr(client, method)(url)


def typed(thing, name):
    fn = getattr(thing, name)
    return fn()


def unknown(thing, name):
    return getattr(thing, name)()


def load(module_name, class_name):
    mod = importlib.import_module(module_name)
    for part in module_name.split(".")[1:]:
        mod = getattr(mod, part)
    cls = getattr(mod, class_name)
    return cls()


def far_end(thing, name):
    return getattr(thing, name)()


def remote(name):
    client = Remote()
    return getattr(client, name)()


class Forwarder:
    def __getattr__(self, name):
        def forward(*args):
            return getattr(self.inner, name)(*args)
        return forward
"""


def _index(tmp_path: Path):
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(_SOURCE))
    return calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {})).index


def _module(index) -> Module:
    return next(module for module in index.trees if module.path == f"{PACKAGE}/m.py")


def _line(text: str) -> int:
    return next(i for i, one in enumerate(_SOURCE.splitlines(), start=1) if text in one)


def test_each_receiver_rule_and_the_fallback(tmp_path):
    """A constructor local reaches its class's methods; ``self`` reaches the enclosing class and the classes below it;
    a typed receiver its classes; an unread type every method of every class (named unresolved); a module receiver and
    an exempt definition are kept apart and reach nothing."""
    index = _index(tmp_path)
    module = _module(index)

    def key(qualname: str) -> DefKey:
        return DefKey(module, qualname)

    def receivers(_module: Module, node):
        line = node.lineno
        if line == _line("fn = getattr(thing, name)"):
            return (key("Unrelated"),)
        return None  # unknown() and far_end(): no type read

    found = byname.called_by_name(index, receivers, exempt={key("far_end")})
    at = {name: f"{PACKAGE}/m.py:{_line(text)}" for name, text in (
        ("call", "getattr(client, method)"), ("self", 'getattr(self, f"do_'), ("typed", "fn = getattr(thing, name)"))}
    at["unknown"] = f"{PACKAGE}/m.py:{_line('def unknown') + 1}"
    at["far"] = f"{PACKAGE}/m.py:{_line('def far_end') + 1}"
    assert found.unresolved == [at["unknown"]]
    assert found.exempt == [at["far"]]
    assert found.outside == [f"{PACKAGE}/m.py:{_line('return getattr(client, name)()')}"]  # an outside object
    # a __getattr__ forwarding its own name (a closure's free name too): the caller spelled it; no fallback
    assert found.forwarding == [f"{PACKAGE}/m.py:{_line('return getattr(self.inner, name)(*args)')}"]
    assert found.modules == [f"{PACKAGE}/m.py:{_line('cls = getattr(mod, class_name)')}"]  # the loader: no fallback
    stop = byname.CALLED_BY_NAME
    # every method of every class carries the unresolved site; the rest by their own reach
    assert found.stops[key("Client.get")] == f"{stop} {at['call']}, {at['unknown']}"
    assert found.stops[key("Handler.do_a")] == f"{stop} {at['self']}, {at['unknown']}"
    assert found.stops[key("Special.do_b")] == f"{stop} {at['self']}, {at['unknown']}"  # a class below self's
    assert found.stops[key("Unrelated.other")] == f"{stop} {at['typed']}, {at['unknown']}"


def test_with_every_receiver_read_only_the_reached_methods_stop(tmp_path):
    """The near-miss: with the unknown receiver typed, no fallback fires; Unrelated's method, reached by no site,
    keeps no stop, and a plain function none."""
    index = _index(tmp_path)
    module = _module(index)

    def receivers(_module: Module, node):
        return ()  # outside classes only: no corpus method

    found = byname.called_by_name(index, receivers, exempt={DefKey(module, "far_end")})
    assert found.unresolved == []
    assert DefKey(module, "Unrelated.other") not in found.stops
    assert DefKey(module, "Client.post") in found.stops and DefKey(module, "call") not in found.stops


_BUILT_NAMES = """\
class Prefixed:
    def __getattr__(self, name):
        return getattr(self.inner, "get_" + name)()


class Rebound:
    def __getattr__(self, name):
        name = name.lower()
        return getattr(self.inner, name)()
"""


def test_a_name_built_or_rebound_from_the_parameter_is_no_forwarding(tmp_path):
    """R876 2's near-miss: only the parameter unchanged forwards a spelled name; ``"get_" + name`` and a rebound
    ``name`` are calls by a computed name, read as any other (here no type read: the fallback)."""
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(_BUILT_NAMES)
    index = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {})).index
    found = byname.called_by_name(index, lambda _module, _node: None)
    lines = [i for i, one in enumerate(_BUILT_NAMES.splitlines(), start=1) if "getattr(" in one]
    assert found.forwarding == []
    assert found.unresolved == [f"{PACKAGE}/m.py:{line}" for line in lines]


_R884 = {
    "m.py": """\
from outside_lib import shared_client
from pkg import helpers
from pkg.helpers import helper_obj


class Base:
    def run(self):
        return 1


class Over(Base):
    def run(self):
        return 2


class Alpha:
    def a(self):
        return 1


class Beta:
    def b(self):
        return 2


def twice(flag, name):
    first = Alpha()
    second = Beta()
    if flag:
        fn = getattr(first, name)
    else:
        fn = getattr(second, name)
    return fn()


def typed(base, name):
    return getattr(base, name)()


def via_instance(name):
    return getattr(helper_obj, name)()


def via_module(name):
    return getattr(helpers, name)()


def via_outside(name):
    return getattr(shared_client, name)()


def rebound(obj, name):
    if obj is None:
        obj = Alpha()
    return getattr(obj, name)()


class Holder:
    @staticmethod
    def static(target, name):
        return getattr(target, name)()
""",
    "helpers.py": """\
helper_obj = object()
""",
}


def test_r884_every_assignment_a_declared_type_s_subclasses_imports_staticmethods_and_mixed_bindings(tmp_path):
    """R884: (1) a local assigned from two getattrs takes both receivers' classes, both sites listed; (2a) a typed
    receiver reaches the classes below its type (Over's override); (2b) a from-import is a module only where it names
    a corpus module -- an instance imported is read by its type, an outside one is an outside object; (2c) a
    staticmethod's first parameter is no self; (2d) a local bound by a constructor and otherwise is read by its type."""
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    for name, text in _R884.items():
        (root / name).write_text(text)
    index = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {})).index
    module = next(one for one in index.trees if one.path == f"{PACKAGE}/m.py")
    lines = _R884["m.py"].splitlines()

    def at(text: str) -> str:
        return f"{PACKAGE}/m.py:{next(i for i, one in enumerate(lines, start=1) if text in one)}"

    def key(qualname: str) -> DefKey:
        return DefKey(module, qualname)

    def receivers(_module: Module, node):
        if node.lineno == int(at("return getattr(base, name)()").rsplit(":", 1)[1]):
            return (key("Base"),)
        if node.lineno == int(at("return getattr(helper_obj, name)()").rsplit(":", 1)[1]):
            return (key("Beta"),)
        return None

    found = byname.called_by_name(index, receivers)
    stop = byname.CALLED_BY_NAME
    first, second = at("fn = getattr(first, name)"), at("fn = getattr(second, name)")
    typed, instance = at("return getattr(base, name)()"), at("return getattr(helper_obj, name)()")
    assert first in found.sites and second in found.sites  # (1)
    assert found.stops[key("Alpha.a")].startswith(stop) and first in found.stops[key("Alpha.a")]
    assert second in found.stops[key("Beta.b")] and instance in found.stops[key("Beta.b")]  # (1), (2b) by its type
    assert typed in found.stops[key("Over.run")]  # (2a)
    assert found.modules == [at("return getattr(helpers, name)()")]  # (2b) a corpus module
    assert found.outside == [at("return getattr(shared_client, name)()")]  # (2b) from outside
    assert found.unresolved == sorted([at("return getattr(obj, name)()"), at("return getattr(target, name)()")],
                                      key=lambda one: int(one.rsplit(":", 1)[1]))  # (2d), (2c)  # fmt: skip


_R885 = """\
class Other:
    def go(self):
        return 1


handler2 = Other()


def a(n):
    import json as handler2
    return getattr(handler2, n)()


def b(n):
    return getattr(handler2, n)()
"""


def test_a_function_local_import_is_that_function_s_alone(tmp_path):
    """R885: a function-local ``import json as handler2`` makes the name a module in a() alone; in b() handler2 is the
    module-level ``Other()``, read by its type, and Other.go gets the stop.  A module-level name with a binding other
    than an import is neither a module nor an outside name."""
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(_R885)
    index = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {})).index
    module = next(one for one in index.trees if one.path == f"{PACKAGE}/m.py")
    lines = _R885.splitlines()
    in_a = f"{PACKAGE}/m.py:{lines.index('    return getattr(handler2, n)()') + 1}"
    in_b = f"{PACKAGE}/m.py:{len(lines)}"

    def receivers(_module: Module, node):
        return (DefKey(module, "Other"),)

    found = byname.called_by_name(index, receivers)
    assert found.modules == [in_a]
    assert found.sites == [in_b] and in_b in found.stops[DefKey(module, "Other.go")]
