"""core.lookups: the eight-form census (M2a premise work, design d1 section 1)."""

from __future__ import annotations

import ast

from bamboo.codemap.core import lookups as L
from bamboo.codemap.core.keys import Module
from bamboo.codemap.core.view import lookup_sites
from tests.codemap_roots import FIXTURE

_SOURCE = '''
import importlib
import pickle
import copy
import dataclasses
import inspect
import sys
from operator import attrgetter

from pkg.other import Plugin


class Local:
    pass


REGISTRY = {"a": Local, "b": Plugin}


def by_getattr(obj, name):
    return getattr(obj, name)                      # getattr


def by_attrgetter(name):
    return attrgetter(name)                        # getattr


def by_constant(obj):
    return getattr(obj, "x")                       # no hit: a constant name


def by_import(path):
    return importlib.import_module(path)           # import


def by_namespace(name):
    return globals()[name]                         # registry (namespace)


def by_store(target, key, value):
    target.__dict__[key] = value                   # registry (store)


def by_registry(key):
    return REGISTRY[key]                           # registry (subscript)


def by_registry_get(key):
    return REGISTRY.get(key)                       # registry (get)


def by_eval(text):
    return eval(text)                              # eval


def by_unpickle(data):
    return pickle.loads(data)                      # unpickle


def by_class_call(obj):
    return type(obj)()                             # class-call


def by_dunder_class(obj):
    return obj.__class__()                         # class-call


def by_scan(module):
    return inspect.getmembers(module)              # scan


def by_copy(obj):
    return copy.deepcopy(obj)                      # stdlib-copy


def by_replace(obj):
    return dataclasses.replace(obj)                # stdlib-copy
'''

_WALKED = '''
import sys


def configure(name):
    return sys.modules[name]                       # registry (namespace), walked past
'''


def _module(path: str) -> Module:
    return Module(FIXTURE, path)


def _lines(source: str, marker: str) -> list[int]:
    return [i for i, line in enumerate(source.splitlines(), 1) if line.rstrip().endswith(marker)]


def test_every_form_is_found_and_named_by_its_line() -> None:
    corpus = {_module("pkg/m.py"): ast.parse(_SOURCE)}
    found = L.census(corpus)
    by_line = {}
    for one in found.sites:
        by_line.setdefault(one.line, set()).add((one.form, one.note))
    for marker, form in (("# getattr", L.GETATTR), ("# import", L.IMPORT), ("# eval", L.EVAL),
                         ("# unpickle", L.UNPICKLE), ("# class-call", L.CLASS_CALL), ("# scan", L.SCAN),
                         ("# stdlib-copy", L.STDLIB_COPY)):  # fmt: skip
        lines = _lines(_SOURCE, marker)
        assert lines, marker
        for line in lines:
            assert form in {f for f, _n in by_line.get(line, set())}, (marker, line)
    for marker, note in (("# registry (namespace)", "namespace"), ("# registry (store)", "store"),
                         ("# registry (subscript)", "subscript"), ("# registry (get)", "get")):  # fmt: skip
        (line,) = _lines(_SOURCE, marker)
        assert (L.REGISTRY, note) in by_line.get(line, set()), marker
    (constant,) = _lines(_SOURCE, "# no hit: a constant name")
    assert constant not in by_line
    assert found.unread == ()
    counts = found.by_form()
    assert set(counts) == set(L.FORMS) and all(counts[form] >= 1 for form in L.FORMS)


def test_a_form_with_no_hit_is_still_counted() -> None:
    found = L.census({_module("pkg/plain.py"): ast.parse("def f(x):\n    return x + 1\n")})
    assert found.sites == () and found.by_form() == dict.fromkeys(L.FORMS, 0)


def test_walked_past_files_are_read_and_an_unparsed_one_is_unread() -> None:
    corpus = {_module("pkg/m.py"): ast.parse("def f():\n    return 1\n")}
    walked = [(_module("lib/conf.py"), ast.parse(_WALKED)), (_module("lib/broken.py"), None)]
    found = L.census(corpus, walked)
    (hit,) = found.sites
    assert hit.walked_past and hit.form == L.REGISTRY and hit.site == "lib/conf.py:6"
    assert found.unread == ("lib/broken.py",)


def test_test_modules_are_left_out_as_the_build_leaves_them() -> None:
    corpus = {_module("pkg/tests/test_m.py"): ast.parse("def f(o, n):\n    return getattr(o, n)\n")}
    assert L.census(corpus).sites == ()


_IMPORTED = '''
import builtins
import imp
import inspect
import operator
import pickle as p
import sys
from copy import deepcopy
from pickle import loads


def by_alias(data):
    return p.loads(data)                           # unpickle via alias


def by_from_import(data):
    return loads(data)                             # unpickle via from-import


def by_from_copy(obj):
    return deepcopy(obj)                           # stdlib-copy via from-import


def by_two_steps(error, text):
    kind = type(error)                             # class-call bound to a name
    raise kind(text)


def by_namespace_get(name):
    return globals().get(name)                     # registry by get


def by_modules_get(name):
    return sys.modules.get(name)                   # registry by sys.modules get


def by_namespace_items():
    return globals().items()                       # scan of globals


def by_methodcaller(name):
    return operator.methodcaller(name)             # getattr by methodcaller


def by_static(obj, name):
    return inspect.getattr_static(obj, name)       # getattr static


def by_imp(name, path):
    return imp.load_source(name, path)             # import by imp


def by_builtins_eval(text):
    return builtins.eval(text)                     # eval by builtins
'''

_DECORATED = '''
REGISTRY = {}


def register(key):
    def wrap(cls):
        REGISTRY[key] = cls
        return cls
    return wrap


def make(key):
    return REGISTRY[key]()
'''


def test_imports_resolve_callees_and_the_wider_forms_are_hit() -> None:
    """R991: a callee is matched by the dotted name its module's imports resolve it to, a class of an object bound
    to a name is a class-call, and a namespace's get / items, methodcaller, getattr_static, imp and builtins.eval are
    hit."""
    found = L.census({_module("pkg/i.py"): ast.parse(_IMPORTED)})
    by_line = {}
    for one in found.sites:
        by_line.setdefault(one.line, set()).add(one.form)
    for marker, form in (("# unpickle via alias", L.UNPICKLE), ("# unpickle via from-import", L.UNPICKLE),
                         ("# stdlib-copy via from-import", L.STDLIB_COPY),
                         ("# class-call bound to a name", L.CLASS_CALL),
                         ("# registry by get", L.REGISTRY), ("# registry by sys.modules get", L.REGISTRY),
                         ("# scan of globals", L.SCAN), ("# getattr by methodcaller", L.GETATTR),
                         ("# getattr static", L.GETATTR), ("# import by imp", L.IMPORT),
                         ("# eval by builtins", L.EVAL)):  # fmt: skip
        (line,) = _lines(_IMPORTED, marker)
        assert form in by_line.get(line, set()), marker


def test_a_registry_filled_by_a_decorator_is_not_a_holder() -> None:
    """The stated limit (R991): a container filled from a parameter names no class where it is filled, so its read is
    not a registry hit; the pins' registries of that shape are filled from census sites and inherit their bounds."""
    found = L.census({_module("pkg/d.py"): ast.parse(_DECORATED)})
    assert [one for one in found.sites if one.form == L.REGISTRY] == []


def test_the_census_holds_every_site_the_old_census_lists() -> None:
    """Control (W1): every site core.view.lookup_sites lists is hit by a form of the census."""
    trees = {_module("pkg/m.py"): ast.parse(_SOURCE), _module("pkg/w.py"): ast.parse(_WALKED)}
    old = set(lookup_sites(trees))
    new = {one.site for one in L.census(trees).sites}
    assert old and old <= new


_CLASS_OF = '''
import logging

logger = logging.getLogger(__name__)


def uses(obj, other):
    if type(obj) == type(other):                   # no hit
        pass
    name = type(obj).__name__                      # no hit
    text = f"{type(obj)} {obj.__class__}"          # no hit
    logger.info("%s", type(obj))                   # no hit
    line = "%s" % type(obj)                        # no hit
    pair = "%s %s" % (obj, type(obj))              # no hit
    shown = "{}".format(obj.__class__)             # no hit
    same = isinstance(other, type(obj))            # no hit
    made = type(obj)(1)                            # hit: called
    kind = obj.__class__                           # hit: bound to a name
    again = type(obj).make(2)                      # hit: attribute called
    handed = build(type(obj))                      # hit: passed on
    kinds = [type(obj)]                            # hit: in List
    return type(obj)                               # hit: returned
'''


def test_a_class_of_an_object_is_hit_unless_only_compared_read_or_formatted() -> None:
    """R992 1: every ``type(x)`` / ``x.__class__`` is a class-call site, but where it is only compared, read for an
    attribute that is not called, formatted or tested by isinstance; each hit is noted by its use."""
    found = L.census({_module("pkg/c.py"): ast.parse(_CLASS_OF)})
    by_line = {}
    for one in found.sites:
        by_line.setdefault(one.line, set()).add((one.form, one.note))
    for line in _lines(_CLASS_OF, "# no hit"):
        assert line not in by_line, line
    lines = _CLASS_OF.splitlines()
    hits = [(i, text.rsplit("# hit: ", 1)[1].strip()) for i, text in enumerate(lines, 1) if "# hit: " in text]
    assert len(hits) == 6
    for line, note in hits:
        assert by_line.get(line) == {(L.CLASS_CALL, note)}, (line, note, by_line.get(line))


_TOOLS = '''
from pickle import loads
from copy import deepcopy as dc
'''
_SHIM = '''
from .tools import loads
'''
_USE = '''
from ..shim import loads
from pkg import tools
from pkg.tools import dc
from pkg.loop_a import spun


def by_relative_chain(data):
    return loads(data)                             # unpickle through two corpus modules


def by_module_attribute(data):
    return tools.loads(data)                       # unpickle through a module attribute


def by_alias_chain(obj):
    return dc(obj)                                 # stdlib-copy through a corpus module


def by_a_cycle(obj):
    return spun(obj)                               # no hit: a cycle ends
'''


def test_names_imported_through_corpus_modules_are_followed() -> None:
    """R992 2: a name a module reaches through a corpus module (a from-import, relative too, or a module attribute)
    is followed through that module's own imports, transitively, to the library name it stands for; a cycle of
    corpus modules ends."""
    corpus = {_module("pkg/__init__.py"): ast.parse(""), _module("pkg/tools.py"): ast.parse(_TOOLS),
              _module("pkg/shim.py"): ast.parse(_SHIM), _module("pkg/sub/__init__.py"): ast.parse(""),
              _module("pkg/sub/use.py"): ast.parse(_USE),
              _module("pkg/loop_a.py"): ast.parse("from pkg.loop_b import spun\n"),
              _module("pkg/loop_b.py"): ast.parse("from pkg.loop_a import spun\n")}  # fmt: skip
    found = L.census(corpus)
    used = {(one.line, one.form, one.note) for one in found.sites if one.module.path == "pkg/sub/use.py"}
    (relative,) = _lines(_USE, "# unpickle through two corpus modules")
    (attribute,) = _lines(_USE, "# unpickle through a module attribute")
    (alias,) = _lines(_USE, "# stdlib-copy through a corpus module")
    assert used == {(relative, L.UNPICKLE, "pickle.loads"), (attribute, L.UNPICKLE, "pickle.loads"),
                    (alias, L.STDLIB_COPY, "copy.deepcopy")}  # fmt: skip


_REFERENCED = '''
import copy
import functools
import logging.config
import pickle
import pydoc
from typing import Optional


def by_alias(obj):
    dc = copy.deepcopy                             # referenced stdlib-copy
    return dc(obj)


loads = pickle.loads                               # referenced unpickle


def by_partial(obj):
    return functools.partial(getattr, obj)         # referenced getattr


def by_map(items):
    return list(map(copy.deepcopy, items))         # referenced stdlib-copy


def by_config(config):
    logging.config.dictConfig(config)              # import by a handed name


def by_locate(path):
    return pydoc.locate(path)                      # import by a handed name


class Meta(type):                                  # no hit: a base
    pass


def not_values(kind: type, item: Optional[type] = None) -> type:   # no hit: annotations
    if isinstance(item, type) or kind is type:     # no hit: tested and compared
        return kind
    return kind
'''


def test_a_forms_callee_taken_as_a_value_and_the_name_importers_are_hit() -> None:
    """R995: a form's callee taken as a value is a site of its form, noted "referenced"; R998: an outside importer by a
    handed name is an import site whatever its argument; a base, an annotation, an isinstance argument and a
    comparison's operand are no value handed on."""
    found = L.census({_module("pkg/r.py"): ast.parse(_REFERENCED)})
    by_line = {}
    for one in found.sites:
        by_line.setdefault(one.line, set()).add((one.form, one.note))
    for marker, form in (("# referenced stdlib-copy", L.STDLIB_COPY), ("# referenced unpickle", L.UNPICKLE),
                         ("# referenced getattr", L.GETATTR)):  # fmt: skip
        for line in _lines(_REFERENCED, marker):
            assert (form, "referenced") in by_line.get(line, set()), (marker, line)
    for line, callee in zip(_lines(_REFERENCED, "# import by a handed name"),
                            ("logging.config.dictConfig", "pydoc.locate")):  # fmt: skip
        assert by_line.get(line) == {(L.IMPORT, callee)}, (line, by_line.get(line))
    for marker in ("# no hit: a base", "# no hit: annotations", "# no hit: tested and compared"):
        (line,) = _lines(_REFERENCED, marker)
        assert line not in by_line, (marker, by_line.get(line))
