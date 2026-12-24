"""core.bounds: the bound of each dynamic-lookup census site (M2a premise work, design d2 sections 1-4)."""

from __future__ import annotations

import ast
import json
import textwrap

import pytest

from bamboo.codemap.core import bounds as B
from bamboo.codemap.core import lookups as L
from bamboo.codemap.core.corpus import read_modules
from bamboo.codemap.core.keys import Module, Span
from bamboo.codemap.core.types_mypy import check
from tests.codemap_roots import FIXTURE

_SOURCE = '''
import copy
import pickle

class Loader:
    def load(self, mod, name):
        return getattr(mod, name)

    def again(self, mod, name):
        first = getattr(mod, name)
        return first, getattr(mod, name)


def copied(obj):
    return copy.deepcopy(obj)


def unpickled(data):
    return pickle.loads(data)


REGISTRY = {"a": Loader}


def by_registry(key):
    return REGISTRY[key]
'''
_PATH = "pkg/m.py"


def _module(path: str = _PATH) -> Module:
    return Module(FIXTURE, path)


def _census(source: str = _SOURCE) -> tuple[L.Census, dict[str, ast.Module]]:
    tree = ast.parse(source)
    return L.census({_module(): tree}), {_PATH: tree}


def _table(tmp_path, rows: list[dict], name: str = "bounds.json") -> B.Table:
    path = tmp_path / name
    path.write_text(json.dumps({"format": 1, "generator": {"name": "gen.py", "sha256": "0" * 64},
                                "readings": {"name": "readings.json", "sha256": "1" * 64}, "rows": rows}))
    return B.read_table(path)


#: One answer a premise rests on: every premise names at least one (contract v0.10.6).
_ANSWERS = [{"name": "answer.json", "sha256": "3" * 64}]


_WRITTEN = {"script": "write_facts.py", "sha256": "4" * 64, "checked": {"name": "pins_asked.json", "sha256": "5" * 64}}


def _facts(tmp_path, premises: list[dict]) -> B.PremiseFacts:
    """*premises* read, each with no start named where it says none."""
    path = tmp_path / "facts.json"
    held = [{"since": "", **one} for one in premises]
    path.write_text(json.dumps({"format": 2, "written_by": _WRITTEN, "premises": held}))
    return B.read_premise_facts(path)


def _row(census: L.Census, trees: dict[str, ast.Module], site: L.LookupSite, **fields) -> dict:
    key, sha = B.site_keys(census.sites, trees)[site]
    row = {"key": {"path": key.path, "scope": key.scope, "form": key.form, "note": key.note, "nth": key.nth},
           "scope_sha256": sha, "kind": B.NONE_CONSTRUCTED, "source": "C", "evidence": "read"}
    row.update(fields)
    return row


def _site(census: L.Census, form: str, line_text: str, source: str = _SOURCE, nth: int = 0) -> L.LookupSite:
    lines = [i for i, text in enumerate(source.splitlines(), 1) if line_text in text]
    found = [one for one in census.sites if one.form == form and one.line in lines]
    return found[nth]


def _bind(census, trees, table, facts=None, **kwargs):
    kwargs.setdefault("resolves", lambda name: True)
    kwargs.setdefault("checks", {})
    return B.bind(census, trees, table, facts, **kwargs)


def test_a_table_and_premise_facts_of_another_form_are_refused(tmp_path):
    with pytest.raises(B.BoundsError, match="fields not known"):
        (tmp_path / "t.json").write_text(json.dumps({"format": 1, "extra": 1}))
        B.read_table(tmp_path / "t.json")
    with pytest.raises(B.BoundsError, match="kind"):
        _table(tmp_path, [{"key": {"path": "a", "scope": "<module>", "form": "getattr", "note": "", "nth": 0},
                           "scope_sha256": "x", "kind": "maybe", "source": "C"}])
    with pytest.raises(B.BoundsError, match="source"):
        _table(tmp_path, [{"key": {"path": "a", "scope": "<module>", "form": "getattr", "note": "", "nth": 0},
                           "scope_sha256": "x", "kind": B.LITERAL, "source": "P"}])
    with pytest.raises(B.BoundsError, match="as_of"):
        _facts(tmp_path, [{"key": "loader", "source": "A", "as_of": ""}])
    with pytest.raises(B.BoundsError, match="twice"):
        _facts(tmp_path, [{"key": "k", "source": "T", "as_of": "2026-12-18T12:37:00Z", "answers": _ANSWERS},
                          {"key": "k", "source": "T", "as_of": "2026-12-18T12:37:00Z", "answers": _ANSWERS}])
    facts = _facts(tmp_path, [{"key": "loader-jedi", "source": "A", "as_of": "2026-12-18T10:00:00Z",
                               "agrees_with": [{"record": "modConfig 11-20", "as_of": "2026-11-20T00:00:00Z"}],
                               "answers": [{"name": "w3_answer_1.json", "sha256": "2" * 64}],
                               "classes": ["pkg.m:Loader"]}])
    held = facts.premises["loader-jedi"]
    assert (held.as_of, held.agrees_with, held.classes) == \
        ("2026-12-18T10:00:00Z", (("modConfig 11-20", "2026-11-20T00:00:00Z"),), ("pkg.m:Loader",))


def test_a_site_is_keyed_by_its_scope_and_ordinal_and_a_move_keeps_its_key():
    census, trees = _census()
    keys = B.site_keys(census.sites, trees)
    in_again = sorted((keys[one][0] for one in census.sites if keys[one][0].scope == "Loader.again"),
                      key=lambda key: key.nth)  # fmt: skip
    assert [(key.form, key.nth) for key in in_again] == [(L.GETATTR, 0), (L.GETATTR, 1)]
    moved_census, moved_trees = _census("\n\n# a comment\n" + _SOURCE)
    moved = B.site_keys(moved_census.sites, moved_trees)
    assert sorted(moved.values(), key=repr) == sorted(keys.values(), key=repr)
    edited_census, edited_trees = _census(_SOURCE.replace("return getattr(mod, name)\n",
                                                          "return getattr(mod, name + 'x')\n"))
    edited = B.site_keys(edited_census.sites, edited_trees)
    load = [value for value in edited.values() if value[0].scope == "Loader.load"]
    assert load and load[0][1] != next(value for value in keys.values() if value[0].scope == "Loader.load")[1]


def test_copies_bind_by_form_and_a_pickle_load_only_by_its_row_on_data_origin(tmp_path):
    """R1003 2: copies are the pickle / copy ground by form; a pickle load binds only by its row, on data-origin, so a
    load the premise's channels do not cover (another def) is unbound even with the premise given."""
    source = _SOURCE + "\n\ndef from_a_file(path):\n    return pickle.loads(open(path, 'rb').read())\n"
    census, trees = _census(source)
    covered = _site(census, L.UNPICKLE, "return pickle.loads(data)", source)
    table = _table(tmp_path, [_row(census, trees, covered, kind=B.PICKLE_GROUND, premise=B.DATA_ORIGIN, source="T")])
    bound, unbound = _bind(census, trees, table)
    assert {(one.site.form, one.kind) for one in bound} == {(L.STDLIB_COPY, B.PICKLE_GROUND)}
    assert any(one.site == covered and one.cause == "premise not given: data-origin" for one in unbound)
    facts = _facts(tmp_path, [{"key": B.DATA_ORIGIN, "source": "T", "as_of": "2026-12-18T12:37:00Z",
                               "answers": _ANSWERS}])
    bound, unbound = _bind(census, trees, table, facts)
    assert [(one.site, one.premise) for one in bound if one.site.form == L.UNPICKLE] == [(covered, B.DATA_ORIGIN)]
    other = _site(census, L.UNPICKLE, "pickle.loads(open(path", source)
    assert [one.cause for one in unbound if one.site == other] == ["no row"]


def test_a_row_binds_only_where_its_scope_and_reads_are_unchanged(tmp_path):
    census, trees = _census()
    site = _site(census, L.REGISTRY, "return REGISTRY[key]")
    read = {"path": _PATH, "qualname": "REGISTRY", "sha256": B.text_sha256(B.read_target(trees[_PATH], "REGISTRY"))}
    table = _table(tmp_path, [_row(census, trees, site, kind=B.LITERAL, classes=["pkg.m:Loader"], reads=[read])])
    bound, _unbound = _bind(census, trees, table)
    assert [(one.kind, one.classes) for one in bound if one.site == site] == [(B.LITERAL, ("pkg.m:Loader",))]
    # the literal it reads is edited: the row unbinds
    changed_census, changed_trees = _census(_SOURCE.replace('{"a": Loader}', '{"a": Loader, "b": Loader}'))
    _bound, unbound = _bind(changed_census, changed_trees, table)
    assert any(one.cause.startswith("read changed: pkg/m.py REGISTRY") for one in unbound)
    # its own scope is edited: the row unbinds
    edited_census, edited_trees = _census(_SOURCE.replace("return REGISTRY[key]", "return REGISTRY[key.lower()]"))
    _bound, unbound = _bind(edited_census, edited_trees, table)
    assert any(one.cause == "scope changed" for one in unbound)
    # no row at all
    _bound, unbound = _bind(census, trees, _table(tmp_path, [], "empty.json"))
    assert any(one.site == site and one.cause == "no row" for one in unbound)


def test_an_unread_file_is_unbound_by_itself():
    tree = ast.parse("x = 1\n")
    census = L.census({_module(): tree}, [(_module("pkg/bad.py"), None)])
    _bound, unbound = B.bind(census, {_PATH: tree}, B.Table("t", "", ("", ""), ("", ""), ()), None,
                             resolves=lambda name: True, checks={})  # fmt: skip
    assert [one.cause for one in unbound] == ["unread: pkg/bad.py"]


def test_a_premise_row_takes_its_classes_and_an_unresolved_name_needs_its_check(tmp_path):
    census, trees = _census()
    site = _site(census, L.GETATTR, "return getattr(mod, name)")
    table = _table(tmp_path, [_row(census, trees, site, kind=B.PREMISE, premise="loader-jedi", source="A")])
    premise = {"key": "loader-jedi", "source": "A", "as_of": "2026-12-18T10:00:00Z", "answers": _ANSWERS,
               "classes": ["pkg.m:Loader", "pkg.gone:Gone"],
               "unresolved": [{"name": "pkg.gone:Gone", "check": "no-section-reader", "section": "taskgen"}]}
    facts = _facts(tmp_path, [premise])
    gone = lambda name: name != "pkg.gone:Gone"  # noqa: E731 -- a pin without Gone's module
    bound, _unbound = _bind(census, trees, table, facts, resolves=gone, checks={"no-section-reader": lambda one: True})
    assert [(one.classes, one.premise) for one in bound if one.site == site] == [(("pkg.m:Loader",), "loader-jedi")]
    _bound, unbound = _bind(census, trees, table, facts, resolves=gone, checks={"no-section-reader": lambda one: False})
    assert any("check no-section-reader not passed" in one.cause for one in unbound if one.site == site)
    # where the name resolves (a pin with the module), its check is not asked: a section reader there is no fault
    bound, _unbound = _bind(census, trees, table, facts, checks={"no-section-reader": lambda one: False})
    assert [one.classes for one in bound if one.site == site] == [("pkg.m:Loader", "pkg.gone:Gone")]
    _bound, unbound = _bind(census, trees, table, facts, resolves=lambda name: name == "pkg.gone:Gone",
                            checks={"no-section-reader": lambda one: True})  # fmt: skip
    assert any("pkg.m:Loader names no corpus class" in one.cause for one in unbound if one.site == site)
    with pytest.raises(B.BoundsError, match="unresolved name"):
        _facts(tmp_path, [dict(premise, classes=["pkg.m:Loader"])])
    _bound, unbound = _bind(census, trees, table, None)
    assert any(one.cause == "premise not given: loader-jedi" for one in unbound if one.site == site)


def _rule(receiver, related, stores, outside_holds=False):
    return B.StoreRule(lambda site: receiver, related, stores, outside_holds)


def test_group_c_binds_only_with_no_class_ish_store_on_its_receivers(tmp_path):
    census, trees = _census()
    site = _site(census, L.GETATTR, "return getattr(mod, name)")
    table = _table(tmp_path, [_row(census, trees, site, kind=B.RULE_GROUP_C)])
    inside = frozenset({"Proxy", "ProxyMixin"})

    def related(types):
        return (inside, False) if types == frozenset({"Proxy"}) else (frozenset(types), True)

    def run(rule):
        bound, unbound = _bind(census, trees, table, group_c=rule)
        return [one for one in bound + unbound if one.site == site][0]

    assert isinstance(run(_rule(frozenset({"Proxy"}), related, [])), B.Bound)
    assert run(_rule(None, related, [])).cause == "group C: receiver unknown"
    assert run(_rule(frozenset({"Proxy"}), lambda types: None, [])).cause == \
        "group C: the receiver's classes not bounded (a base unread, or a bare object)"
    # a mixin's class attribute naming a class lands on the receiver's classes
    mixin = B.Store("pkg/x.py", 3, frozenset({"ProxyMixin"}), "names Plugin")
    assert run(_rule(frozenset({"Proxy"}), related, [mixin])).cause == "group C: a class-ish store at pkg/x.py:3"
    # a store on an unknown receiver lands everywhere
    unknown = B.Store("pkg/y.py", 9, None, "names Plugin")
    assert "unknown receiver at pkg/y.py:9" in run(_rule(frozenset({"Proxy"}), related, [unknown])).cause
    # an outside receiver: unbound unless the assumed outside-holds key is given
    assert "outside receiver" in run(_rule(frozenset({"driver.Conn"}), related, [])).cause
    held = run(_rule(frozenset({"driver.Conn"}), related, [], outside_holds=True))
    assert isinstance(held, B.Bound) and held.premise == B.OUTSIDE_HOLDS
    # no rule handed in: unbound
    assert run(None).cause == "no group C rule"


_STORES = '''
import builtins


class Plugin:
    pass


class ProxyMixin:
    handler = Plugin                               # class-body store

    class Nested:                                  # nested class store
        pass

    from pkg.other import Plugin as Kind           # class imported store


def wire(obj, conn, name):
    conn.kind = Plugin                             # outside store
    setattr(obj, name, Plugin)                     # setattr store
    obj.made = Plugin()                            # no store: an instance
    obj.count = 3                                  # no store: a number
    obj.label = Plugin.__name__                    # no store: an attribute read
    obj.handlers = {"a": Plugin}                   # dict display store
    obj.kinds = [Plugin, ProxyMixin]               # list display store
    obj.first, obj.n = Plugin, 1                   # tuple unpack store
    builtins.setattr(obj, name, Plugin)            # builtins setattr store
'''


def test_class_ish_stores_are_found_by_form_and_their_receivers_typed():
    tree = ast.parse(_STORES)
    receivers = {"conn": frozenset({"driver.Conn"}), "obj": None}
    stores = B.classish_stores({_PATH: tree}, {"Plugin", "ProxyMixin"}, set(),
                               lambda path, node: receivers.get(ast.unparse(node)),
                               lambda path, node: None,
                               lambda path, node: frozenset({node.name}))  # fmt: skip
    lines = dict(enumerate(_STORES.splitlines(), 1))
    found = {(lines[one.line].split("#")[1].strip(), one.receiver) for one in stores}
    assert found == {("class-body store", frozenset({"ProxyMixin"})), ("outside store", frozenset({"driver.Conn"})),
                     ("setattr store", None), ("dict display store", None), ("list display store", None),
                     ("tuple unpack store", None), ("builtins setattr store", None),
                     ("nested class store", frozenset({"ProxyMixin"})),
                     ("class imported store", frozenset({"ProxyMixin"}))}
    # the value's own type decides where mypy gave one -- an instance clears -- but a display is read by its elements
    # whatever its type (R1003 3)
    cleared = B.classish_stores({_PATH: tree}, {"Plugin"}, set(), lambda path, node: None,
                                lambda path, node: False, lambda path, node: None)  # fmt: skip
    kept = {lines[one.line].split("#")[1].strip() for one in cleared}
    assert kept == {"dict display store", "list display store", "tuple unpack store", "nested class store",
                    "class imported store"}  # a nested or imported class is no value mypy types


_TYPED = textwrap.dedent('''\
    from typing import Any, Callable, Optional, Type


    class X:
        pass


    def as_text() -> str:
        return "x"


    def as_class() -> Type[X]:
        return X


    def as_any() -> Any:
        return X


    def unannotated():
        return X


    def as_callable() -> Callable[..., X]:
        return X


    def maybe_class() -> Optional[Type[X]]:
        return None


    def class_map() -> dict[str, Type[X]]:
        return {"x": X}


    class Holder:
        def fill(self) -> None:
            self.a = as_text()
            self.b = as_class()
            self.c = as_any()
            self.d = unannotated()
            self.e = as_callable()
            self.f = maybe_class()
            self.g = class_map()
    ''')


def test_a_values_mypy_type_decides_whether_it_may_be_a_class():
    """R999: an annotated ``-> str`` clears; ``type[X]``, ``Any``, an unannotated result, a Callable and an
    ``Optional[type[X]]`` stay class-ish."""
    module = Module(FIXTURE, "fx/typed.py")
    sources = [(module, _TYPED.encode())]
    types = check(sources, read_modules(sources))
    said = {}
    for node in ast.walk(ast.parse(_TYPED)):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute):
            value = node.value
            span = Span(module, value.lineno, value.col_offset, value.end_lineno, value.end_col_offset)
            said[node.targets[0].attr] = B.classish_type(types.receiver_classes(span), types.metaclasses,
                                                         lambda key: False)  # fmt: skip
    # a container's type keeps no element types: read by name (None), not cleared (R1003 3)
    assert said == {"a": False, "b": True, "c": True, "d": True, "e": True, "f": True, "g": None}


def test_a_section_reader_of_the_jedi_config_fails_the_no_section_reader_check():
    """R996 3: an unresolved JEDI pair binds only while no corpus module reads its section."""
    from bamboo.codemap.panda import premisechecks as P

    none = {"pandajedi/jediorder/Feeder.py": ast.parse(
        "from pandajedi.jediconfig import jedi_config\n"
        "x = jedi_config.taskbroker.modConfig\n"
        "y = getattr(jedi_config, 'watchdog', None)\n")}  # fmt: skip
    gone = B.Unresolved("pandajedi.jedigen.AtlasTaskGenerator:AtlasTaskGenerator", P.NO_SECTION_READER, "taskgen")
    assert P.section_readers(none, "taskgen") == [] and P.checks(none)[P.NO_SECTION_READER](gone)
    for text in ("from pandajedi.jediconfig import jedi_config\nx = jedi_config.taskgen.modConfig\n",
                 "from pandajedi.jediconfig import jedi_config as jc\nx = getattr(jc, 'taskgen')\n",
                 "from pandajedi.jediconfig import jedi_config\nx = getattr(jedi_config, name)\n",
                 "import pandajedi.jediconfig.jedi_config as jc\nx = vars(jc)\n"):  # fmt: skip
        read = {"pandajedi/jediorder/Gen.py": ast.parse(text)}
        assert P.section_readers(read, "taskgen") == ["pandajedi/jediorder/Gen.py:2"], text
        assert not P.checks(read)[P.NO_SECTION_READER](gone)


def test_a_reading_resting_on_a_premise_binds_only_with_it_and_a_premise_row_adds_its_own_classes(tmp_path):
    census, trees = _census()
    site = _site(census, L.GETATTR, "return getattr(mod, name)")
    table = _table(tmp_path, [_row(census, trees, site, premise=B.OUTSIDE_HOLDS)])
    _bound, unbound = _bind(census, trees, table)
    assert any(one.cause == "premise not given: outside-holds" for one in unbound if one.site == site)
    facts = _facts(tmp_path, [{"key": B.OUTSIDE_HOLDS, "source": "T", "as_of": "2026-12-18T13:00:00Z",
                               "answers": _ANSWERS},
                              {"key": "loader-jedi", "source": "A", "as_of": "2026-12-18T10:00:00Z",
                               "answers": _ANSWERS, "classes": ["pkg.a:A"]}])  # fmt: skip
    bound, _unbound = _bind(census, trees, table, facts)
    assert [one.kind for one in bound if one.site == site] == [B.NONE_CONSTRUCTED]
    premise_row = _row(census, trees, site, kind=B.PREMISE, premise="loader-jedi", classes=["pkg.b:B", "pkg.a:A"])
    bound, _unbound = _bind(census, trees, _table(tmp_path, [premise_row], "p.json"), facts)
    assert [one.classes for one in bound if one.site == site] == [("pkg.a:A", "pkg.b:B")]
    whole = B.read_target(trees[_PATH], B.MODULE_SCOPE)
    assert whole is trees[_PATH]


def test_the_repo_bound_table_is_read_by_the_builds_reader():
    """Design d2 section 3: the table beside panda.lift parses under the strict reader; every row names a source that
    binds and carries its generator's and readings' hashes."""
    from bamboo.codemap.panda import lift

    table = B.read_table(lift.TABLE)
    assert table.rows and {one.source for one in table.rows} <= B.SOURCES
    assert len(table.generator[1]) == len(table.readings[1]) == 64
    # R1003 1: MCP's rows name the classes the *_api modules' top-level names reach, imported ones included
    mcp = [one for one in table.rows if one.key.path == "pandaserver/pandamcp/mcp_main.py"]
    assert mcp and all({"pandaserver.taskbuffer.TaskBuffer:TaskBuffer", "pandaserver.brokerage.SiteMapper:SiteMapper",
                        "pandaserver.workflow.workflow_core:WorkflowInterface"} <= set(one.classes) for one in mcp)
    # R1003 2: the pickle loads bind by their rows, on data-origin
    loads = [one for one in table.rows if one.key.form == L.UNPICKLE and one.key.note == "pickle.loads"]
    assert loads and {one.premise for one in loads} == {B.DATA_ORIGIN}


def test_a_literal_class_that_resolves_to_no_corpus_class_unbinds_its_site(tmp_path):
    """A stop put back on no ``__init__`` would drop silently: a literal row's class must resolve."""
    census, trees = _census()
    site = _site(census, L.REGISTRY, "return REGISTRY[key]")
    table = _table(tmp_path, [_row(census, trees, site, kind=B.LITERAL, classes=["pkg.gone:Gone"])])
    _bound, unbound = _bind(census, trees, table, resolves=lambda name: name != "pkg.gone:Gone")
    assert [one.cause for one in unbound if one.site == site] == ["pkg.gone:Gone names no corpus class"]


def test_a_lifted_build_writes_a_keys_schema_no_reader_declares(tmp_path):
    """R1003 4: until the lift-on commit, a build with the switch on stamps its dump with a version no reader
    declares; the tree's own KEYS_SCHEMA stays."""
    from bamboo.codemap.core import models
    from bamboo.codemap.panda import lift
    from bamboo.codemap.panda.plugin import PandaCodeMapPlugin
    from tests.codemap_roots import write_pin_pyproject

    assert lift.PROBE_KEYS_SCHEMA == f"{models.KEYS_SCHEMA}-lift-probe" != models.KEYS_SCHEMA
    (tmp_path / "pandaserver").mkdir()
    (tmp_path / "pandaserver" / "__init__.py").write_text("")
    write_pin_pyproject(tmp_path)
    plugin = PandaCodeMapPlugin()
    plugin.prepare(tmp_path, lift_premises=True)
    assert plugin._lift_premises is True
    off = PandaCodeMapPlugin()
    off.prepare(tmp_path)
    assert off._lift_premises is False


def test_a_class_of_a_walked_past_file_exists_but_has_no_list_to_put_a_stop_back_on():
    """The MCP rows name pandacommon's LogWrapper, in a file the corpus walks past: it is a class (no silent drop to
    unbind for), but the index holds no __init__ of it, so nothing is put back."""
    from types import SimpleNamespace

    from bamboo.codemap.core.types_mypy import Unknown
    from bamboo.codemap.panda import lift

    sources = [(_module("pkg/a.py"), b"class A:\n    def __init__(self):\n        pass\n")]
    index = read_modules(sources)
    past = [(_module("pkg/past.py"), ast.parse("class P:\n    def __init__(self):\n        pass\n"))]
    classes = lift._Classes(index, SimpleNamespace(mro=lambda key: Unknown("not-checked")), past)
    assert classes.exists("pkg.a:A") and classes.exists("pkg.past:P") and not classes.exists("pkg.gone:G")
    assert classes.resolves("pkg.a:A") is not None and classes.resolves("pkg.past:P") is None


def test_an_optional_receivers_none_is_no_outside_class():
    """JediTaskBufferInterface 49's receiver is Optional[...]: its None (and object, every MRO's last) is no outside
    class whose state a corpus class could sit in, so it does not make the site an outside receiver."""
    from types import SimpleNamespace

    from bamboo.codemap.core.keys import OutsideType
    from bamboo.codemap.core.types_mypy import NONE_TYPE
    from bamboo.codemap.panda import lift

    sources = [(_module("pkg/a.py"), b"class A:\n    pass\n")]
    index = read_modules(sources)
    key = next(iter(k for k in index.records if k.qualname == "A"))
    typed = SimpleNamespace(mro=lambda one: (one, OutsideType("builtins.object")))
    classes = lift._Classes(index, typed)
    _found, outside = classes.related(frozenset({key, NONE_TYPE}))
    assert outside is False
    _found, outside = classes.related(frozenset({key, OutsideType("driver.Conn")}))
    assert outside is True


def test_a_receiver_typed_as_an_outside_class_holds_its_corpus_subclasses_and_bare_object_is_unbounded():
    """R1008 2: a receiver typed as an outside class (Thread) may be a corpus subclass, so R holds those subclasses
    and a store in one counts; a receiver typed bare object may be any instance, so it is not bounded."""
    from types import SimpleNamespace

    from bamboo.codemap.core.keys import OutsideType
    from bamboo.codemap.panda import lift

    thread, obj = OutsideType("threading.Thread"), OutsideType("builtins.object")
    sources = [(_module("pkg/a.py"), b"import threading\n\n\nclass Worker(threading.Thread):\n    pass\n")]
    index = read_modules(sources)
    worker = next(iter(k for k in index.records if k.qualname == "Worker"))
    classes = lift._Classes(index, SimpleNamespace(mro=lambda one: (one, thread, obj)))
    found, outside = classes.related(frozenset({thread}))
    assert worker in found and outside is True
    assert classes.related(frozenset({obj})) is None


def test_a_subclasss_other_bases_join_the_receiver_set_and_protocols_and_abcs_are_unbounded():
    """R1010 2: a store typed B lands on objects of B's subclasses, so it meets a site typed A when both share the
    subclass Sub(A, B): A's set holds B.  A receiver typed by a protocol or an ABC may be an instance without it in its
    MRO, so it is not bounded."""
    from types import SimpleNamespace

    from bamboo.codemap.core.keys import OutsideType
    from bamboo.codemap.panda import lift

    obj, abc_ = OutsideType("builtins.object"), OutsideType("abc.ABC")
    source = (b"class A:\n    pass\n\n\nclass B:\n    pass\n\n\nclass Sub(A, B):\n    pass\n\n\n"
              b"class Base(ABC):\n    pass\n")
    index = read_modules([(_module("pkg/a.py"), source)])
    key = {k.qualname: k for k in index.records}
    mros = {key["A"]: (key["A"], obj), key["B"]: (key["B"], obj), key["Sub"]: (key["Sub"], key["A"], key["B"], obj),
            key["Base"]: (key["Base"], abc_, obj)}
    classes = lift._Classes(index, SimpleNamespace(mro=lambda one: mros.get(one, (one,))))
    found, _outside = classes.related(frozenset({key["A"]}))
    assert key["B"] in found and key["Sub"] in found
    rule = B.StoreRule(lambda site: frozenset({key["A"]}), classes.related,
                       [B.Store("pkg/a.py", 9, frozenset({key["B"]}), "names Plugin")], False)  # fmt: skip
    census, trees = _census()
    site = _site(census, L.GETATTR, "return getattr(mod, name)")
    assert isinstance(rule(site), B.Unbound)
    assert classes.related(frozenset({key["Base"]})) is None
    assert classes.related(frozenset({OutsideType("collections.abc.Mapping")})) is None


_STRUCTURAL = textwrap.dedent('''\
    import abc
    from typing import Protocol


    class P(Protocol):
        def f(self) -> int: ...


    class M(metaclass=abc.ABCMeta):
        pass


    class A(abc.ABC):
        pass


    class D(dict):
        pass


    class X:
        pass
    ''')


def test_mypy_reads_protocols_and_abcmeta_classes_as_structural():
    """R1012 1, on a real mypy read: a Protocol (not in its MRO), a class with metaclass=ABCMeta (not in its MRO) and
    an abc.ABC subclass are structural, so a receiver typed by one is not bounded; typeshed reads a dict subclass as
    ABCMeta too (sound, coarse); a plain class is not."""
    from bamboo.codemap.core.keys import DefKey
    from bamboo.codemap.panda import lift

    module = Module(FIXTURE, "fx/structural.py")
    sources = [(module, _STRUCTURAL.encode())]
    index = read_modules(sources)
    types = check(sources, index)
    names = {key.qualname for key in types.structural}
    assert names == {"P", "M", "A", "D"}
    classes = lift._Classes(index, types)
    assert classes.related(frozenset({DefKey(module, "P")})) is None
    assert classes.related(frozenset({DefKey(module, "X")})) is not None


def test_a_premise_with_no_answers_is_refused(tmp_path):
    """Contract v0.10.6 (R1405): a result's stated-fact item copies the stamp's answers, at least one -- so the build
    refuses a premise that names none, whether the list is empty or left out; one answer is enough."""
    for premise in ({"key": "mcp-dated", "source": "T", "as_of": "2026-12-18T12:17:00Z", "answers": []},
                    {"key": "mcp-dated", "source": "T", "as_of": "2026-12-18T12:17:00Z"}):
        with pytest.raises(B.BoundsError, match="no answers"):
            _facts(tmp_path, [premise])
    with pytest.raises(B.BoundsError, match="no key"):
        _facts(tmp_path, [{"key": "", "source": "T", "as_of": "2026-12-18T12:17:00Z", "answers": _ANSWERS}])
    facts = _facts(tmp_path, [{"key": "mcp-dated", "source": "T", "as_of": "2026-12-18T12:17:00Z",
                               "answers": _ANSWERS}])  # fmt: skip
    assert [name for name, _sha256 in facts.premises["mcp-dated"].answers] == ["answer.json"]


def test_a_premises_pins_are_read_and_stamped(tmp_path):
    """The premise facts carry a key's pinned files (path, sha256), and the dump's copy holds them with the rest, by
    file name and sha256, no path."""
    facts = _facts(tmp_path, [{"key": "mcp-dated", "source": "T", "as_of": "2026-12-18T12:17:00Z",
                               "answers": [{"name": "relayed.md", "sha256": "a" * 64}],
                               "pins": [{"path": "pandaserver/pandamcp/mcp_main.py",
                                         "sha256": "b" * 64}]}])  # fmt: skip
    assert facts.premises["mcp-dated"].pins == (("pandaserver/pandamcp/mcp_main.py", "b" * 64),)
    stamped = B.premise_facts_json(facts)
    assert stamped["file"] == "facts.json" and len(stamped["sha256"]) == 64
    assert stamped["premises"][0]["pins"] == [{"path": "pandaserver/pandamcp/mcp_main.py", "sha256": "b" * 64}]
    with pytest.raises(B.BoundsError, match="fields not known"):
        _facts(tmp_path, [{"key": "mcp-dated", "source": "T", "as_of": "x", "pins": [{"path": "p", "hash": "h"}]}])


def test_a_facts_file_says_since_when_each_fact_holds_and_what_wrote_it(tmp_path):
    """v0.45.45 (R2118, R2163 1): both are asked for, and the stamp copies both."""
    entry = {"key": "k", "source": "T", "as_of": "2026-12-24T02:40:57Z", "answers": _ANSWERS}
    facts = _facts(tmp_path, [{**entry, "since": "2026-12-14T00:00:00Z"}])
    assert facts.premises["k"].since == "2026-12-14T00:00:00Z"
    assert facts.written_by == B.WrittenBy("write_facts.py", "4" * 64, ("pins_asked.json", "5" * 64))
    stamped = B.premise_facts_json(facts)
    assert stamped["written_by"] == _WRITTEN and stamped["premises"][0]["since"] == "2026-12-14T00:00:00Z"
    assert _facts(tmp_path, [entry]).premises["k"].since == ""  # the answers name no start
    for bad in ("2026-12-14", "2026-12-14 00:00:00", "2026-12-14T00:00:00", "before 2026-12-14",
                "2026-02-30T00:00:00Z", "2026-2-3T00:00:00Z", "2026-12-14T00:00:00Z\n"):  # fmt: skip
        with pytest.raises(B.BoundsError, match="is no time"):
            _facts(tmp_path, [{**entry, "since": bad}])
    path = tmp_path / "raw.json"
    for raw, why in (({"format": 1, "premises": []}, "not 2"), ({"format": 2, "premises": []}, "written_by"),
                     ({"format": 2, "written_by": _WRITTEN, "premises": [entry]}, "no since"),
                     ({"format": 2, "written_by": {**_WRITTEN, "sha256": "4"}, "premises": []}, "64 lowercase"),
                     ({"format": 2, "written_by": {**_WRITTEN, "script": ""}, "premises": []}, "no script"),
                     ({"format": 2, "written_by": {**_WRITTEN, "checked": {"name": "", "sha256": "5" * 64}},
                       "premises": []}, "no list"),
                     ({"format": 2, "written_by": {**_WRITTEN, "by": "me"}, "premises": []}, "not known")):  # fmt: skip
        path.write_text(json.dumps(raw))
        with pytest.raises(B.BoundsError, match=why):
            B.read_premise_facts(path)


def test_a_sha256_not_64_lowercase_hex_is_refused_where_the_stamp_copies_it(tmp_path):
    """A hash an input gives for a pin, an answer, the generator or the readings is 64 lowercase hex digits (the dump
    schema's pattern), else the input is refused: a mistyped hash must not reach the stamp (R1019 3)."""
    for bad in ("b" * 63, "B" * 64, "g" * 64, 64):
        with pytest.raises(B.BoundsError, match="64 lowercase hex"):
            _facts(tmp_path, [{"key": "mcp-dated", "source": "T", "as_of": "x",
                               "pins": [{"path": "p", "sha256": bad}]}])  # fmt: skip
        with pytest.raises(B.BoundsError, match="64 lowercase hex"):
            _facts(tmp_path, [{"key": "k", "source": "T", "as_of": "x",
                               "answers": [{"name": "a.md", "sha256": bad}]}])  # fmt: skip
        for part in ("generator", "readings"):
            held = {"format": 1, "generator": {"name": "gen.py", "sha256": "0" * 64},
                    "readings": {"name": "readings.json", "sha256": "1" * 64}, "rows": []}
            held[part] = {"name": "x", "sha256": bad}
            (tmp_path / "t.json").write_text(json.dumps(held))
            with pytest.raises(B.BoundsError, match="64 lowercase hex"):
                B.read_table(tmp_path / "t.json")
