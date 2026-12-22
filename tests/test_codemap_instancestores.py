"""The attribute stop (design x13_cx/p228/M2/step7/design_attrstop.d2.md, agreed R1375): the census of stores by a
computed name (:mod:`bamboo.codemap.core.instancestores`) and the logger walk's attribute step stopping on it
(panda.loggerbuild.WrapsWalk._attribute), on planted classes read by mypy."""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import instancestores as I
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.declared import Declared
from bamboo.codemap.core.keys import DefKey, Module, SiteKey
from bamboo.codemap.panda import loggerbuild as LB
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
M = Module(FIXTURE, f"{PACKAGE}/m.py")
Planted = tuple[I.InstanceStores, view.FlowView, LB.WrapsWalk]

_HEAD = """\
from typing import Any

from pandacommon.pandalogger.PandaLogger import PandaLogger
from pandacommon.pandalogger.LogWrapper import LogWrapper

_logger = PandaLogger().getLogger("Main")

STATUS = {"SC_A": 1, "SC_B": 2}


def install_sc(cls: Any) -> None:
    for sc, val in STATUS.items():
        setattr(cls, sc, val)


class Code:
    def __init__(self, n: int) -> None:
        self.n = n


CODES = {"SC_C": Code(3), "SC_D": Code(4)}


def install_codes(cls: type[Any]) -> None:  # installSC's form
    for name, code in CODES.items():
        setattr(cls, name, code)
"""

_CLASSES = """\


class Control:
    def __init__(self, logger):
        self.logger = logger

    def tagged(self):
        return LogWrapper(self.logger, "control")


class Looped:
    def __init__(self, logger, **params):
        self.logger = logger
        for key, value in params.items():
            setattr(self, key, value)

    def tagged(self):
        return LogWrapper(self.logger, "looped")


class Nulled:
    def __init__(self, logger, **params):
        self.logger = None
        for key, value in params.items():
            setattr(self, key, value)

    def tagged(self):
        return LogWrapper(self.logger, "nulled")


class Frozen:
    def __init__(self, logger):
        self.logger = logger

    def __setattr__(self, name, value):
        raise TypeError(name)

    def tagged(self):
        return LogWrapper(self.logger, "frozen")


class Cached:
    def __init__(self, logger, attrs):
        self.logger = logger
        for attr in attrs:
            object.__setattr__(self, attr, None)

    def tagged(self):
        return LogWrapper(self.logger, "cached")


class Aliased:
    def __init__(self, logger, key, value):
        self.logger = logger
        obj = self
        setattr(obj, key, value)

    def tagged(self):
        return LogWrapper(self.logger, "aliased")


class Lazy:
    def __init__(self, logger):
        self.logger = logger

    def __getattr__(self, name):
        return None

    def tagged(self):
        return LogWrapper(self.logger, "lazy")


class Mixin:
    def fill(self, key, value):
        setattr(self, key, value)


class Base:
    def __init__(self, logger):
        self.logger = logger

    def tagged(self):
        return LogWrapper(self.logger, "base")


class Sub(Base, Mixin):
    pass


class Item:
    def __init__(self, logger):
        self.logger = logger


class SubItem(Item):
    def tagged(self):
        return LogWrapper(self.logger, "subitem")


def fill_item(item: Item, key: str, value: Any) -> None:
    setattr(item, key, value)


class Root:
    def __init__(self, logger):
        self.logger = logger

    def tagged(self):
        return LogWrapper(self.logger, "root")


class Leaf(Root):
    pass


def fill_leaf(leaf: Leaf, key: str, value: Any) -> None:
    setattr(leaf, key, value)


class Klass:
    def __init__(self, logger):
        self.logger = logger

    def tagged(self):
        return LogWrapper(self.logger, "klass")


def install(cls: type[Klass], name: str, value: Any) -> None:
    setattr(cls, name, value)


class Coded:
    def __init__(self):
        self.SC_A = _logger

    def tagged(self):
        return LogWrapper(self.SC_A, "coded")


def make():
    Control(_logger)
    Looped(_logger)
    Nulled(_logger)
    Frozen(_logger)
    Cached(_logger, [])
    Aliased(_logger, "k", 1)
    Lazy(_logger)
    Sub(_logger)
    SubItem(_logger)
    Root(_logger)
    Leaf(_logger)
    Klass(_logger)
    Coded()
"""


def _calls(root: Path, source: str) -> calls_mod.Calls:
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(source))
    return calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))


def _census(calls: calls_mod.Calls) -> I.InstanceStores:
    index = calls.index
    return I.census(
        index.trees.items(),
        lambda node: held.key if (held := index.record_of(node)) is not None else None,
        [key for key, one in index.records.items() if one.kind == "class"],
        calls.typed.mro,
        I.receivers_of(calls.typed),
        I.constant_of(Declared(calls)),
    )


def _walk(calls: calls_mod.Calls, instances: I.InstanceStores) -> tuple[view.FlowView, LB.WrapsWalk]:
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    flow = view.FlowView(calls.index)
    related = LB.related_of(calls.typed, calls.index)
    return flow, LB.WrapsWalk(flow, sites, related, instances=instances)


def _reached(flow: view.FlowView, walk: LB.WrapsWalk, mark: str) -> LB.Reached:
    for node in ast.walk(flow.index.trees[M]):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "LogWrapper" and len(node.args) == 2:
            if isinstance(node.args[1], ast.Constant) and node.args[1].value == mark:
                return walk.of(span_of(M, node.args[0]))
    raise AssertionError(mark)


def _maker(flow: view.FlowView) -> SiteKey:
    for node in ast.walk(flow.index.trees[M]):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "getLogger":
            return SiteKey(span_of(M, node), "call")
    raise AssertionError("getLogger")


def _class(name: str) -> DefKey:
    return DefKey(M, name, 0)


def _line(source: str, text: str) -> int:
    """The line of *source* holding *text*, which it holds once."""
    found = [number for number, line in enumerate(source.splitlines(), 1) if text in line]
    assert len(found) == 1, text
    return found[0]


@pytest.fixture(scope="module")
def planted(tmp_path_factory: pytest.TempPathFactory) -> Planted:
    calls = _calls(tmp_path_factory.mktemp("stores") / PACKAGE, _HEAD + _CLASSES)
    instances = _census(calls)
    flow, walk = _walk(calls, instances)
    return instances, flow, walk


# --- the census ---


def test_the_census_marks_each_form_s_class_and_a_constant_display_s_names(planted: Planted) -> None:
    instances, _flow, _walk = planted
    marked = {key.qualname for key in instances.classes}
    # <self> (a setattr, object.__setattr__, an alias), a defined __setattr__, a mixin's own self, typed receivers
    # (a base, a subclass, a class object): each its class; Control, Base, Root and Coded are no store's
    assert marked == {"Looped", "Nulled", "Frozen", "Cached", "Aliased", "Lazy", "Mixin", "Item", "Leaf", "Klass"}
    # the installers' receivers are Any: their names are the displays' keys -- a display of literals (Known), and
    # one of objects, whose keys alone are read (installSC's form) -- and nothing marks every name
    assert set(instances.names) == {"SC_A", "SC_B", "SC_C", "SC_D"} and not instances.every_name
    assert instances.counts["receiver untyped"] == 2 and not instances.unordered
    lazy = _line(_HEAD + _CLASSES, "def __getattr__")
    assert instances.classes[_class("Lazy")] == [f"{M.path}:{lazy} defined __getattr__"]
    frozen = _line(_HEAD + _CLASSES, "def __setattr__")
    assert instances.classes[_class("Frozen")] == [f"{M.path}:{frozen} defined __setattr__"]


# --- the walk ---


def test_a_step_a_computed_name_store_may_reach_stops_and_the_control_keeps_its_tie(planted: Planted) -> None:
    _instances, flow, walk = planted
    control = _reached(flow, walk, "control")
    assert control.makers == [_maker(flow)]
    own_code = {"frozen", "lazy"}  # a defined __setattr__ / __getattr__: the class's own attribute code (step 4)
    for mark in ("looped", "frozen", "cached", "aliased", "lazy", "base", "subitem", "root", "klass", "coded"):
        found = _reached(flow, walk, mark)
        reason = I.OWN_CODE if mark in own_code else I.COMPUTED_NAME
        assert (found.makers, found.handed, found.reasons) == ([], [], [reason]), mark
    assert walk.instance_stops[(_class("Base"), "logger")] == 1  # a mixin of a class below Base
    assert walk.instance_stops[(_class("Coded"), "SC_A")] == 1  # a marked name, in every family


def test_a_none_store_with_a_computed_name_store_stops_too(planted: Planted) -> None:
    """The rule stops whatever the store holds: ``self.logger = None`` gives the reason, not an empty reach."""
    _instances, flow, walk = planted
    found = _reached(flow, walk, "nulled")
    assert (found.makers, found.reasons) == ([], [I.COMPUTED_NAME])


def test_without_the_census_the_steps_are_read_as_before(tmp_path: Path) -> None:
    """The planted control of the whole run: the same corpus, no census -- every step binds its store."""
    calls = _calls(tmp_path / PACKAGE, _HEAD + _CLASSES)
    flow, walk = _walk(calls, I.NONE)
    for mark in ("looped", "cached", "aliased", "lazy", "base", "subitem", "root", "klass", "coded"):
        assert _reached(flow, walk, mark).makers == [_maker(flow)], mark
    assert not walk.instance_stops


# --- the names rule ---


@pytest.mark.parametrize(("changed", "loop"), [('STATUS["SC_E"] = 3', "setattr(cls, sc"),
                                               ("CODES.update({})", "setattr(cls, name")])  # fmt: skip
def test_a_display_changed_in_place_marks_every_name(tmp_path: Path, changed: str, loop: str) -> None:
    calls = _calls(tmp_path / PACKAGE, _HEAD + f"\n\ndef grow() -> None:\n    {changed}\n" + _CLASSES)
    instances = _census(calls)
    assert instances.every_name == [f"{M.path}:{_line(_HEAD, loop)} builtin"]
    assert len(instances.names) == 2  # the other display's keys
    flow, walk = _walk(calls, instances)
    found = _reached(flow, walk, "control")
    assert (found.makers, found.reasons) == ([], [I.COMPUTED_NAME])


@pytest.mark.parametrize("annotation", ["object", "Any", "type"])
def test_a_receiver_typed_object_any_or_type_falls_under_the_names_rule(tmp_path: Path, annotation: str) -> None:
    source = _HEAD + f"\n\ndef put(x: {annotation}, key: str, value: Any) -> None:\n    setattr(x, key, value)\n"
    instances = _census(_calls(tmp_path / PACKAGE, source))
    assert instances.every_name == [f"{M.path}:{_line(source, 'setattr(x')} builtin"] and not instances.classes


def test_an_outside_receiver_with_no_corpus_class_below_it_marks_nothing(tmp_path: Path) -> None:
    source = _HEAD + (
        "\n\nimport argparse\n\n\ndef put(x: argparse.Namespace, key: str, value: Any) -> None:\n"
        "    setattr(x, key, value)\n"
    )
    instances = _census(_calls(tmp_path / PACKAGE, source))
    assert not instances.classes and not instances.every_name and instances.counts["receiver outside-typed"] == 1


def test_an_outside_receiver_marks_every_corpus_class_below_it(tmp_path: Path) -> None:
    """R1397 1: a receiver typed to an outside class may be any corpus class whose order holds it -- each is marked;
    a corpus class not below it is not."""
    source = _HEAD + (
        "\n\nimport logging\n\n\nclass Handled(logging.Handler):\n    def emit(self, record: Any) -> None:\n"
        "        pass\n\n\nclass Further(Handled):\n    pass\n\n\nclass Apart:\n    pass\n\n\n"
        "def put(x: logging.Handler, key: str, value: Any) -> None:\n    setattr(x, key, value)\n"
    )
    instances = _census(_calls(tmp_path / PACKAGE, source))
    marked = {key.qualname: sites for key, sites in instances.classes.items()}
    assert set(marked) == {"Handled", "Further"} and not instances.every_name
    assert all(site.endswith("below logging.Handler") for sites in marked.values() for site in sites)
    assert instances.counts["receiver outside-typed"] == 1


def test_a_class_whose_order_is_not_read_stops_its_steps() -> None:
    one, other = _class("A"), _class("B")
    tree = ast.parse("class A:\n    pass\n\n\nclass B:\n    pass\n")
    keys = {node.name: _class(node.name) for node in tree.body if isinstance(node, ast.ClassDef)}
    instances = I.census([(M, tree)], lambda node: keys[node.name], [one, other],
                         lambda key: (key,) if key == other else object(), lambda module, node: None,
                         lambda module, node: None)  # fmt: skip
    assert instances.unordered == frozenset({one})
    assert instances.stops((one,), "logger") and not instances.stops((other,), "logger")


# --- the instance-stores census's further forms (design_iss d4; R1418 - R1422) ---

_FORMS = _HEAD + '''

import json
from dataclasses import dataclass
from functools import partial, total_ordering


class Other:
    pass


class Literal:
    def __init__(self, logger: Any, sink: "Literal", loose: Any) -> None:
        self.logger = logger
        setattr(self, "a", logger)
        self.b, self.c = logger, logger
        for self.d in [logger]:
            pass
        with open("x") as self.e:
            pass
        self.f += "x"
        del self.g
        delattr(self, "h")
        me = self
        me.i = logger
        sink.j = logger
        loose.k = logger
        json.dumps(self.__dict__)
        vars(self).get("x")


class Whole:
    def reset(self) -> None:
        self.__dict__ = {}

    def morph(self) -> None:
        self.__class__ = Other


class Body:
    level = None
    noted: Any

    @property
    def shown(self) -> int:
        return 1


@dataclass
class Made:
    x: int = 0


@total_ordering
class Ordered:
    def __lt__(self, other: Any) -> bool:
        return True


class AsValue:
    def store(self) -> None:
        put = setattr
        put(self, "x", 1)

    def bound(self) -> None:
        keep = self.__setattr__
        keep("y", 1)

    def through(self, other: Any) -> None:
        partial(object.__setattr__, other)("z", 1)

    def aliased(self) -> dict:
        return self.__dict__
'''


def _forms(tmp_path: Path, metaclass=lambda key: None) -> I.InstanceStores:  # type: ignore[no-untyped-def]
    calls = _calls(tmp_path / PACKAGE, _FORMS)
    index = calls.index
    return I.census(
        index.trees.items(), lambda node: held.key if (held := index.record_of(node)) is not None else None,
        [key for key, one in index.records.items() if one.kind == "class"], calls.typed.mro,
        I.receivers_of(calls.typed), I.constant_of(Declared(calls)), metaclass)  # fmt: skip


def _pair_forms(instances: I.InstanceStores, qualname: str) -> dict[str, list[str]]:
    return {attr: [site.split(" ", 1)[1] for site in sites]
            for (cls, attr), sites in instances.pairs.items() if cls.qualname == qualname}  # fmt: skip


def test_stores_the_walk_does_not_read_mark_their_pair(tmp_path: Path) -> None:
    """R1418 2 / R1420 1: a literal setattr / delattr, a tuple / for / with / augmented / del target and an alias of
    <self> mark (class, attr); a plain <self> store is the walk's and marks nothing; another typed receiver marks its
    class's pair, an untyped one the name."""
    instances = _forms(tmp_path)
    literal = _pair_forms(instances, "Literal")
    assert literal["a"] == ["literal builtin"] and literal["h"] == ["literal builtin"]
    assert literal["b"] == literal["c"] == ["tuple target"] and literal["d"] == ["for target"]
    assert literal["e"] == ["with target"] and literal["f"] == ["augmented"] and literal["g"] == ["del"]
    assert literal["i"] == ["alias of <self>"] and literal["j"] == ["another receiver: plain"]
    assert "logger" not in literal  # the plain store
    assert "k" in instances.names  # loose: Any -- the names rule
    assert (_class("Literal"), "a") in instances.pairs and (_class("Literal"), "logger") not in instances.pairs
    alone = I.InstanceStores(pairs={(_class("Literal"), "a"): ["planted"]})  # the pair alone, no other mark
    assert alone.stops([_class("Literal")], "a") and not alone.stops([_class("Literal")], "logger")


def test_whole_object_stores_mark_the_class_and_the_class_moved_to(tmp_path: Path) -> None:
    """R1421 1 / R1422: `__dict__ =` marks the receiver's class; `__class__ = Other` marks it and Other."""
    instances = _forms(tmp_path)
    marked = {cls.qualname: [site.split(" ", 1)[1] for site in sites] for cls, sites in instances.classes.items()}
    assert "__dict__ replaced" in marked["Whole"] and "__class__ store" in marked["Whole"]
    assert marked["Other"] == ["__class__ store (moved to)"]


def test_class_bodies_mark_their_bindings_and_keep_annotations_apart(tmp_path: Path) -> None:
    """R1420 1 (i) / (ii), R1421 2: a class-body value and a property mark their pairs (a descriptor named so); an
    annotation-only line marks nothing and is listed; @dataclass marks the class, @total_ordering does not."""
    instances = _forms(tmp_path)
    body = _pair_forms(instances, "Body")
    assert body["level"] == ["class-body binding"] and body["shown"] == ["descriptor"] and "noted" not in body
    assert any(name == "noted" for _path, _line, name in instances.annotations)
    marked = {cls.qualname: sites for cls, sites in instances.classes.items()}
    assert any("class decorator dataclass" in site for site in marked["Made"]) and "Ordered" not in marked


def test_a_metaclass_off_the_read_list_marks_its_class(tmp_path: Path) -> None:
    def meta(key: DefKey) -> str | None:
        return {"Body": "pkg.Meta", "Other": "abc.ABCMeta"}.get(key.qualname)

    marked = {cls.qualname: sites for cls, sites in _forms(tmp_path, meta).classes.items()}
    assert any("metaclass pkg.Meta" in site for site in marked["Body"]) and "Other" not in {
        cls for cls, sites in marked.items() if any("metaclass" in site for site in sites)}


def test_store_functions_and_a_dict_taken_as_values(tmp_path: Path) -> None:
    """R1421 3 / R1420 3: setattr or object.__setattr__ as a value marks every name, a bound <self>.__setattr__ its
    class; a __dict__ on the read-only list marks nothing, one handed on marks its class."""
    instances = _forms(tmp_path)
    every = [site.split(" ", 1)[1] for site in instances.every_name]
    assert every.count("store function as a value") == 2  # put = setattr; partial(object.__setattr__, ...)
    as_value = [site.split(" ", 1)[1] for site in instances.classes[_class("AsValue")]]
    assert "store function as a value" in as_value and "__dict__ as a value" in as_value
    assert not any("__dict__ as a value" in site for site in instances.classes.get(_class("Literal"), []))


def test_the_census_stamp_and_its_premise(tmp_path: Path) -> None:
    """R1418 4: the census in the stamp, its premise in PREMISE_KEYS, held where it ran; every hit's form in its
    closed forms; census_premise_of / census_boundary_of answer it on a stamp holding it."""
    from bamboo.codemap.core import census as C
    from bamboo.codemap.core.models import MapFragment
    from bamboo.codemap.panda import censusbuild

    instances = _forms(tmp_path)
    assert C.INSTANCE_STORES_SEEN in C.PREMISE_KEYS and C.RESTS_ON[C.INSTANCE_STORES_SEEN] == C.INSTANCE_STORES
    stamps = censusbuild.stamps((), (), True, (), (), (), (), (), None, (), nonlocal_stores=(), level_names=(),
                                instances=instances, write_premises=(), handlers=None, sources=None)  # fmt: skip
    stamp = next(one for one in stamps if one.name == C.INSTANCE_STORES)
    assert stamp.count == len(instances.hits) > 0 and {hit["form"] for hit in instances.hits} <= set(I.FORMS)
    fragment = MapFragment(map_id="panda", derived_from="source-root:/pin",
                           censuses=[C.census_json(one) for one in stamps])  # fmt: skip
    assert view.census_premise_of(fragment, C.INSTANCE_STORES_SEEN) == C.HOLDS
    assert view.census_boundary_of(fragment, C.INSTANCE_STORES_SEEN) == C.BOUNDARIES[C.INSTANCE_STORES]
    assert all(one in C.BOUNDARY_TEXTS for one in C.BOUNDARIES[C.INSTANCE_STORES])


def test_a_walk_bound_through_an_attribute_step_names_instance_stores_seen(planted: Planted) -> None:
    """design_iss d4 step 2: a walk that binds `<self>.<attr>` to the stores it reads sets through_attribute, and
    record_premises names instance-stores-seen third; a walk stopped on the census does not bind, so does not."""
    from bamboo.codemap.core import census as C

    _instances, flow, walk = planted
    control = _reached(flow, walk, "control")
    assert control.makers == [_maker(flow)] and control.through_attribute
    assert C.record_premises(False, False, control.through_attribute) == (C.INSTANCE_STORES_SEEN,)
    assert not _reached(flow, walk, "looped").through_attribute  # stopped: Looped's setattr loop


def test_every_key_record_premises_can_name_is_a_listed_premise_key() -> None:
    """R1418 4 (the querier's condition): every key record_premises can name is in census.PREMISE_KEYS, in its order,
    so logfiles._checked, census_premise_of and the querier's census_bounds read it as listed."""
    from bamboo.codemap.core import census as C

    every = C.record_premises(True, True, True)
    assert every == (C.MODULE_STORES_SEEN, C.CALLERS_SEEN, C.INSTANCE_STORES_SEEN)
    assert [one for one in C.PREMISE_KEYS if one in every] == list(every)
    assert all(one in C.RESTS_ON and C.RESTS_ON[one] in C.BOUNDARIES for one in every)


# --- step 2's key on the handed and unread records (R1428 1 / 2: a planted control for each kind) ---

_KINDS = '''\
import logging
from pandacommon.pandalogger.LogWrapper import LogWrapper

_base = logging.getLogger("base")


def show(tmp_log):
    tmp_log.info("shown")


class Holder:
    def __init__(self) -> None:
        self.logger = LogWrapper(_base, "held")

    def hand(self) -> None:
        show(self.logger)

    def direct(self) -> None:
        show(LogWrapper(_base, "direct"))

    def out(self, sink) -> None:
        sink.attach(self.logger)
'''


def test_a_handed_caller_and_an_unread_tie_through_self_logger_name_instance_stores_seen(tmp_path: Path) -> None:
    """design_iss d4 step 2 (R1428): a handed entry whose argument is `self.logger` and an unread writer handing
    `self.logger` out both bind through the attribute step, so both name instance-stores-seen; the handed entry
    making its LogWrapper in place does not."""
    from bamboo.codemap.core import census as C
    from bamboo.codemap.core import rebound as RB
    from bamboo.codemap.core import unheld as U
    from bamboo.codemap.panda import handedbuild as HB
    from bamboo.codemap.panda import printbuild as PB
    from bamboo.codemap.panda import unreadbuild as UB

    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(_KINDS)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    builder = Builder(calls, calls.index)
    found = builder.build()
    flow = view.FlowView(calls.index)
    trees = list(calls.index.trees.items())
    stores = RB.module_stores(trees, [module.path for module, _ in trees], [module for module, _ in trees])
    hits, _figures = U.unheld_references(trees, [], calls.index, calls.typed.mro, found, builder.handed_nothing,
                                         stores)  # fmt: skip
    forms = U.by_def(hits)
    sites = view.Sites(found, calls.index, unheld=forms)
    walk = LB.WrapsWalk(flow, sites, lambda cls: (cls,), unheld=forms)
    loggers = LB.LoggerBuilder(flow, sites, walk).build()
    prints = PB.build(flow, sites, walk, loggers)
    handed = HB.build(flow, sites, walk, prints, forms)
    unread = UB.build(flow, sites, walk, loggers)
    lines = _KINDS.splitlines()
    hand, direct, out = (next(i for i, one in enumerate(lines, start=1) if text in one)
                         for text in ("show(self.logger)", "show(LogWrapper(", "sink.attach("))  # fmt: skip
    (record,) = [one for one in handed if one.def_.qualname == "show"]
    by_line = {one.caller_site.span.line: one for one in record.callers}
    assert C.INSTANCE_STORES_SEEN in by_line[hand].premises and by_line[hand].loggers
    assert C.INSTANCE_STORES_SEEN not in by_line[direct].premises
    (writer,) = [one for one in unread if (one.site.span if isinstance(one.site, SiteKey) else one.site).line == out]
    assert writer.form == "handed-out" and C.INSTANCE_STORES_SEEN in writer.premises


def test_a_stopped_step_names_the_first_cause_in_the_reasons_order() -> None:
    """design_iss d4 step 4 (R1418 1, R1420 2): one reason per step, the first cause in REASONS' order where several
    marks fire; a mark made by hand reads as computed; a pair as not read; an unordered class as its order."""
    one, other = _class("A"), _class("B")
    stores = I.InstanceStores(
        classes={one: ["s"]}, pairs={(other, "logger"): ["s"]}, unordered=frozenset({other}),
        reasons={("class", one): {I.OWN_CODE, I.NOT_READ}, ("pair", other, "logger"): {I.NOT_READ}})  # fmt: skip
    assert stores.why([one], "x") == I.OWN_CODE and stores.why([other], "logger") == I.NOT_READ
    assert stores.why([other], "x") == I.ORDER_NOT_READ and stores.why([one, other], "logger") == I.OWN_CODE
    assert I.InstanceStores(classes={one: ["s"]}).why([one], "x") == I.COMPUTED_NAME
    assert I.InstanceStores(every_name=["s"]).why([one], "x") == I.COMPUTED_NAME
    assert I.InstanceStores().why([one], "x") is None
    from bamboo.codemap.core import prints as P
    from bamboo.codemap.panda import loggers as L
    assert L.UNREAD["wraps"][-4:] == I.REASONS and P.HANDED_REASONS[-5:-1] == I.REASONS
    assert set(I.FORM_REASONS) <= set(I.FORMS)


# --- step 4b: a __dict__ handed to a call reads only under a resolved reader (R1440 1, R1441) ---

_READERS = {
    "reads.py": '''
import json


class Reads:
    def dump(self) -> str:
        return json.dumps(self.__dict__) + str(len(self.__dict__)) + repr(vars(self))
''',
    "fromjson.py": '''
from json import dumps


class FromJson:
    def dump(self) -> str:
        return dumps(self.__dict__)
''',
    "owndumps.py": '''
def dumps(value: object) -> str:
    return ""


class OwnDumps:
    def dump(self) -> str:
        return dumps(self.__dict__)
''',
    "localname.py": '''
class LocalName:
    def dump(self, str: object) -> object:
        return str(self.__dict__)
''',
    "star.py": '''
from os.path import *


class Star:
    def size(self) -> int:
        return len(self.__dict__)
''',
    "alias.py": '''
import json as j


class Alias:
    def dump(self) -> str:
        return j.dumps(self.__dict__)
''',
}


def test_a_dict_handed_to_a_call_reads_only_under_a_resolved_reader(tmp_path: Path) -> None:
    """R1441: json.dumps under a plain import, and len / str / repr by a bare name the module binds nowhere, read a
    handed __dict__ (no mark); a from-import, a corpus def of the name, a parameter of the name, a star import and an
    import alias each mark the class (fail-closed)."""
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    for name, source in _READERS.items():
        (root / name).write_text(textwrap.dedent(source))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    instances = _census(calls)
    marked = {cls.qualname: sites for cls, sites in instances.classes.items()}
    assert "Reads" not in marked
    for qualname in ("FromJson", "OwnDumps", "LocalName", "Star", "Alias"):
        assert [site.split(" ", 1)[1] for site in marked[qualname]] == ["__dict__ as a value"], qualname
