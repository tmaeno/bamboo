"""The Write records of every attribute store, and writers_of (panda/writes.py; spec v0.45 11.1 / 11.3, M2 step 2).

The computed-name stores' roles follow R737 (setattr-impl, birth, pickle-load, fill) and R740 (listed): one planted
case per role, and near misses that must stay open -- a name rebound or derived, a loop over what the census does not
read, a dict aliased / passed to a call / changed in place, a list changed in place, a subclass whose list is not
read.  The pack bodies are PanDA's own (JobSpec's, SpecBase's), so their hashes are the census's."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Optional

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import expr as E
from bamboo.codemap.core.bases import ClassBases
from bamboo.codemap.core.census import ASSUMED
from bamboo.codemap.core.classes import SELF_IS_ITS_CLASS, SUBCLASSES_IN_CORPUS
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import AttributeKey, DefKey, Module
from bamboo.codemap.panda import columnmethods as CM
from bamboo.codemap.panda import premises as WP
from bamboo.codemap.panda import writes as W
from bamboo.codemap.panda.renderedtexts import classes_by_name
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "wpkg"
MODULE = Module(FIXTURE, f"{PACKAGE}/m.py")
#: The write premises of a build that found nothing against them.
NOTHING_FOUND = tuple(WP.Premise(key, "holds", 0) for key in W.PREMISES)

_SOURCE = '''
import datetime
from json import JSONDecoder
from typing import Any, Sequence


def naive_utcnow():
    return datetime.datetime.utcnow()


class Spec(object):
    _attributes = ("a", "b", "c")
    LIMIT = 3

    def __init__(self) -> None:
        for attr in self._attributes:
            object.__setattr__(self, attr, None)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)

    def __setstate__(self, state: list) -> None:
        for i in range(len(self._attributes)):
            if i < len(state):
                object.__setattr__(self, self._attributes[i], state[i])
            else:
                object.__setattr__(self, self._attributes[i], "NULL")

    def pack(self, values: Sequence[Any]) -> None:
        for i in range(len(self._attributes)):
            attr = self._attributes[i]
            val = values[i]
            object.__setattr__(self, attr, val)

    def touch(self, other: "Spec") -> None:
        self.a = 1
        self.b, self.c = 2, other.a
        self.c += 1
        self.a: int = 4
        setattr(self, "b", 5)
        del self.a


class Wide(Spec):
    _attributes = ("a", "b", "c", "d")


class Dyn(Spec):
    _attributes = tuple(sorted({"p", "q"}))


class Ext(Spec, JSONDecoder):
    pass


class SpecBase(object):
    attributes: tuple[str, ...] = ()

    def __init__(self) -> None:
        # install attributes
        for attr in self.attributes:
            self._orig_setattr(attr, None)
        # map of changed attributes
        self._orig_setattr("_changedAttrs", {})

    def __setattr__(self, name: str, value: Any) -> None:
        oldVal = getattr(self, name)
        self._orig_setattr(name, value)

    def _orig_setattr(self, name: str, value: Any) -> None:
        """
        original setattr method
        """
        super().__setattr__(name, value)

    def pack(self, values: Sequence[Any]) -> None:
        """
        pack tuple into spec
        """
        for i in range(len(self.attributes)):
            attr = self.attributes[i]
            val = values[i]
            self._orig_setattr(attr, val)


class Req(SpecBase):
    attributes = ("x", "y")


class NearSetattr(object):
    def __setattr__(self, name: str, value: Any) -> None:
        name = name.lower()
        object.__setattr__(self, name, value)


class NearBirth(object):
    _attributes = ("m", "n")

    def __init__(self, params: dict) -> None:
        for key, value in params.items():
            setattr(self, key, value)


class NearBirthChild(NearBirth):
    _attributes = ("o",)


class NearBirthRebound(object):
    _attributes = ("m", "n")

    def __init__(self) -> None:
        for attr in self._attributes:
            attr = attr.upper()
            setattr(self, attr, None)


class NearBirthOther(object):
    _attributes = ("m", "n")

    def __init__(self, other: "NearBirthOther") -> None:
        for attr in self._attributes:
            setattr(other, attr, None)


class NearLoad(object):
    _attributes = ("m", "n")

    def __setstate__(self, state: list) -> None:
        for attr in self._attributes:
            setattr(self, attr, len(state))


class NearFill(object):
    _attributes = ("m", "n")

    def pack(self, values: Sequence[Any]) -> None:
        for i in range(len(self._attributes)):
            attr = self._attributes[i]
            val = values[i] or 0
            object.__setattr__(self, attr, val)


class Other(object):
    a = 0


class Plain(object):
    _attributes = ("m", "n")


class Sink(object):
    """The near misses' receiver: what they open is opened on it alone."""


class Limits(object):
    _limits = {"lx": 1, "ly": 2}

    def trim(self) -> None:
        for name, size in self._limits.items():
            setattr(self, name, None)

    def extra(self) -> None:
        for attr in Spec._attributes + ("extra",):
            setattr(self, attr, None)


class MutList(object):
    _cols = ["m1"]

    def grow(self) -> None:
        self._cols.append("m2")
        for col in self._cols:
            setattr(self, col, 1)


SC_ONE = object()
CODES = {"SC_A": SC_ONE, "SC_B": 2}  # its values are not literals (Interaction.py's statusCodeMap): its keys are read
ALIASED = {"al": 1}
_alias = ALIASED
PASSED = {"pa": 1}
MUTATED = {"mu": 1}


def register(x):
    return x


register(PASSED)


def install(cls):
    for code, val in CODES.items():
        setattr(cls, code, val)


def reset(job: Plain) -> None:
    for attr in job._attributes:
        setattr(job, attr, None)


def reset_spec(job: Spec) -> None:
    for attr in job._attributes:
        setattr(job, attr, None)


def use_aliased(s: Sink) -> None:
    for k in ALIASED:
        setattr(s, k, 1)


def use_passed(s: Sink) -> None:
    for k in PASSED:
        setattr(s, k, 1)


def use_mutated(s: Sink) -> None:
    MUTATED["nu"] = 2
    for k in MUTATED:
        setattr(s, k, 1)


class Root(object):
    pass


class Mixin(object):
    def mark(self) -> None:
        self.r = 2


class Leaf(Root, Mixin):
    pass


class Root2(object):
    pass


class Leaf2(Root2):
    pass


class Root3(object):
    pass


class Leaf3(Root3, JSONDecoder):
    pass


def set_leaf(x: Leaf) -> None:
    x.r = 3


def open_leaf2(x: Leaf2, k: str) -> None:
    setattr(x, k, 1)


class SideSpec(object):
    def __setattr__(self, name: str, value: Any) -> None:
        oldVal = getattr(self, name)
        object.__setattr__(self, name, value)
        newVal = getattr(self, name)
        if name == "status":
            if oldVal != newVal:
                self.changed = 1
        elif name == "dialog":
            object.__setattr__(self, "origDialog", value)


def side(s: SideSpec) -> None:
    s.status = "x"
    s.dialog = "y"
    s.other = 1


def clocks(s: Sink) -> None:
    s.stamp = naive_utcnow()
    s.later = datetime.datetime.now() + datetime.timedelta(1)


def use_derived(s: Sink) -> None:
    for attr in Plain._attributes:
        setattr(s, "x_" + attr, 1)


def typed_one(s: Spec) -> None:
    s.a = 9


def typed_two(s: Spec | Other) -> None:
    s.a = 9


def untyped(s):
    s.zz = 9


def anywhere(s: Spec, k: str) -> None:
    setattr(s, k, 1)
'''


class _Built:
    def __init__(self, root: Path, source: str = _SOURCE) -> None:
        root.mkdir(parents=True)
        (root / "__init__.py").write_text("")
        (root / "m.py").write_text(textwrap.dedent(source))
        calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
        flow = FlowView(calls.index)
        trees = calls.index.trees
        classes = classes_by_name(trees)
        census = CM.ColumnMethods(flow.node_of, trees.get, classes, lambda site: [], trees=trees,
                                  types=calls.typed.receiver_classes)  # fmt: skip
        bases = ClassBases(calls.index)
        self.mro = bases.order
        self.builder = W.WriteBuilder(flow, trees, classes, calls.typed.store_classes, bases, census.constant,
                                      census.read_only)  # fmt: skip
        self.writes = self.builder.writes()

    def scoped(self, qualname: str) -> list[W.Write]:
        return [one for one in self.writes if one.scope == DefKey(MODULE, qualname)]

    def of(self, cls: str, name: str) -> W.Writers:
        return W.writers_of(self.writes, AttributeKey(DefKey(MODULE, cls), name), self.mro, self.builder.runs_as,
                            NOTHING_FOUND)  # fmt: skip


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> _Built:
    return _Built(tmp_path_factory.mktemp("corpus") / PACKAGE)


def _attrs(writes: list[W.Write]) -> list[tuple[Optional[str], Optional[str]]]:
    return sorted(
        (one.attribute.owner.qualname if one.attribute is not None else None, one.attribute.name if one.attribute else None)
        for one in writes
    )


def _roles(writes: list[W.Write]) -> set[Optional[str]]:
    return {one.role for one in writes}


# --- the forms, the values, the classes ---


def test_every_assignment_form_is_a_write_and_del_is_not(built: _Built) -> None:
    found = built.scoped("Spec.touch")
    by_name = sorted((one.attribute.name, one.kind, one.value.kind) for one in found if one.attribute is not None)
    assert by_name == [
        ("a", "assign", "literal"),  # self.a = 1
        ("a", "assign", "literal"),  # self.a: int = 4
        ("b", "assign", "literal"),  # self.b, self.c = 2, other.a
        ("b", "setattr", "literal"),  # setattr(self, "b", 5)
        ("c", "assign", "passthrough"),  # ... other.a
        ("c", "assign", "runtime"),  # self.c += 1
    ]
    (augmented,) = [one for one in found if one.value.kind == "runtime"]
    binop = augmented.value.value
    assert isinstance(binop, E.BinOp) and binop.op == "Add"  # R740 5a: the old value and the operand, never 1 alone
    assert isinstance(binop.left, E.Attribute) and binop.left.attr == "c" and isinstance(binop.right, E.Constant)
    assert all(one.attribute.owner == DefKey(MODULE, "Spec") for one in found if one.attribute is not None)
    passthrough = next(one for one in found if one.value.kind == "passthrough")
    assert passthrough.value.attr == AttributeKey(DefKey(MODULE, "Spec"), "a")


def test_a_nested_class_s_stores_are_found_through_the_family(tmp_path: Path) -> None:
    """add_main.py's AdderThread(GenericThread), a class of a function's: its stores are its base's writers, its key the
    index's own -- the second class of one qualified name too (R1657 2 (b))."""
    built = _Built(tmp_path / PACKAGE, """
        class Thread:
            def __init__(self):
                self.state = "new"


        def main(flag):
            if flag:
                class Adder(Thread):
                    def run(self):
                        self.state = "one"
            else:
                class Adder(Thread):
                    def run(self):
                        self.state = "two"
                        self.own = 1
            return Adder
    """)
    base = DefKey(MODULE, "Thread")
    nested = [DefKey(MODULE, "main.<locals>.Adder", i) for i in (0, 1)]
    answer = W.writers_of(built.writes, AttributeKey(base, "state"), built.mro, built.builder.runs_as, NOTHING_FOUND)
    owners = [one.attribute.owner for one in answer.writes if one.attribute is not None]
    assert owners == [base, *nested] and answer.unresolved == ()
    (own,) = W.writers_of(built.writes, AttributeKey(nested[1], "own"), built.mro, built.builder.runs_as,
                          NOTHING_FOUND).writes  # fmt: skip
    assert own.attribute == AttributeKey(nested[1], "own")


def test_an_answer_names_what_it_assumes_of_the_stores_it_leaves_out(tmp_path: Path) -> None:
    """R1658: a store of the name on another class is no writer only if its object is of the class it is read as."""
    built = _Built(tmp_path / PACKAGE, """
        class A:
            def put(self):
                self.status = 1
                self.own = 2


        class B:
            def put(self):
                self.status = 3


        def loop(b: B, names):
            for name in names:
                setattr(b, name, 1)
    """)
    keys = SUBCLASSES_IN_CORPUS, SELF_IS_ITS_CLASS, W.STORE_OBJECT_AS_TYPED
    below, on_self, typed = ((key, ASSUMED) for key in keys)

    def assumed(writes: list[W.Write], name: str) -> tuple[tuple[str, str], ...]:
        attribute = AttributeKey(DefKey(MODULE, "A"), name)
        return W.writers_of(writes, attribute, built.mro, built.builder.runs_as, NOTHING_FOUND).assumed

    assert assumed(built.writes, "status") == (below, on_self, typed)  # B's self.status is left out
    assert assumed(built.writes, "own") == (below, on_self, typed)  # setattr(b, name, 1), a computed name
    named = [one for one in built.writes if one.role != "open"]
    assert assumed(named, "own") == (below,) and assumed(named, "status") == (below, on_self, typed)
    assert set(W.ASSUMED_TEXTS) == {W.STORE_OBJECT_AS_TYPED}


@pytest.mark.parametrize("typed", [
    "object",  # FactoryBase._stamp(impl: object, ...)
    "object | A",
    "Shape",  # a protocol: a class matches it by its members
    "Kind",  # an ABC: a class may be registered to it
    "Mapping[str, int]",  # an ABC outside the corpus
    "Free",  # a type variable with no bound
    "Bound",  # ... or bound to object
    "Shaped",  # ... or bound to a protocol
    "type",  # any class itself
])  # fmt: skip
def test_a_store_on_an_object_whose_type_names_no_class_opens_the_name(tmp_path: Path, typed: str) -> None:
    """R1684 1: the type says nothing of the object's class, so the store is an open Write of the name, and no class
    with the attribute has every writer named."""
    built = _Built(tmp_path / PACKAGE, f"""
        from abc import ABC
        from typing import Mapping, Protocol, TypeVar


        class A:
            def put(self):
                self.status = 1
                self.own = 2


        class Shape(Protocol):
            def draw(self) -> None: ...


        class Kind(ABC):
            pass


        Free = TypeVar("Free")
        Bound = TypeVar("Bound", bound=object)
        Shaped = TypeVar("Shaped", bound=Shape)


        def stamp(impl: "{typed}"):
            setattr(impl, "status", 3)


        def known(one: A):
            setattr(one, "status", 4)
    """)
    (stamp,) = [one for one in built.writes if one.scope == DefKey(MODULE, "stamp")]
    assert (stamp.attribute, stamp.name) == (None, "status")
    for name, complete in (("status", False), ("own", True)):
        attribute = AttributeKey(DefKey(MODULE, "A"), name)
        answer = W.writers_of(built.writes, attribute, built.mro, built.builder.runs_as, NOTHING_FOUND)
        assert answer.complete is complete and answer.open_writes == (() if complete else (stamp,))
    (known,) = [one for one in built.writes if one.scope == DefKey(MODULE, "known")]
    assert known.attribute == AttributeKey(DefKey(MODULE, "A"), "status")


def test_a_class_body_constant_is_no_write(built: _Built) -> None:
    assert not [one for one in built.writes if one.attribute is not None and one.attribute.name == "LIMIT"]


def test_a_receiver_is_typed_by_mypy_as_one_class_as_two_or_unknown(built: _Built) -> None:
    assert _attrs(built.scoped("typed_one")) == [("Spec", "a")]
    assert _attrs(built.scoped("typed_two")) == [("Other", "a"), ("Spec", "a")]
    (unknown,) = built.scoped("untyped")
    assert unknown.attribute is None and unknown.name == "zz" and unknown.owner is None


# --- the roles (R737) ---


def test_setattr_impl_is_the_class_own_store_and_not_open(built: _Built) -> None:
    (one,) = built.scoped("Spec.__setattr__")
    assert one.role == "setattr-impl" and one.attribute is None and one.owner == DefKey(MODULE, "Spec")
    impl = {one.role for one in built.scoped("SpecBase.__setattr__") + built.scoped("SpecBase._orig_setattr")}
    assert impl == {"setattr-impl"}


def test_birth_is_one_write_per_column_of_each_class_the_init_runs_as(built: _Built) -> None:
    found = built.scoped("Spec.__init__")
    born = [one for one in found if one.role == "birth"]
    assert _attrs(born) == sorted(
        [("Spec", n) for n in "abc"] + [("Wide", n) for n in "abcd"]
    )
    opened = {one.owner.qualname for one in found if one.role == "open"}
    assert opened == {"Dyn", "Ext"}  # its list not read; its MRO not resolved
    assert all(one.value.kind == "literal" for one in born)


def test_a_base_with_an_empty_list_births_nothing_of_its_own(built: _Built) -> None:
    found = [one for one in built.scoped("SpecBase.__init__") if one.role in ("birth", "open")]
    assert _attrs(found) == [("Req", "x"), ("Req", "y")]


def test_pickle_load_is_one_write_per_column(built: _Built) -> None:
    found = [one for one in built.scoped("Spec.__setstate__") if one.attribute is not None]
    assert {one.role for one in found} == {"pickle-load"}
    assert sorted({(one.attribute.owner.qualname, one.attribute.name) for one in found}) == sorted(
        [("Spec", n) for n in "abc"] + [("Wide", n) for n in "abcd"]
    )


def test_fill_of_a_known_pack_body_is_a_load_per_column(built: _Built) -> None:
    found = [one for one in built.scoped("Spec.pack") if one.attribute is not None]
    assert {one.role for one in found} == {"fill"}
    base = [one for one in built.scoped("SpecBase.pack") if one.attribute is not None]
    assert {one.role for one in base} == {"fill"} and _attrs(base) == [("Req", "x"), ("Req", "y")]


@pytest.mark.parametrize(
    "scope",
    [
        "NearSetattr.__setattr__",  # the name rebound
        "NearBirth.__init__",  # a loop over a parameter's dict, which the census does not read
        "NearBirthRebound.__init__",  # the loop variable rebound
        "NearFill.pack",  # a body the census does not know, the name a local, not a loop variable
        "use_aliased",  # R740 2: the dict aliased (`_alias = ALIASED`)
        "use_passed",  # R740 2: the dict passed to a call
        "use_mutated",  # R740 2: the dict changed in place
        "MutList.grow",  # R740 2: the list changed in place
        "use_derived",  # R740 1: the name derived from the loop variable
        "reset_spec",  # a Spec may be a Dyn (its list not read) or an Ext (its MRO not resolved)
    ],
)
def test_a_near_miss_stays_open(built: _Built, scope: str) -> None:
    found = built.scoped(scope)
    assert found and _roles(found) == {"open"}
    assert all(one.attribute is None for one in found)


def test_a_role_condition_failing_falls_to_listed_not_to_the_role(built: _Built) -> None:
    # R737's conditions fail (another object; a value not the state's), the names still come off the column list
    other = built.scoped("NearBirthOther.__init__")
    assert _roles(other) == {"listed"} and _attrs(other) == [("NearBirthOther", "m"), ("NearBirthOther", "n")]
    load = built.scoped("NearLoad.__setstate__")
    assert _roles(load) == {"listed"} and _attrs(load) == [("NearLoad", "m"), ("NearLoad", "n")]


# --- listed (R740) ---


def test_listed_over_another_objects_column_list(built: _Built) -> None:
    found = built.scoped("reset")
    assert _roles(found) == {"listed"} and _attrs(found) == [("Plain", "m"), ("Plain", "n")]


def test_listed_over_a_class_dicts_keys_and_a_sum_with_a_display(built: _Built) -> None:
    assert _attrs(built.scoped("Limits.trim")) == [("Limits", "lx"), ("Limits", "ly")]
    assert _attrs(built.scoped("Limits.extra")) == [("Limits", n) for n in ("a", "b", "c", "extra")]


def test_listed_over_a_module_dict_on_an_unknown_class_names_only_its_keys(built: _Built) -> None:
    found = built.scoped("install")
    assert _roles(found) == {"listed"}
    assert sorted((one.attribute, one.name) for one in found) == [(None, "SC_A"), (None, "SC_B")]
    assert built.of("Plain", "m").complete  # names no column: nothing opened


def test_a_computed_name_elsewhere_is_open_on_its_class(built: _Built) -> None:
    (one,) = built.scoped("anywhere")
    assert one.role == "open" and one.owner == DefKey(MODULE, "Spec")


# --- writers_of ---


def test_writers_of_a_column_of_a_class_with_only_classified_stores(built: _Built) -> None:
    found = built.of("Req", "x")
    assert found.complete
    assert {(one.scope.qualname, one.role) for one in found.writes} == {("SpecBase.__init__", "birth")}


def test_writers_of_leaves_out_the_mechanism_and_the_loads(built: _Built) -> None:
    # R741 2: setattr-impl, pickle-load and fill are in the records, not in writers_of's answer
    assert {one.role for one in built.writes} >= {"setattr-impl", "pickle-load", "fill"}
    for cls, name in (("Spec", "a"), ("Wide", "d"), ("Req", "y")):
        assert not {one.role for one in built.of(cls, name).writes} & {"setattr-impl", "pickle-load", "fill"}


def test_writers_of_is_open_where_an_open_store_may_write(built: _Built) -> None:
    spec = built.of("Spec", "a")
    assert not spec.complete  # anywhere(): setattr(s, k, 1) on a Spec
    assert any(one.role == "open" and one.scope.qualname == "anywhere" for one in spec.writes)
    assert not built.of("Dyn", "p").complete
    assert not built.of("NearBirth", "m").complete


def test_writers_of_reads_a_subclass_through_its_mro(built: _Built) -> None:
    wide = built.of("Wide", "a")
    owners = {one.attribute.owner.qualname for one in wide.writes if one.attribute is not None}
    assert owners == {"Spec", "Wide"}  # Spec's own stores (self.a) reach a Wide too


def test_a_store_of_no_known_class_opens_its_name_only(built: _Built) -> None:
    assert not built.of("Other", "zz").complete
    assert built.of("Other", "a").complete


# --- JSON ---


def test_the_json_form_keeps_the_fields_the_reader_reads(built: _Built) -> None:
    (unknown,) = built.scoped("untyped")
    one = W.write_json(unknown)
    assert one["name"] == "zz" and "attribute" not in one and "owner" not in one
    assert one["persisted_open"] == [{"cause": "not-read-yet"}] and one["persisted_by"] == []
    (impl,) = built.scoped("Spec.__setattr__")
    assert W.write_json(impl)["role"] == "setattr-impl" and W.write_json(impl)["via"] == "object"
    assert "owner" in W.write_json(impl)
    born = next(one for one in built.scoped("Spec.__init__") if one.role == "birth")
    out = W.write_json(born)
    assert out["attribute"]["name"] in ("a", "b", "c", "d") and "name" not in out
    assert out["value"]["kind"] == "literal" and "value" in out["value"]


def test_a_store_whose_names_no_class_reads_is_one_open_write_on_its_class(built: _Built) -> None:
    # NearBirth's loop is over a parameter: no class's names are read, so not one open Write per class below it
    (one,) = built.scoped("NearBirth.__init__")
    assert one.role == "open" and one.owner == DefKey(MODULE, "NearBirth")


def test_writers_of_takes_the_classes_below_and_their_bases(built: _Built) -> None:
    # R742 1: an object of Root may be a Leaf, whose MRO holds Mixin -- Mixin.mark's self.r and set_leaf's x.r
    found = built.of("Root", "r")
    assert found.complete
    assert {one.attribute.owner.qualname for one in found.writes} == {"Mixin", "Leaf"}
    without = W.writers_of(built.writes, AttributeKey(DefKey(MODULE, "Root"), "r"), built.mro, lambda c: ([c], []),
                           NOTHING_FOUND)  # fmt: skip
    assert without.writes == () and without.complete  # the old family, Root's MRO alone, missed both
    blind = W.writers_of(built.writes, AttributeKey(DefKey(MODULE, "Root"), "r"), built.mro, premises=NOTHING_FOUND)
    assert not blind.complete  # R744 1: no runs_as, the classes below not known -- never complete


def test_an_open_store_on_a_class_below_opens_the_class_above(built: _Built) -> None:
    assert not built.of("Root2", "z").complete
    assert built.of("Root2", "z").writes[0].owner == DefKey(MODULE, "Leaf2")


def test_a_class_below_whose_mro_is_not_resolved_leaves_writers_of_open(built: _Built) -> None:
    assert not built.of("Root3", "q").complete  # Leaf3(Root3, JSONDecoder): its MRO is not read
    assert W.writers_of(built.writes, AttributeKey(DefKey(MODULE, "Root3"), "q"), built.mro, lambda c: ([c], []),
                        NOTHING_FOUND).complete  # fmt: skip
    # R755 4: the cause is in the answer
    assert built.of("Root3", "q").unresolved == (DefKey(MODULE, "Leaf3"),)
    assert built.of("Root", "r").unresolved == ()


_UNREAD_SOURCE = """
import functools


class Node(object):
    pass


class Bag(object):
    pass


class Quiet(object):
    pass


def hand_over(n: Node, keep: list) -> None:
    keep.append(vars(n))


def update_dict(b: Bag) -> None:
    b.__dict__.update({"u": 1})


def replaced(b: Bag) -> None:
    b.__dict__ = {}


def read_only(q: Quiet) -> list:
    return [k for k in vars(q)] + list(q.__dict__.items()) + [len(vars(q))]


def aliased() -> None:
    sa = setattr
    sa(Bag(), "x", 1)


def partial_set() -> None:
    functools.partial(object.__setattr__, Bag())
"""


@pytest.fixture(scope="module")
def unread(tmp_path_factory: pytest.TempPathFactory) -> _Built:
    return _Built(tmp_path_factory.mktemp("unread") / PACKAGE, _UNREAD_SOURCE)


def test_a_store_form_not_read_is_an_open_write_on_its_objects_class(unread: _Built) -> None:
    # R742 2: an instance dict handed on or changed through a method, or replaced
    (handed,) = unread.scoped("hand_over")
    assert handed.role == "open" and handed.owner == DefKey(MODULE, "Node") and handed.via == "dict"
    bag = unread.scoped("update_dict") + unread.scoped("replaced")
    assert {(one.role, one.owner) for one in bag if one.attribute is None} == {("open", DefKey(MODULE, "Bag"))}
    assert not unread.scoped("read_only")  # read-only uses store nothing


def test_setattr_not_called_opens_every_class(unread: _Built) -> None:
    for scope in ("aliased", "partial_set"):
        (one,) = unread.scoped(scope)
        assert one.role == "open" and one.owner is None and one.attribute is None and one.name is None
    assert not unread.of("Quiet", "k").complete
    forms = sorted(form for _path, _line, form in unread.builder.unread)
    assert forms == [
        "__dict__ not read-only",
        "__dict__ replaced",
        "__setattr__ not called",
        "setattr not called",
        "vars() not read-only",
    ]


def test_writers_of_without_the_premises_census_is_never_complete(built: _Built) -> None:
    # step 2b: nothing checked the premises it rests on
    found = W.writers_of(built.writes, AttributeKey(DefKey(MODULE, "Req"), "x"), built.mro, built.builder.runs_as)
    assert not found.complete and found.opened == (W.NOT_CHECKED,)
    assert built.of("Req", "x").complete and built.of("Req", "x").opened == ()
    # one left out, or all three, is no "it holds": nothing checked it (R1700; the per-attribute verdict of v0.10.9)
    for given in ((), *(NOTHING_FOUND[:i] + NOTHING_FOUND[i + 1 :] for i in range(3))):
        found = W.writers_of(built.writes, AttributeKey(DefKey(MODULE, "Req"), "x"), built.mro, built.builder.runs_as,
                             given)  # fmt: skip
        left = tuple(key for key in W.PREMISES if key not in {one.premise for one in given})
        assert not found.complete and found.opened == (W.NOT_CHECKED,) and found.unchecked == left
        # the statements rest on the walked-past files' SQL alone, the values on all three (R1757 3)
        assert found.statements_open == ((W.NO_WALKED_PAST_SQL,) if W.NO_WALKED_PAST_SQL in left else ())
        assert set(found.values_open) == set(left)


def test_a_store_through_its_class_setattr_carries_the_side_writes_as_co_writes(built: _Built) -> None:
    # W6, M2 step 3: JobSpec's jobStatus -> stateChangeTime shape
    found = {one.attribute.name: one for one in built.scoped("side") if one.attribute is not None}
    (status_side,) = found["status"].co_writes
    assert status_side["attribute"] == AttributeKey(DefKey(MODULE, "SideSpec"), "changed") and status_side["if_changed"]
    (dialog_side,) = found["dialog"].co_writes
    assert dialog_side["attribute"].name == "origDialog" and "if_changed" not in dialog_side
    assert found["other"].co_writes == ()


def test_a_python_clock_value_carries_clock_and_offset(built: _Built) -> None:
    found = {one.attribute.name: one.value for one in built.scoped("clocks") if one.attribute is not None}
    assert found["stamp"].clock == "local-utc" and found["stamp"].offset is None  # naive_utcnow
    assert found["later"].clock == "local" and isinstance(found["later"].offset, E.Call)  # datetime.now() + ...


def test_a_write_with_side_writes_is_json_and_round_trips(built: _Built) -> None:
    # R763 1: each co_write item written as {attribute, value, if_changed?}, the value by Write.value's own writer
    import json

    status = next(one for one in built.scoped("side") if one.attribute is not None and one.attribute.name == "status")
    out = W.write_json(status)
    text = json.dumps(out)
    assert json.loads(text) == out
    (item,) = out["co_writes"]
    assert item["attribute"]["name"] == "changed" and item["if_changed"] is True and item["value"]["kind"] == "literal"
    assert all(json.loads(json.dumps(W.write_json(one))) == W.write_json(one) for one in built.writes)


def test_without_runs_as_the_owner_is_the_cause(built: _Built) -> None:
    # R756
    found = W.writers_of(built.writes, AttributeKey(DefKey(MODULE, "Root"), "r"), built.mro, premises=NOTHING_FOUND)
    assert not found.complete and found.unresolved == (DefKey(MODULE, "Root"),)
