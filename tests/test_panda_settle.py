"""panda.settle (switch (2), spec v0.43.4): the bind reader's settle on Point -- the settle Env, the Set answer over a
several-valued supply (D), the mappings (C), and the reader's spelling of Point's values."""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path
from typing import Optional

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core.corpus import read_modules
from bamboo.codemap.core.evaluator import NOT_KNOWN, Env, Known
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import AttributeKey, Binding, Module, Span
from bamboo.codemap.panda import settle as S
from tests.codemap_roots import FIXTURE, fixture_roots

M = Module(FIXTURE, "pkg/m.py")
LABEL = AttributeKey(M, "label")
OTHER = AttributeKey(M, "other")


class _Supplies:
    """A stand-in for :class:`~bamboo.codemap.panda.settle.Supplies`: ``self.label`` keyed, with *members*."""

    def __init__(self, members: Optional[list[object]]) -> None:
        self.held = members

    def key_of(self, module: Module, node: ast.AST) -> Optional[AttributeKey]:
        return LABEL if isinstance(node, ast.Attribute) and node.attr == "label" else None

    def members(self, key: AttributeKey) -> Optional[tuple[list[object], object]]:
        return (list(self.held), "a premise") if key == LABEL and self.held is not None else None

    def called_in(self, file: str, func: object, node: ast.expr) -> dict:
        return {}

    def loop_members(self, view: object, binding: Binding) -> None:
        return None

    def local(self, view: object, binding: Binding) -> object:
        return NOT_KNOWN


class _Inner(Env):
    def value(self, key):  # type: ignore[no-untyped-def]
        return Known("bound", "inner")


def _settled(source: str, members: Optional[list[object]], text: str) -> list[str]:
    supplies = _Supplies(members)
    view = FlowView(read_modules([(M, textwrap.dedent(source).encode())]), attribute_keys=supplies.key_of)
    tree = view.index.trees[M]
    node = next(one for one in ast.walk(tree) if isinstance(one, ast.expr) and ast.unparse(one) == text)
    return [one.value for one in S.point_settle(view, None, supplies)(node, None)]  # type: ignore[arg-type]


_SOURCE = """
    class Dog:
        def run(self):
            values = {":label": self.label, ":both": [self.label, "x"]}
            return values
"""


def test_the_settle_env_answers_only_what_it_supplies():
    """Spec v0.43.3: an AttributeKey no supply names is NOT_KNOWN (the planted ask); a binding is the inner Env's; a
    several-valued supply is NOT_KNOWN until one member is chosen (D)."""
    env = S.SettleEnv(_Inner(), _Supplies(["user"]))  # type: ignore[arg-type]
    assert env.value(OTHER) is NOT_KNOWN
    assert env.value(LABEL) == Known("user", "a premise")
    assert env.value(Binding(Span(M, 1, 0, 1, 1), "x")) == Known("bound", "inner")
    several = S.SettleEnv(_Inner(), _Supplies(["managed", "test"]))  # type: ignore[arg-type]
    assert several.value(LABEL) is NOT_KNOWN
    supplies = _Supplies(["managed", "test"])
    chosen = S.SettleEnv(_Inner(), supplies, {LABEL: Known("test", "a premise")})  # type: ignore[arg-type]
    assert chosen.value(LABEL) == Known("test", "a premise")


def test_one_value_is_read_through_its_key():
    assert _settled(_SOURCE, ["user"], "self.label") == ["user"]


def test_several_values_are_read_once_per_member_and_joined():
    """D: a stamp read from two rows answers both, Point read once per member (here inside a display too)."""
    assert _settled(_SOURCE, ["managed", "test"], "self.label") == ["managed", "test"]
    assert _settled(_SOURCE, ["managed", "test"], "[self.label, 'x']") == ["managed", "x", "test"]


def test_past_the_members_cap_or_with_no_supply_nothing_is_answered():
    assert _settled(_SOURCE, [str(one) for one in range(S.MEMBERS_CAP + 1)], "self.label") == []
    assert _settled(_SOURCE, None, "self.label") == []


def test_the_reader_spells_points_values_as_today():
    """A str as it is, anything else as Python spells it; a list, tuple or frozenset of scalars as its items."""
    assert S.spelled("ready") == ["ready"]
    assert S.spelled(None) == ["None"] and S.spelled(-1) == ["-1"] and S.spelled(True) == ["True"]
    assert S.spelled(["a", 1]) == ["a", "1"] and S.spelled(("a", "b")) == ["a", "b"]
    assert S.spelled(frozenset({"b", "a"})) == ["a", "b"]
    assert S.spelled(("a", ("b",))) is None and S.spelled(object()) is None


_MAPPINGS = """
    MODULE_MAP = {"a": {"doing": "x"}}

    class Spec:
        @classmethod
        def statusMap(cls):
            "The commands' statuses."
            return {"kill": {"doing": "aborting", "done": "toabort"}, "pause": {"doing": "paused", "done": "dummy"}}

        @classmethod
        def moduleMap(cls):
            return MODULE_MAP

        @classmethod
        def builtMap(cls):
            found = {"kill": {"doing": "aborting"}}
            return found

    class Proxy:
        def refine(self):
            varMap = {}
            varMap[":status"] = Spec.statusMap()["kill"]["done"]
            varMap[":module"] = Spec.moduleMap()["a"]["doing"]
            varMap[":built"] = Spec.builtMap()["kill"]["doing"]
            varMap[":missing"] = Spec.statusMap()["nothing"]["done"]
            return varMap

        def rescue(self):
            commandStatusMap = Spec.statusMap()
            names = [c for c in commandStatusMap if c != "pause"]
            for commandStr, taskStatusMap in commandStatusMap.items():
                varMap = {":status": taskStatusMap["doing"], ":done": commandStatusMap[commandStr]["done"]}
            return names

        def lookup(self, command):
            commandStatusMap = Spec.statusMap()
            varMap = {":done": commandStatusMap[command]["done"]}

        def leaks(self):
            leaked = Spec.statusMap()
            self.kept = leaked
            for commandStr, taskStatusMap in leaked.items():
                varMap = {":status": taskStatusMap["doing"]}

        def changes(self):
            changed = Spec.statusMap()
            for commandStr, taskStatusMap in changed.items():
                taskStatusMap["doing"] = "x"
                varMap = {":status": taskStatusMap["doing"]}
"""


def _mapped(tmp_path: Path, text: str, in_function: str) -> list[str]:
    """Settle *text* (an expression's source) in method *in_function* of the fixture, with the real supplies."""
    root = tmp_path / "pkg"
    root.mkdir(parents=True, exist_ok=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(_MAPPINGS))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": root}), {}))
    supplies = S.Supplies(calls)
    view = FlowView(calls.index, attribute_keys=supplies.key_of)
    tree = calls.types.tree(M.path)
    assert tree is not None
    func = next(one for one in ast.walk(tree) if isinstance(one, ast.FunctionDef) and one.name == in_function)
    node = next(one for one in ast.walk(func) if isinstance(one, ast.expr) and ast.unparse(one) == text)
    return [one.value for one in S.point_settle(view, None, supplies)(node, None)]  # type: ignore[arg-type]


def test_a_fresh_dict_is_read_by_its_decided_keys(tmp_path):
    """C (spec v0.43.4): a call landing on a method whose body returns a dict display of literals is read through
    its subscripts; a missing key gives nothing."""
    assert _mapped(tmp_path, "Spec.statusMap()['kill']['done']", "refine") == ["toabort"]
    assert _mapped(tmp_path / "b", "Spec.statusMap()['nothing']['done']", "refine") == []


def test_a_method_returning_anything_but_a_fresh_display_is_refused(tmp_path):
    """A module dict returned (the same object each call) and a dict built then returned supply nothing."""
    assert _mapped(tmp_path, "Spec.moduleMap()['a']['doing']", "refine") == []
    assert _mapped(tmp_path / "b", "Spec.builtMap()['kill']['doing']", "refine") == []


def test_a_for_target_over_a_local_mappings_items_is_read_per_member(tmp_path):
    """D over ``.items()``: the local holding the fresh dict passes the local census (a comprehension over its keys,
    a ``for`` over its items, a subscript by its key half), so a read of the value half joins every member's value,
    and so does a subscript by the key half; a key nothing decides (a parameter) gives nothing."""
    assert _mapped(tmp_path, "taskStatusMap['doing']", "rescue") == ["aborting", "paused"]
    assert _mapped(tmp_path / "b", "commandStatusMap[commandStr]['done']", "rescue") == ["toabort", "dummy"]
    assert _mapped(tmp_path / "c", "commandStatusMap[command]['done']", "lookup") == []


def test_the_local_census_refuses_a_mapping_let_out_or_changed_in_place(tmp_path):
    """An assignment letting the local out, and a store through the ``for`` target, refuse the supply."""
    assert _mapped(tmp_path, "taskStatusMap['doing']", "leaks") == []
    assert _mapped(tmp_path / "b", "taskStatusMap['doing']", "changes") == []


_LANDED = """
    class Spec:
        NAMES = ["a", "b"]

    class Proxy:
        def run(self):
            varMap = {":names": [one for one in Spec.NAMES]}
            return varMap
"""


def test_the_switch_lands_in_a_bind_reader_built_on_a_keyed_view(tmp_path):
    """Switch (2) in the tree (R364): bind_reader builds panda.sqlruns' BindReader with point_settle over a view the
    supplies key (keyed_view), so its settle reads a declared constant; a view built without the keys is refused."""
    root = tmp_path / "pkg"
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(_LANDED))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": root}), {}))
    supplies = S.Supplies(calls)
    view = S.keyed_view(calls.index, supplies)
    reader = S.bind_reader(view, supplies, lambda def_: None, lambda at: {})  # type: ignore[arg-type, return-value]
    tree = calls.types.tree(M.path)
    assert tree is not None
    func = next(one for one in ast.walk(tree) if isinstance(one, ast.FunctionDef) and one.name == "run")
    node = next(one for one in ast.walk(func) if isinstance(one, ast.Attribute) and ast.unparse(one) == "Spec.NAMES")
    assert [one.value for one in reader.settle(node, func)] == ["a", "b"]
    try:
        S.bind_reader(FlowView(calls.index), supplies, lambda def_: None, lambda at: {})  # type: ignore[arg-type]
    except ValueError:
        pass
    else:
        raise AssertionError("an unkeyed view was taken")
