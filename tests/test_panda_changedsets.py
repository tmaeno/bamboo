"""What a flush of an object's changed columns may write that no store on it gave (panda/changedsets.py;
design_changedset d2, R1675 - R1690)."""

from __future__ import annotations

import ast
import json
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core.bases import ClassBases
from bamboo.codemap.core.keys import AttributeKey, DefKey, Module
from bamboo.codemap.core.models import KEYS_SCHEMA
from bamboo.codemap.panda import changedsets as C
from bamboo.codemap.panda import view
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "wpkg"
MODULE = Module(FIXTURE, f"{PACKAGE}/m.py")
_SPEC = '''
import copy
import copy as c
from copy import copy as shallow
from typing import Any


class Spec:
    attributes = ("status", "oldStatus")

    def __init__(self) -> None:
        object.__setattr__(self, "_changedAttrs", {})

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        self._changedAttrs[name] = value

    def forceUpdate(self, name: str) -> None:
        if name in self.attributes:
            self._changedAttrs[name] = getattr(self, name)

    def take_over(self, other: "Spec") -> None:
        for attr in self.attributes:
            value = getattr(other, attr)
            object.__setattr__(self, attr, value)
            self._changedAttrs[attr] = value


class Kid(Spec):
    pass


class Plain:
    pass
'''


def _census(root: Path, source: str, past: Optional[str] = None) -> C.ChangedSets:
    (root / PACKAGE).mkdir(parents=True)
    (root / PACKAGE / "__init__.py").write_text("")
    (root / PACKAGE / "m.py").write_text(_SPEC + textwrap.dedent(source))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root / PACKAGE}), {}))
    walked = [(Module(FIXTURE, f"{PACKAGE}/past.py"), ast.parse(textwrap.dedent(past)))] if past is not None else []
    bases = ClassBases(calls.index, walked)
    return C.census(calls.index, walked, bases, calls.typed.receiver_classes, calls.typed.any_class)


def _of(held: C.ChangedSets, name: str) -> C.ChangedSet:
    record = held.of(DefKey(MODULE, name))
    assert record is not None
    return record


def _may(held: C.ChangedSets, cls: str, name: str) -> Optional[bool]:
    return held.may_write_unstored(AttributeKey(DefKey(MODULE, cls), name))


def test_with_no_way_found_the_answer_is_no_for_a_class_that_keeps_a_set(tmp_path: Path) -> None:
    held = _census(tmp_path, "")  # take_over's name comes with a store of its value
    assert [one.cls.qualname for one in held.records] == ["Spec", "Kid"] and held.unread == ()
    assert [(one.kept, one.forced, one.copies) for one in held.records] == [(C.SHARED, (), ())] * 2
    assert _may(held, "Spec", "status") is False and _may(held, "Plain", "status") is None


@pytest.mark.parametrize(("call", "names"), [
    ('spec.forceUpdate("oldStatus")', ["oldStatus"]),
    ('spec.forceUpdate(name="oldStatus")', ["oldStatus"]),
    ("spec.forceUpdate(which)", [None]),  # no constant: any column
    ("spec.forceUpdate(*which)", [None]),
])  # fmt: skip
def test_a_name_forced_into_the_set_is_written_with_no_store(tmp_path: Path, call: str, names: list) -> None:
    held = _census(tmp_path, f"""
        def run(spec: Spec, which):
            {call}
    """)
    assert [one.attribute for one in _of(held, "Spec").forced] == names
    assert [one.attribute for one in _of(held, "Kid").forced] == names  # a Spec may be a Kid
    assert _may(held, "Spec", "oldStatus") is True and _may(held, "Spec", "status") is (None in names)


@pytest.mark.parametrize(("use", "uses"), [
    ("spec._changedAttrs['status'] = 1", 1),  # in a function of no class
    ("spec._changedAttrs = other._changedAttrs", 2), ("spec._changedAttrs |= names", 1),
    ("object.__setattr__(spec, '_changedAttrs', names)", 1), ("setattr(spec, '_changedAttrs', names)", 1),
    ("spec.__setattr__('_changedAttrs', names)", 1), ("held = spec._changedAttrs", 1),
    ("held = spec._changedAttrs or {}", 1), ("held = getattr(spec, '_changedAttrs', {})", 1),
    ("enter(spec._changedAttrs)", 1), ("unknown._changedAttrs['status'] = 1", 1),
    ("name = '_changedAttrs'", 1), ("_changedAttrs = names", 1),
    ("spec._changedAttrs = {}", 0), ("object.__setattr__(spec, '_changedAttrs', {})", 0),
    ("del spec._changedAttrs['status']", 0), ("spec._changedAttrs.pop('status', None)", 0),
    ("held = 'status' in spec._changedAttrs", 0), ("held = len(spec._changedAttrs)", 0),
    ("held = 1 if spec._changedAttrs and names else 2", 0), ("held = [k for k in spec._changedAttrs]", 0),
    ("held = hasattr(spec, '_changedAttrs')", 0), ("held = dict(spec._changedAttrs)", 0),
])  # fmt: skip
def test_a_use_of_the_set_not_known_to_enter_no_name_may_enter_any(tmp_path: Path, use: str, uses: int) -> None:
    """Wherever it stands: in a function, in another class, in a file walked past (R1711's kind of hole)."""
    text = f"def run(spec: Spec, other: Spec, names, unknown):\n    {use}\n"
    held = _census(tmp_path, f"""
        def run(spec: Spec, other: Spec, names, unknown):
            {use}


        class Elsewhere:
            def run(self, spec: Spec, other: Spec, names, unknown):
                {use}
    """, text)
    for name in ("Spec", "Kid"):
        assert [one.attribute for one in _of(held, name).forced] == [None] * (3 * uses)
    assert _may(held, "Spec", "status") is bool(uses)


def test_a_set_in_the_class_body_is_every_object_s(tmp_path: Path) -> None:
    held = _census(tmp_path, """
        class Odd(Spec):
            _changedAttrs: dict

        class One(Spec):
            _changedAttrs = {}
            __slots__ = ("status", "_changedAttrs")
    """)
    assert len(_of(held, "One").forced) == 1 and _may(held, "One", "status") is True


def test_an_object_of_no_known_class_may_be_the_one_forced(tmp_path: Path) -> None:
    held = _census(tmp_path, """
        def run(spec, plain: Plain):
            spec.forceUpdate("oldStatus")
            plain.forceUpdate("status")
    """)
    assert [one.attribute for one in _of(held, "Spec").forced] == ["oldStatus"]


def test_another_store_into_the_set_may_enter_any_name(tmp_path: Path) -> None:
    held = _census(tmp_path, """
        class Odd(Spec):
            def enter(self, names):
                self._changedAttrs.update(names)

            def also(self, name):
                self._changedAttrs[name] = 1
    """)
    assert [one.attribute for one in _of(held, "Odd").forced] == [None, None] == [
        one.attribute for one in _of(held, "Spec").forced]  # an Odd is a Spec (R1760)
    assert _of(held, "Kid").forced == ()


@pytest.mark.parametrize("call", ["copy.copy(spec)", "c.copy(spec)", "shallow(spec)"])
def test_a_copy_shares_the_set_however_copy_is_imported(tmp_path: Path, call: str) -> None:
    held = _census(tmp_path, f"""
        def run(spec: Spec, kid: Kid, plain: Plain):
            {call}
            copy.copy(plain)
            copy.deepcopy(kid)
    """)
    assert [one.how for one in _of(held, "Spec").copies] == [C.COPY] == [one.how for one in _of(held, "Kid").copies]
    assert held.unread == () and _may(held, "Spec", "status") is True


@pytest.mark.parametrize("way", ["copy.copy(kid)", "kid.forceUpdate('status')", "kid._changedAttrs['status'] = 1"])
def test_a_way_on_an_object_of_a_class_below_is_the_class_s_too(tmp_path: Path, way: str) -> None:
    """R1760: a flush of a Kid's changed columns writes the columns of Spec, the class that declares them."""
    held = _census(tmp_path, f"""
        class Other(Spec):
            pass


        def run(kid: Kid):
            {way}
    """)
    assert _may(held, "Kid", "status") is True and _may(held, "Spec", "status") is True
    assert _may(held, "Other", "status") is False  # beside it, not above it


@pytest.mark.parametrize("copied", ["copy.copy(what)", "vars(what).copy()", "Spec().__dict__.update(what.__dict__)"])
def test_a_copy_of_an_object_of_no_known_class_may_be_of_any(tmp_path: Path, copied: str) -> None:
    held = _census(tmp_path, f"""
        def run(what):
            {copied}
    """)
    assert held.unread and _may(held, "Kid", "status") is (True if "Spec()" in copied else None)
    past = _census(tmp_path / "past", "", past="import copy\n\n\ndef run(what):\n    return copy.copy(what)")
    assert len(past.unread) == 1 and _may(past, "Spec", "status") is None  # walked past: mypy types nothing


@pytest.mark.parametrize(("form", "found"), [
    ("one.__dict__.update(two.__dict__)", 2), ("vars(one).update(status=1)", 1), ("one.__dict__ = {}", 1),
    ("held = dict(two.__dict__)", 1), ("held = copy.copy(vars(two))", 1), ("held = two.__dict__", 1),
    ("one.__dict__ |= two.__dict__", 2), ("held = {**two.__dict__}", 1), ("held = [k for k in two.__dict__]", 0),
    ("held = two.__dict__['status']", 0), ("held = 'status' in vars(two)", 0),
])  # fmt: skip
def test_a_shallow_copy_of_an_object_s_dict_is_a_copy(tmp_path: Path, form: str, found: int) -> None:
    held = _census(tmp_path, f"""
        def run(one: Spec, two: Spec):
            {form}
    """)
    assert [one.how for one in _of(held, "Spec").copies] == [C.DICT] * found


@pytest.mark.parametrize(("body", "kept"), [
    ("def __getstate__(self): return [self._changedAttrs]\n"
     "    def __setstate__(self, state): object.__setattr__(self, '_changedAttrs', state[0])", C.BY_STATE),
    ("def __getstate__(self): return []\n    def __setstate__(self, state): pass", C.UNREAD),
    ("def __copy__(self): return self", C.UNREAD),
    ("__reduce__ = None", C.UNREAD),
])  # fmt: skip
def test_the_hooks_are_read_over_the_whole_order(tmp_path: Path, body: str, kept: str) -> None:
    held = _census(tmp_path, f"class Hooked(Spec):\n    {body}\n\n\nclass Under(Hooked):\n    pass\n")
    assert [_of(held, name).kept for name in ("Spec", "Hooked", "Under")] == [C.SHARED, kept, kept]


def test_the_records_read_back_and_another_schema_is_refused(tmp_path: Path) -> None:
    held = _census(tmp_path, """
        def run(spec: Spec, what):
            spec.forceUpdate(what)
            copy.copy(spec)
            copy.copy(what)
    """)
    fragment: dict[str, Any] = {"changed_sets": [C.changed_set_json(one) for one in held.records],
                                "copies_unread": [C.copied_json(one) for one in held.unread]}  # fmt: skip
    read = view.ChangedSets.of_fragment(SimpleNamespace(keys_schema=KEYS_SCHEMA, **json.loads(json.dumps(fragment))))
    assert (read.records, read.unread) == (held.records, held.unread) and len(held.unread) == 1
    with pytest.raises(view.ChangedSetsMissing):
        view.ChangedSets.of_fragment(SimpleNamespace(keys_schema="0.45.30", **fragment))
