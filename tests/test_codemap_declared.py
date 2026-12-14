"""core.declared (switch (2), spec v0.43.4): a declared constant's key by what declares it, its value, and the census
its supply rests on -- one binding in its body, no other store by name, every load of a list, set or mapping
read-only by a whitelist, owner-aware (the auditor's R354 / R355 / R360 / R364)."""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path
from typing import Optional

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import expr as E
from bamboo.codemap.core.declared import Declared
from bamboo.codemap.core.evaluator import NOT_KNOWN, UNKNOWN, Env, Known, evaluate
from bamboo.codemap.core.evaluator import domains as D
from bamboo.codemap.core.evaluator.run import EnvKey
from bamboo.codemap.core.keys import AttributeKey, Binding, Module, Span
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
M = Module(FIXTURE, f"{PACKAGE}/m.py")


def _declared(
    tmp_path: Path, source: str, readers: Optional[dict[tuple[str, str], str]] = None, lib: Optional[str] = None
) -> Declared:
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(source))
    if lib is not None:
        (root / "lib.py").write_text(textwrap.dedent(lib))
    return Declared(calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {})), readers)


def _read(declared: Declared, text: str, in_function: str) -> ast.AST:
    """The load of *text* (an attribute or a name) inside function *in_function* of m.py."""
    tree = declared.calls.types.tree(M.path)
    assert tree is not None
    func = next(one for one in ast.walk(tree) if isinstance(one, ast.FunctionDef) and one.name == in_function)
    return next(
        one
        for one in ast.walk(func)
        if isinstance(one, (ast.Attribute, ast.Name)) and isinstance(one.ctx, ast.Load) and ast.unparse(one) == text
    )


def _supplied(declared: Declared, text: str, in_function: str) -> object:
    key = declared.key_of(M, _read(declared, text, in_function))
    assert key is not None
    return declared.value(key)


_BASE = """
    class Base:
        ST = 6
        NAMES = ["a", "b"]

    class Sub(Base):
        pass

    class Other:
        NAMES = []

    def read():
        return Base.ST, [one for one in Base.NAMES], [one for one in Sub.NAMES]
"""
_NAMES = D.Shape("list", 2, ("a", "b"))


def test_a_declared_constant_is_supplied_with_its_premise_in_the_token(tmp_path):
    """A class constant assigned once: its key's owner is the declaring class, its value Known with a token naming
    the census and the unseen forms (spec v0.43.3)."""
    declared = _declared(tmp_path, _BASE)
    key = declared.key_of(M, _read(declared, "Base.ST", "read"))
    assert key is not None and isinstance(key, AttributeKey) and key.name == "ST"
    held = declared.value(key)
    assert isinstance(held, Known) and held.value == 6
    assert str(held.token).startswith("declared constant (census: no other store by name; ASSUMED:")
    # a list constant is its Shape, the items carried for the reader (R364 1), its loads read-only
    names = _supplied(declared, "Base.NAMES", "read")
    assert isinstance(names, Known) and names.value == _NAMES
    assert "every load read-only: builtins" in str(names.token)


def test_a_store_to_the_name_anywhere_refuses_the_supply(tmp_path):
    """The census by name: any store to an attribute of the name (here through an object) leaves it NOT_KNOWN."""
    declared = _declared(tmp_path, _BASE + "\n    def write(obj):\n        obj.ST = 7\n")
    assert _supplied(declared, "Base.ST", "read") is NOT_KNOWN


def test_a_subclass_reads_through_and_its_change_counts(tmp_path):
    """R360 (ii): ``Sub.NAMES`` is Base's constant (Sub's MRO resolves it to Base's body), the same key; a change
    through Sub refuses Base's supply."""
    declared = _declared(tmp_path, _BASE + "\n    def grow():\n        Sub.NAMES.append('c')\n")
    via_sub = declared.key_of(M, _read(declared, "Sub.NAMES", "read"))
    via_base = declared.key_of(M, _read(declared, "Base.NAMES", "read"))
    assert via_sub == via_base
    assert _supplied(declared, "Base.NAMES", "read") is NOT_KNOWN


def test_an_unrelated_class_of_the_same_name_does_not_count(tmp_path):
    """R360 (ii): ``Other.NAMES`` resolves to Other's body, another constant: its change leaves Base's supplied."""
    declared = _declared(tmp_path, _BASE + "\n    def grow():\n        Other.NAMES.append(1)\n")
    held = _supplied(declared, "Base.NAMES", "read")
    assert isinstance(held, Known) and held.value == _NAMES


def test_a_corpus_helper_appending_to_its_argument_is_a_change(tmp_path):
    """R360 (i): a call taking the constant is a change unless its callee reads it only; a corpus helper that
    appends to its argument refuses the supply."""
    declared = _declared(tmp_path, _BASE + "\n    def add(xs):\n        xs.append(1)\n\n    def use():\n"
                         "        add(Base.NAMES)\n")  # fmt: skip
    assert _supplied(declared, "Base.NAMES", "read") is NOT_KNOWN


_LIB = """
    def helper(xs):
        return len(xs)
"""


def test_builtins_and_a_handed_reader_read_only(tmp_path):
    """R360 (i), R364 2: a builtin of READERS by its bare name, and a callee the reader hands in -- by the module it
    is imported from -- read only; the token names the handed premise.  Without the hand-in the same call counts."""
    use = "\n    def use():\n        return len(Base.NAMES), helper(Base.NAMES)\n"
    source = "\n    from pkg.lib import helper\n" + _BASE + use
    readers = {("pkg.lib", "helper"): "reads its argument only (lib 1.0, read)"}
    held = _supplied(_declared(tmp_path, source, readers, _LIB), "Base.NAMES", "read")
    assert isinstance(held, Known) and held.value == _NAMES
    handed = "pkg.lib.helper reads its argument only (lib 1.0, read)"
    assert f"every load read-only: builtins; {handed}" in str(held.token)
    other = tmp_path / "other"
    other.mkdir()
    assert _supplied(_declared(other, source, None, _LIB), "Base.NAMES", "read") is NOT_KNOWN


def test_a_reader_is_matched_by_what_the_call_names_not_by_its_name(tmp_path):
    """R364 2: ``obj.sorted(X)`` is a method; a module's own ``def sorted`` is not the builtin; a corpus ``helper``
    not imported from the handed module is not the handed one -- each refuses."""
    readers = {("pkg.lib", "helper"): "reads its argument only (lib 1.0, read)"}
    for index, use in enumerate(("obj.sorted(Base.NAMES)", "helper(Base.NAMES)")):
        root = tmp_path / str(index)
        root.mkdir()
        extra = "\n    def helper(xs):\n        xs.append(1)\n" if use.startswith("helper") else ""
        source = _BASE + extra + f"\n    def use(obj):\n        return {use}\n"
        assert _supplied(_declared(root, source, readers, _LIB), "Base.NAMES", "read") is NOT_KNOWN, use
    root = tmp_path / "own"
    root.mkdir()
    own = "\n    def sorted(xs):\n        xs.append(1)\n\n    def use():\n        return sorted(Base.NAMES)\n"
    source = _BASE + own
    assert _supplied(_declared(root, source), "Base.NAMES", "read") is NOT_KNOWN


def test_an_instance_access_counts_by_name(tmp_path):
    """R360: ``obj.NAMES.append`` cannot be resolved to an owner, so it counts against every constant of the name."""
    declared = _declared(tmp_path, _BASE + "\n    def grow(obj):\n        obj.NAMES.append(1)\n")
    assert _supplied(declared, "Base.NAMES", "read") is NOT_KNOWN


def test_a_module_constant_and_a_global_write(tmp_path):
    """A free name its module assigns once is keyed by the module; a ``global`` of the name in any function
    refuses it."""
    source = """
        ST = 3

        def read():
            return ST
    """
    declared = _declared(tmp_path, source)
    key = declared.key_of(M, _read(declared, "ST", "read"))
    assert key == AttributeKey(M, "ST")
    held = declared.value(key)
    assert isinstance(held, Known) and held.value == 3
    other = tmp_path / "other"
    other.mkdir()
    rebound = _declared(other, source + "\n        def reset():\n            global ST\n            ST = 4\n")
    assert _supplied(rebound, "ST", "read") is NOT_KNOWN


def test_any_other_binding_of_the_name_in_its_body_refuses_it(tmp_path):
    """R364 3: the declaring body binds the name at the one assignment and nowhere else -- a ``for`` target, a def,
    an import as the name, a walrus, a ``del``, an augmented store, each refuses; a class body the same."""
    others = ("for ST in range(2):\n    pass", "def ST():\n    pass", "import os as ST", "(ST := 4)", "del ST",
              "ST += 1")  # fmt: skip
    for index, other in enumerate(others):
        root = tmp_path / str(index)
        root.mkdir()
        source = "ST = 3\n" + other + "\n\ndef read():\n    return ST\n"
        declared = _declared(root, source)
        key = declared.key_of(M, _read(declared, "ST", "read"))
        assert key is None or declared.value(key) is NOT_KNOWN, other  # an import as the name: no key at all
    root = tmp_path / "class"
    root.mkdir()
    source = "class Base:\n    ST = 6\n\n    def ST(self):\n        pass\n\ndef read():\n    return Base.ST\n"
    assert _supplied(_declared(root, source), "Base.ST", "read") is NOT_KNOWN


class _Named(Env):
    def __init__(self, values: dict[str, object]) -> None:
        self.values = {_binding(name): Known(value) for name, value in values.items()}

    def value(self, key: EnvKey) -> object:
        return self.values.get(key, NOT_KNOWN) if isinstance(key, Binding) else NOT_KNOWN


def _binding(name: str) -> Binding:
    return Binding(Span(M, 1, 0, 1, 1), name)


_PROBE = """
    L = ["a", "b"]
    T = ("a", "b")
    S = {"a", "b", "a"}

    def read():
        return len(L), T, len(S)
"""


def test_a_declared_list_tuple_or_set_decides_only_as_python_does(tmp_path):
    """R364 1: a list or set is its Shape, a tuple a tuple: every comparison Point decides on them is Python's on the
    real values (a list never equals a tuple)."""
    declared = _declared(tmp_path, _PROBE)
    supplied = {name: _supplied(declared, name, "read") for name in ("L", "T", "S")}
    assert all(isinstance(one, Known) for one in supplied.values()), supplied
    assert supplied["S"].value == D.Shape("set", 2, ("a", "b"))  # type: ignore[attr-defined]
    env = _Named({name: one.value for name, one in supplied.items()})  # type: ignore[attr-defined]
    real = {"L": ["a", "b"], "T": ("a", "b"), "S": {"a", "b"}}
    builder = E.Builder(lambda node: None, lambda node: (_binding(node.id),), lambda node: _binding("w"))
    decided = 0
    for left in ("L", "T", "S"):
        for right in ("['a', 'b']", "('a', 'b')", "{'a', 'b'}", "[]", "()", "L", "T", "S", "None"):
            for op in ("==", "!=", "is", "is not"):
                text = f"{left} {op} {right}"
                got = evaluate(builder.build(ast.parse(text, mode="eval").body), env).value
                if got is not UNKNOWN:
                    decided += 1
                    assert got == eval(text, {}, dict(real)), text  # noqa: S307 -- literals and three names
        for item in ("'a'", "'c'"):
            text = f"{item} in {left}"
            got = evaluate(builder.build(ast.parse(text, mode="eval").body), env).value
            if got is not UNKNOWN:
                decided += 1
                assert got == eval(text, {}, dict(real)), text  # noqa: S307
    assert decided >= 20  # the probe decides, not only stays unknown


def test_a_load_letting_a_list_out_refuses_it_and_a_read_only_reexport_passes(tmp_path):
    """R364 4: every load of a list, set or mapping that may be the constant must be read-only -- an assignment to a
    name or an attribute, a return, a display holding it, a method call (``",".join(X)``) each refuse.  A
    re-export in a class body passes where every load of the alias is read-only in turn, one level."""
    outs = ("y = NAMES", "self.y = NAMES", "return NAMES", "z = [NAMES]", "z = ','.join(NAMES)")
    for index, out in enumerate(outs):
        root = tmp_path / str(index)
        root.mkdir()
        source = f"NAMES = ['a']\n\ndef read(self):\n    {out}\n    return len(NAMES)\n"
        assert _supplied(_declared(root, source), "NAMES", "read") is NOT_KNOWN, out
    root = tmp_path / "reexport"
    root.mkdir()
    source = "NAMES = ['a']\n\nclass Spec:\n    names = NAMES\n\ndef read():\n    return len(NAMES), len(Spec.names)\n"
    assert _supplied(_declared(root, source), "NAMES", "read") == Known(D.Shape("list", 1, ("a",)), _token())
    root = tmp_path / "grown"
    root.mkdir()
    grown = source + "\ndef grow():\n    Spec.names.append('b')\n"
    assert _supplied(_declared(root, grown), "NAMES", "read") is NOT_KNOWN


#: The census's boundary in a fixture corpus (no package read in part): the end of every token (R436 1).
_BOUNDARY = (
    "no store, of any form, in a file the census does not read: code outside the pin, and test modules (not run in "
    "the deployment); no load changing a value in place in the pin's files the corpus walks past, whose stores are "
    "read"
)


def _token() -> str:
    head = "declared constant (census: no other store by name; every load read-only: builtins; ASSUMED: none"
    return f"{head}; {_BOUNDARY})"


def test_a_closure_local_or_class_name_is_not_the_modules(tmp_path):
    """R364 5: a free name read where an enclosing function, lambda or comprehension binds it -- a closure's -- or
    directly in a class body binding it, is not the module's, so it has no key; a ``global`` makes it the module's."""
    source = """
        X = "module"

        def outer():
            X = "local"

            def inner():
                return X

            later = lambda: X
            return inner, later, [X for _ in range(1)]

        def plain():
            return X

        def rebinds():
            global X
            return X

        class Holder:
            X = "class"
            seen = X
    """
    declared = _declared(tmp_path, source)
    tree = declared.calls.types.tree(M.path)
    assert tree is not None
    keyed = {
        (node.lineno, node.col_offset): declared.key_of(M, node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id == "X" and isinstance(node.ctx, ast.Load)
    }
    module_key = AttributeKey(M, "X")
    lines = textwrap.dedent(source).splitlines()
    by_line = {lines[line - 1].strip(): key for (line, _col), key in keyed.items()}
    returns = [keyed[(line, col)] for line, col in sorted(keyed) if lines[line - 1].strip() == "return X"]
    inner, plain_, rebinds = returns
    assert inner is None and plain_ == module_key and rebinds == module_key
    assert by_line["later = lambda: X"] is None
    assert by_line["return inner, later, [X for _ in range(1)]"] is None
    assert by_line["seen = X"] is None


_MAPPINGS = """
    MAP = {"kill": {"doing": "aborting"}, "n": 1}
    LISTED = {"a": ["x", "y"]}
    STORED = {"a": 1}
    DEEP = {"a": {"b": 1}}
    APPENDED = {"a": [1]}
    HANDED = {"a": [1]}
    NAMES = ["a"]

    def read():
        return MAP["n"], LISTED["a"][0], STORED["a"], DEEP["a"]["b"], APPENDED["a"][0], HANDED["a"][0], NAMES[0]

    def change():
        STORED["a"] = 2
        DEEP["a"]["b"] = 2
        APPENDED["a"].append(2)
        helper(HANDED["a"])
        helper(NAMES[0])

    def helper(x):
        x.append(1)
"""


def test_a_declared_mapping_is_supplied_and_a_change_in_place_refuses_it(tmp_path):
    """Spec v0.43.4: a dict display declared once is a Mapping (a list value its Shape, items carried), under the
    census: a store through a subscript, two levels down, an append through a subscript, a call taking ``M[k]``,
    each refuse; a list's item handed on is a str, no change."""
    declared = _declared(tmp_path, _MAPPINGS)
    held = _supplied(declared, "MAP", "read")
    assert isinstance(held, Known) and "declared constant" in str(held.token)
    assert held.value == D.Mapping((("kill", D.Mapping((("doing", "aborting"),))), ("n", 1)))
    listed = D.Mapping((("a", D.Shape("list", 2, ("x", "y"))),))
    assert _supplied(declared, "LISTED", "read") == Known(listed, held.token)
    for name in ("STORED", "DEEP", "APPENDED", "HANDED"):
        assert _supplied(declared, name, "read") is NOT_KNOWN, name
    assert _supplied(declared, "NAMES", "read") == Known(D.Shape("list", 1, ("a",)), held.token)


def test_a_lists_item_names_need_one_binding_only_and_an_alias_shares_its_changes(tmp_path):
    """A display's items were read once when it ran: their names need one binding in the body, no census -- a store
    to an attribute of the same name elsewhere leaves the list supplied.  An alias (``X = Y``) is the same object:
    a change through Y refuses X."""
    source = """
        class Status:
            queued = "queued"
            done = "done"
            reusable = [queued, done]

        def read():
            return len(Status.reusable)

        def other(job):
            job.done = True
    """
    held = _supplied(_declared(tmp_path, source), "Status.reusable", "read")
    assert held == Known(D.Shape("list", 2, ("queued", "done")), _token())
    root = tmp_path / "alias"
    root.mkdir()
    alias = "NAMES = ['a']\nALIAS = NAMES\n\ndef read():\n    return len(ALIAS)\n\ndef grow():\n    NAMES.append('b')\n"
    assert _supplied(_declared(root, alias), "ALIAS", "read") is NOT_KNOWN


def test_a_mapping_view_is_read_only_where_it_hands_out_nothing_that_changes(tmp_path):
    """``v in M.values()`` and any use of a view over settled values change nothing; a view over list values handed
    to another call lets a list out and refuses."""
    source = "M = {'a': 'x'}\n\ndef read(v):\n    return v in M.values(), list(M.items()), M['a']\n"
    assert _supplied(_declared(tmp_path, source), "M", "read") == Known(D.Mapping((("a", "x"),)), _token())
    root = tmp_path / "lists"
    root.mkdir()
    lists = "M = {'a': ['x']}\n\ndef read(f):\n    return f(M.values()), M['a'][0]\n"
    assert _supplied(_declared(root, lists), "M", "read") is NOT_KNOWN


def test_a_binary_operation_over_settled_contents_is_read_only(tmp_path):
    """``A + B`` of two list constants builds a new list of their literal items: neither changes, both supplied.
    ``m | {}`` of a mapping holding a list hands the list out in the new one: refused."""
    source = "A = ['a']\nB = ['b']\n\ndef read():\n    return len(A + B), len(A), len(B)\n"
    declared = _declared(tmp_path, source)
    assert _supplied(declared, "A", "read") == Known(D.Shape("list", 1, ("a",)), _token())
    assert _supplied(declared, "B", "read") == Known(D.Shape("list", 1, ("b",)), _token())
    root = tmp_path / "merged"
    root.mkdir()
    merged = "M = {'a': ['x']}\n\ndef read():\n    return M | {}, M['a'][0]\n"
    assert _supplied(_declared(root, merged), "M", "read") is NOT_KNOWN


def test_a_binary_operation_needs_its_other_operand_of_a_builtin_type(tmp_path):
    """R365: Python hands the constant to the other operand's (reflected) dunder, which may change it -- so ``A + obj``
    with an unknown obj refuses A, while ``A + B`` of two declared lists, a display, a literal, or a chain of those
    (``A + B + ['c']``) leaves both supplied; an instance's attribute is not known."""
    for index, use in enumerate(("A + obj", "obj + A", "A + self.B")):
        root = tmp_path / str(index)
        root.mkdir()
        source = f"A = ['a']\nB = ['b']\n\ndef read(self, obj):\n    return len({use}), len(A)\n"
        assert _supplied(_declared(root, source), "A", "read") is NOT_KNOWN, use
    root = tmp_path / "known"
    root.mkdir()
    reads = "len(A + B + ['c']), len(('x',) + tuple(A)), len(A), len(B)"
    source = f"A = ['a']\nB = ['b']\n\ndef read():\n    return {reads}\n"
    declared = _declared(root, source)
    assert _supplied(declared, "A", "read") == Known(D.Shape("list", 1, ("a",)), _token())
    assert _supplied(declared, "B", "read") == Known(D.Shape("list", 1, ("b",)), _token())
    root = tmp_path / "rebound"
    root.mkdir()
    rebound = "A = ['a']\nB = ['b']\n\ndef read():\n    return len(A + B), len(A)\n"
    rebound += "\ndef reset(m):\n    m.B = object()\n"
    assert _supplied(_declared(root, rebound), "A", "read") is NOT_KNOWN  # B's type is not sure once B is stored


def test_a_dunder_store_or_delete_with_the_literal_name_is_a_store_by_name(tmp_path):
    """R430 4: ``__setattr__`` / ``__delattr__`` called through a class (``object.__setattr__(obj, "ST", v)``) or bound
    (``obj.__setattr__("ST", v)``, ``obj.__delattr__("ST")``) store or delete by name, as ``setattr`` / ``delattr`` do:
    each refuses the supply."""
    stores = (
        'object.__setattr__(obj, "ST", 7)',
        'obj.__setattr__("ST", 7)',
        'obj.__delattr__("ST")',
        'type(obj).__delattr__(obj, "ST")',
        'setattr(obj, "ST", 7)',
    )
    for index, store in enumerate(stores):
        root = tmp_path / str(index)
        root.mkdir()
        declared = _declared(root, _BASE + f"\n    def write(obj):\n        {store}\n")
        assert _supplied(declared, "Base.ST", "read") is NOT_KNOWN, store


def test_a_computed_name_or_a_store_by_name_taken_as_a_value_is_named_in_the_token(tmp_path):
    """R430 4: a dunder with a computed name (bound, through a class, or through ``super()``), and ``setattr`` /
    ``__setattr__`` taken as a value (bound to a name, passed on) are forms the census does not see through: the
    supply stands, and its token names each form with its count (ASSUMED, spec v0.43.3).  A method defining
    ``__setattr__`` is no load."""
    source = _BASE + """
    def write(obj, name):
        object.__setattr__(obj, name, 7)
        obj.__delattr__(name)

    class Spec:
        def __setattr__(self, name, value):
            super().__setattr__(name, value)

    def alias(obj):
        store = object.__setattr__
        return store, list(map(setattr, [obj], ["x"], [1]))
"""
    held = _supplied(_declared(tmp_path, source), "Base.ST", "read")
    assert isinstance(held, Known) and held.value == 6
    token = str(held.token)
    assert "__setattr__ / __delattr__ with a computed name 3" in token, token
    assert "a store by name taken as a value 2" in token, token


def test_a_forwarders_call_with_the_literal_name_is_a_store_and_a_computed_one_is_assumed(tmp_path):
    """R430 4: a function storing by name with its own parameter as the name (SpecBase's ``_orig_setattr``) is a
    forwarder: its bound call with the literal name, by position or by keyword, is a store by name and refuses the
    supply; a computed name is named ASSUMED, beside the forwarder's own computed dunder."""
    forwarder = """
    class Spec:
        def _orig(self, name, value):
            super().__setattr__(name, value)
"""
    for index, call in enumerate(('obj._orig("ST", 7)', 'obj._orig(name="ST", value=7)')):
        root = tmp_path / str(index)
        root.mkdir()
        declared = _declared(root, _BASE + forwarder + f"\n    def write(obj):\n        {call}\n")
        assert _supplied(declared, "Base.ST", "read") is NOT_KNOWN, call
    root = tmp_path / "computed"
    root.mkdir()
    source = _BASE + forwarder + "\n    def write(obj, name):\n        obj._orig(name, 7)\n"
    held = _supplied(_declared(root, source), "Base.ST", "read")
    assert isinstance(held, Known) and held.value == 6
    token = str(held.token)
    assert "a store by name through a forwarder with a computed name 1" in token, token
    assert "__setattr__ / __delattr__ with a computed name 1" in token, token


def _part_corpus(tmp_path: Path, walked: str, test: str = "") -> Declared:
    """A corpus reading pandacommon in part (calls.left_out): pandautils/base.py is read, plugin_factory.py is walked
    past, with *walked* as its body; *test* goes to a test module the corpus leaves out."""
    root = tmp_path / "pandacommon"
    (root / "pandautils").mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "pandautils" / "__init__.py").write_text("")
    (root / "pandautils" / "base.py").write_text(textwrap.dedent(_BASE))
    (root / "pandautils" / "plugin_factory.py").write_text(textwrap.dedent(walked))
    if test:
        (root / "tests").mkdir()
        (root / "tests" / "test_base.py").write_text(textwrap.dedent(test))
    return Declared(calls_mod.Calls(calls_mod.Types(fixture_roots({"pandacommon": root}), {})))


def _base_supply(declared: Declared) -> object:
    tree = declared.calls.types.tree("pandacommon/pandautils/base.py")
    assert tree is not None
    func = next(one for one in ast.walk(tree) if isinstance(one, ast.FunctionDef) and one.name == "read")
    load = next(one for one in ast.walk(func) if isinstance(one, ast.Attribute) and ast.unparse(one) == "Base.ST")
    key = declared.key_of(Module(FIXTURE, "pandacommon/pandautils/base.py"), load)
    assert key is not None
    return declared.value(key)


def test_a_walked_past_files_store_refuses_a_supply_and_a_test_modules_does_not(tmp_path):
    """R438: the census reads the pin's files the corpus walks past for their stores, so a literal store there refuses
    a declared supply; a test module stays unread (the deployment does not run it); every token ends with what the
    census still does not see, naming the package read in part."""
    clean = _part_corpus(tmp_path / "clean", "def make(inst, value):\n    inst.OTHER = value\n")
    held = _base_supply(clean)
    clause = clean.census().boundary()
    assert clause == (
        "no store, of any form, in a file the census does not read: code outside the pin, and test modules (not run "
        "in the deployment); no load changing a value in place in the pin's files the corpus walks past (read in "
        "part: pandacommon), whose stores are read"
    )
    assert isinstance(held, Known) and held.value == 6 and str(held.token).endswith(f"; {clause})")
    assert [module.path for module, _tree in clean.census().walked] == ["pandacommon/pandautils/plugin_factory.py"]
    tested = _part_corpus(tmp_path / "tested", "x = 1\n", test="def test_it(inst):\n    inst.ST = 2\n")
    assert isinstance(_base_supply(tested), Known)  # a test module's store is not read
    stored = _part_corpus(tmp_path / "stored", "def make(inst, value):\n    inst.ST = value\n")
    assert _base_supply(stored) is NOT_KNOWN
    assert stored.census().stored["ST"] == 1
    by_name = _part_corpus(tmp_path / "by_name", "def make(inst, value):\n    setattr(inst, 'ST', value)\n")
    assert _base_supply(by_name) is NOT_KNOWN


def test_a_stamped_names_store_in_a_walked_past_file_refuses_the_stamp(tmp_path):
    """R438 2: a walked-past file has no mypy types, so a store of a stamped name there refuses the stamp (its
    receiver's classes are not known); a stamped name with no store keeps it.  The stamp token ends with the census's
    boundary."""
    from bamboo.codemap.panda import settle as S

    declared = _part_corpus(tmp_path, "def make(inst, value):\n    inst.ST = value\n")
    stamps = S.Stamps(declared.calls, declared)
    stamps.stamped = {"ST": "a stamp", "NAMES": "a stamp"}
    stamps._stores = None
    tree = declared.calls.types.tree("pandacommon/pandautils/base.py")
    assert tree is not None
    base = next(one for one in ast.walk(tree) if isinstance(one, ast.ClassDef) and one.name == "Base")
    owned = ("pandacommon/pandautils/base.py", base)
    assert [module.path for module, _node, _receiver in stamps.stores()["ST"]] == [
        "pandacommon/pandautils/plugin_factory.py"
    ]
    assert stamps._unbroken(owned, "ST") is False
    assert stamps._unbroken(owned, "NAMES") is True  # the control: no store, the stamp stands
    assert stamps.token().endswith(f"; {declared.census().boundary()})")


def test_the_boundary_names_the_test_code_that_does_run(tmp_path):
    """R439: test code the corpus leaves out but that runs (callfacts.TEST_CODE_RUN: pandaserver/test/'s hand-run
    scripts) is named in the boundary where its package is in the corpus; elsewhere the clause has no note."""
    root = tmp_path / "pandaserver"
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text("X = 1\n")
    server = Declared(calls_mod.Calls(calls_mod.Types(fixture_roots({"pandaserver": root}), {})))
    assert "test modules (not run in the deployment; pandaserver/test/'s hand-run scripts left out by the 2026-10-14 " \
        "decision)" in server.census().boundary()
