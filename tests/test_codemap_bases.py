"""core.bases: what a class statement is built on when Python runs it, its order, and what is below it (R1657)."""

from __future__ import annotations

import ast
import textwrap

import pytest

from bamboo.codemap.core import rebound
from bamboo.codemap.core.bases import ClassBases
from bamboo.codemap.core.corpus import DefIndex
from bamboo.codemap.core.keys import DefKey, Module
from tests.codemap_roots import FIXTURE

_BASE = """
    class Root:
        pass


    class Other:
        pass
"""


def _module(path: str) -> Module:
    return Module(FIXTURE, path)


def _bases(files: dict[str, str], past: dict[str, str] | None = None) -> ClassBases:
    trees = [(_module(path), ast.parse(textwrap.dedent(text))) for path, text in files.items()]
    walked = [(_module(path), ast.parse(textwrap.dedent(text))) for path, text in (past or {}).items()]
    stores = rebound.module_stores([*trees, *walked], [module.path for module, _tree in trees], [m for m, _t in trees])
    return ClassBases(DefIndex(trees), walked, stores)


def _key(path: str, name: str, ordinal: int = 0) -> DefKey:
    return DefKey(_module(path), name, ordinal)


ROOT = _key("pkg/base.py", "Root")
OTHER = _key("pkg/base.py", "Other")
KID = _key("pkg/kid.py", "Kid")


def _kid(text: str, **files: str) -> ClassBases:
    return _bases({"pkg/__init__.py": "", "pkg/base.py": _BASE, "pkg/kid.py": text,
                   **{f"pkg/{name}.py": held for name, held in files.items()}})  # fmt: skip


@pytest.mark.parametrize("text", [
    "from pkg.base import Root\n\nclass Kid(Root): pass",
    "from pkg.base import Root as R\n\nclass Kid(R): pass",  # an alias
    "from .base import Root\n\nclass Kid(Root): pass",
    "from . import base\n\nclass Kid(base.Root): pass",
    "import pkg.base\n\nclass Kid(pkg.base.Root): pass",
    "import pkg.base as b\n\nclass Kid(b.Root): pass",
    "from pkg import base\n\nParent = base.Root\n\nclass Kid(Parent): pass",  # a variable
    "from pkg.base import Root\n\nclass Kid(Root[int]): pass",  # a subscript is the class subscripted
    "from pkg.hop import Root\n\nclass Kid(Root): pass",  # a re-export
])  # fmt: skip
def test_a_base_is_read_through_what_binds_its_name(text):
    held = _kid(text, hop="from pkg.hop2 import Root", hop2="from .base import Root")
    assert held.order(KID) == [KID, ROOT]
    assert held.below(ROOT) == ([ROOT, KID], []) and held.below(OTHER) == ([OTHER], [])
    assert held.not_sure() == []


def test_a_nested_class_has_the_index_s_own_key():
    held = _kid("""
        from pkg.base import Root


        def main():
            class Kid(Root):
                class In(Root):
                    pass
    """)
    kid, inner = _key("pkg/kid.py", "main.<locals>.Kid"), _key("pkg/kid.py", "main.<locals>.Kid.In")
    assert held.below(ROOT) == ([ROOT, kid, inner], []) and held.order(inner) == [inner, ROOT]


def test_an_arm_only_a_type_checker_runs_binds_nothing():
    """class TaskBuffer(_DBProxyAPI): a DBProxy to mypy, built on object by Python."""
    held = _kid("""
        from typing import TYPE_CHECKING

        if TYPE_CHECKING:
            from pkg.base import Root

            Api = Root
        else:
            Api = object


        class Kid(Api):
            pass
    """)
    assert held.order(KID) == [KID] and held.below(ROOT) == ([ROOT], []) and held.not_sure() == []


@pytest.mark.parametrize("text", [
    "from pkg.base import Root, Other\n\nif FLAG:\n    P = Root\nelse:\n    P = Other",
    "try:\n    from pkg.base import Root as P\nexcept ImportError:\n    from pkg.base import Other as P",
    "from pkg.base import Root, Other\n\nP = Root\nfor P in (Other,):\n    pass\nP = Other",
])  # fmt: skip
def test_of_several_bindings_it_may_be_each(text):
    held = _kid(f"{text}\n\nclass Kid(P): pass")
    assert held.order(KID) is None
    assert held.below(ROOT) == ([ROOT], [KID]) and held.below(OTHER) == ([OTHER], [KID])
    assert len(held.not_sure()) == 1


@pytest.mark.parametrize("text", [
    "from pkg.base import Root\n\nif FLAG:\n    P = Root",  # one binding, under a condition
    "from pkg.base import Root\n\nwhile FLAG:\n    P = Root",
])  # fmt: skip
def test_one_binding_under_a_condition_is_not_sure(text):
    held = _kid(f"{text}\n\nclass Kid(P): pass")
    assert held.order(KID) is None and held.below(ROOT) == ([ROOT], [KID]) and held.below(OTHER) == ([OTHER], [])


@pytest.mark.parametrize("text", [
    "from pkg.base import Root\n\nP = make(Root)\n\nclass Kid(P): pass",  # a call's value
    "from pkg.base import *\n\nclass Kid(Root): pass",
    # beside a binding of the name it may bind it again, whichever comes first (R1711 1)
    "from pkg.base import Root\nfrom pkg.gone import *\n\nclass Kid(Root): pass",
    "from pkg.gone import *\nfrom pkg.base import Root\n\nclass Kid(Root): pass",
    "from pkg.gone import *\n\nclass Root: pass\n\nclass Kid(Root): pass",
    "from pkg.base import Root\n\nfor P in (Root,):\n    pass\n\nclass Kid(P): pass",
    "from pkg.base import Root\n\n\ndef f(P):\n    class Kid(P): pass",
    "class Kid(*BASES): pass",
    "from pkg.gone import Root\n\nclass Kid(Root): pass",  # a file of the corpus's package that is not there
    "from pkg.base import Root\n\n(P := Root)\nP = P\n\nclass Kid(P): pass",
])  # fmt: skip
def test_a_clause_not_followed_may_be_any_class(text):
    held = _kid(text)
    (kid,) = [key for key in held.below(ROOT)[1] if key.qualname.endswith("Kid")]
    assert held.order(kid) is None
    assert held.below(ROOT) == ([ROOT], [kid]) and held.below(OTHER) == ([OTHER], [kid])
    assert len(held.not_sure()) == 1


def test_a_name_by_way_of_a_module_with_an_import_star_may_be_any_class():
    """R1711 1: the star of the module on the way may bind the name again, or bind one the module does not name; so
    may a package's own over the module of that name in it."""
    kid = "from pkg.hop import Root\n\nclass Kid(Root): pass"
    star, name = "from pkg.gone import *", "from pkg.base import Root"
    for hop in (f"{name}\n{star}", f"{star}\n{name}", star):
        held = _kid(kid, hop=hop)
        assert held.order(KID) is None and len(held.not_sure()) == 1
        assert held.below(ROOT) == ([ROOT], [KID]) and held.below(OTHER) == ([OTHER], [KID])
    files = {"pkg/__init__.py": "from pkg.gone import *", "pkg/base.py": _BASE,
             "pkg/kid.py": "from pkg import base\n\nclass Kid(base.Root): pass"}  # fmt: skip
    assert _bases(files).order(KID) is None and _bases({**files, "pkg/__init__.py": ""}).order(KID) == [KID, ROOT]


def test_what_a_class_is_built_on_is_never_below_it():
    """Kid's own clause is not followed, but Kid is above Low: it is not below Low."""
    held = _kid("class Kid(make()): pass\n\nclass Low(Kid): pass")
    low = _key("pkg/kid.py", "Low")
    assert held.below(low) == ([low], []) and held.below(KID) == ([KID, low], [])


def test_the_class_statement_is_a_binding_of_its_own_name():
    """A class rebound after its statement: what is built on the name may be on neither."""
    held = _kid("from pkg.base import Root\n\nclass P(Root): pass\n\nP = wrap(P)\n\nclass Kid(P): pass")
    assert held.below(ROOT) == ([ROOT, _key("pkg/kid.py", "P")], [KID]) and held.below(OTHER)[1] == [KID]


@pytest.mark.parametrize(("decorator", "sure"), [
    ("from dataclasses import dataclass as d\n\n@d(slots=True)", True),
    ("import dataclasses\n\n@dataclasses.dataclass", True),
    ("import functools\n\n@functools.total_ordering", True),
    ("from pkg.base import wrap as d\n\n@d", False),
    ("from attr import s as d\n\n@d", False),
])  # fmt: skip
def test_a_decorated_class_is_its_class_only_under_a_decorator_that_keeps_it(decorator, sure):
    held = _kid(f"from pkg.base import Root\n{decorator}\nclass P(Root): pass\n\nclass Kid(P): pass")
    p = _key("pkg/kid.py", "P")
    assert held.order(KID) == ([KID, p, ROOT] if sure else None)
    assert held.below(ROOT) == (([ROOT, p, KID], []) if sure else ([ROOT, p], [KID]))


@pytest.mark.parametrize("base", ["Exception", "threading.Thread", "Generic[T]", "NamedTuple", "Protocol"])
def test_a_base_outside_the_corpus_leaves_the_order_unread_and_what_is_below_read(base):
    held = _kid(f"""
        import threading
        from typing import Generic, NamedTuple, Protocol, TypeVar
        from pkg.base import Root

        T = TypeVar("T")


        class Kid(Root, {base}): pass


        class Low(Kid): pass
    """)
    low = _key("pkg/kid.py", "Low")
    assert held.order(KID) is None and held.order(low) is None
    assert held.below(ROOT) == ([ROOT, KID, low], []) and held.not_sure() == []


def test_two_classes_of_one_name_are_told_apart():
    held = _kid("""
        from pkg.base import Root


        class Kid(Root): pass
    """, twin="class Root: pass\n\nclass Kid(Root): pass")  # fmt: skip
    twin = _key("pkg/twin.py", "Root")
    assert held.below(ROOT) == ([ROOT, KID], []) and held.below(twin) == ([twin, _key("pkg/twin.py", "Kid")], [])


def test_the_order_is_python_s():
    files = {"pkg/__init__.py": "", "pkg/kid.py": textwrap.dedent("""
        class A(object): pass
        class B(A): pass
        class C(A): pass
        class D(B, C): pass
        class E(C, D): pass
    """)}  # fmt: skip
    held = _bases(files)
    names = {name: _key("pkg/kid.py", name) for name in "ABCDE"}
    assert held.order(names["D"]) == [names[one] for one in "DBCA"]
    assert held.order(names["E"]) is None  # Python refuses it: no order
    assert held.below(names["A"])[0] == [names[one] for one in "ABCDE"]


def test_a_global_and_a_store_from_another_file_are_bindings():
    held = _kid("from pkg.base import Root, Other\n\nP = Root\n\n\ndef swap():\n    global P\n    P = Other\n\n\n"
                "class Kid(P): pass")  # fmt: skip
    assert held.below(ROOT) == ([ROOT], [KID]) and held.below(OTHER) == ([OTHER], [KID])
    held = _kid("from pkg.base import Root\n\nP = Root\n\n\nclass Kid(P): pass",
                far="from pkg import base, kid\n\n\ndef swap():\n    kid.P = base.Other")  # fmt: skip
    assert held.below(ROOT) == ([ROOT], [KID]) and held.below(OTHER) == ([OTHER], [KID])


def test_a_store_s_value_is_read_where_it_is_written():
    held = _kid("from pkg.base import Root, Other\n\nP = Root\n\n\ndef swap(Other):\n    global P\n    P = Other\n\n\n"
                "class Kid(P): pass")  # fmt: skip
    assert held.below(_key("pkg/base.py", "Other"))[1] == [KID]  # any class: the parameter's, not the module's Other
    assert "bound by arg" in held.not_sure()[0][3]


def test_a_name_is_looked_up_from_where_it_is_written():
    held = _kid("""
        from pkg.base import Other, Root


        class Box:
            Root = Other

            class Kid(Root): pass

            def f(self):
                class Far(Root): pass


        def g():
            Root = Other

            class Near(Root): pass

            def h():
                global Root

                class Out(Root): pass
    """)
    under = {key.qualname for key in held.below(ROOT)[0]} - {"Root"}
    others = {key.qualname for key in held.below(OTHER)[0]} - {"Other"}
    assert under == {"Box.f.<locals>.Far", "g.<locals>.h.<locals>.Out"}
    assert others == {"Box.Kid", "g.<locals>.Near"} and held.not_sure() == []


def test_a_class_body_s_name_bound_under_a_condition_may_be_the_module_s():
    held = _kid("from pkg.base import Other, Root\n\nclass Box:\n    if FLAG:\n        Root = Other\n\n"
                "    class Kid(Root): pass")  # fmt: skip
    kid = _key("pkg/kid.py", "Box.Kid")
    assert held.below(ROOT) == ([ROOT], [kid]) and held.below(OTHER) == ([OTHER], [kid])


def test_a_way_through_a_file_walked_past_is_read():
    past = {"pkg/plug/agent.py": "from pkg.base import Root\n\n\nclass Agent(Root): pass"}
    held = _bases({"pkg/__init__.py": "", "pkg/base.py": _BASE,
                   "pkg/kid.py": "from pkg.plug import agent\n\n\nclass Kid(agent.Agent): pass"}, past)  # fmt: skip
    assert held.below(ROOT) == ([ROOT, KID], []) and held.order(KID) is None and held.not_sure() == []
    past = {"pkg/plug/agent.py": "class Agent(make()): pass"}
    held = _bases({"pkg/__init__.py": "", "pkg/base.py": _BASE,
                   "pkg/kid.py": "from pkg.plug import agent\n\n\nclass Kid(agent.Agent): pass"}, past)  # fmt: skip
    assert held.below(ROOT) == ([ROOT], [KID])
    assert held.not_sure() == [("pkg/plug/agent.py", 1, "Agent(make())", "Call make()")]


def test_what_binds_nothing_leaves_the_base_sure():
    """An annotation alone, a comprehension's target and a del."""
    held = _kid("from pkg.base import Root\n\nP: type\nP = Root\nQ = [P for P in ()]\n\n\nclass Kid(P): pass\n\n\n"
                "del P")  # fmt: skip
    assert held.order(KID) == [KID, ROOT] and held.not_sure() == []


def test_a_class_the_corpus_does_not_hold_has_no_known_family():
    gone = _key("pkg/base.py", "Gone")
    held = _kid("")
    assert held.order(gone) is None and held.below(gone) == ([gone], [gone])


def test_the_classes_above_one_are_those_it_is_below_or_may_be():
    held = _kid("""
        import threading
        from pkg.base import Root, Other
        if Root:
            Base = Root
        else:
            Base = Other
        class Mid(Base): pass
        class Kid(Mid, threading.Thread): pass
    """)
    assert set(held.above(KID)) == {_key("pkg/kid.py", "Mid"), ROOT, OTHER} and held.above(ROOT) == []
    assert held.above(_key("pkg/kid.py", "Gone")) == []


@pytest.mark.parametrize(("text", "only"), [
    ("import signal\nhook = signal.SIG_DFL", True), ("hook = str", True), ("from errors import hook", True),
    ("import signal\nif signal:\n    hook = signal.SIG_DFL\nelse:\n    hook = str", True),
    ("import signal\nif signal:\n    hook = signal.SIG_DFL\nelse:\n    hook = made()", False),
    ("def hook(): pass", False), ("hook = lambda: 1", False), ("for hook in (str,): pass", False), ("", False),
])  # fmt: skip
def test_a_name_is_outside_s_by_each_of_its_bindings(text, only):
    held = _kid(f"{text}\nclass Kid: pass")
    assert held.only_outside(_module("pkg/kid.py"), ast.Name("hook", ast.Load())) is only
