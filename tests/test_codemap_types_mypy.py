"""The mypy adapter (``bamboo.codemap.core.types_mypy``) on a fixture corpus of two modules: what it says of
receivers, callees and MROs, in the map's keys, and how its join of mypy's nodes to ``ast``'s goes."""

from __future__ import annotations

import ast
import textwrap
from collections import OrderedDict

import pytest

from bamboo.codemap.core import types_mypy
from bamboo.codemap.core.corpus import read_modules
from bamboo.codemap.core.keys import Corpus, DefKey, Module, OutsideType, Span
from bamboo.codemap.core.types_mypy import (
    NONE_TYPE,
    ClassObject,
    Unknown,
    check,
    module_id,
)

CORPUS = Corpus("panda", "panda-server")
A_PY = Module(CORPUS, "fx/a.py")
B_PY = Module(CORPUS, "fx/b.py")
INIT_PY = Module(CORPUS, "fx/__init__.py")

A_SOURCE = textwrap.dedent(
    '''\
    import dataclasses
    import functools
    import logging
    import sys
    from collections import namedtuple
    from typing import Any, Callable, NamedTuple, Optional, Union, overload

    import nosuchmod


    class A:
        def f(self) -> int:
            return 1

        @property
        def p(self) -> Callable[[], int]:
            return lambda: 1

        def __call__(self, x: int) -> int:
            return x


    class B(A):
        def f(self) -> int:
            return 2


    class C:
        def f(self) -> str:
            return "c"

        @property
        def p(self) -> Callable[[], int]:
            return lambda: 2

        @p.setter
        def p(self, value: Callable[[], int]) -> None:
            pass


    @functools.total_ordering
    class D(B):
        def __init__(self, v: int) -> None:
            self.v = v


    @overload
    def ov(x: int) -> int: ...
    @overload
    def ov(x: str) -> str: ...
    def ov(x):
        return x


    Pair = namedtuple("Pair", "left right")


    @dataclasses.dataclass
    class Point:
        x: int
        y: int = 0


    def g(
        a: A, u: Union[A, C], o: Optional[B], n, m: nosuchmod.Thing, e: Any, k: type[A], cb: Callable[[], int]
    ) -> None:
        s = "é"; x = a.f()
        t = "€€"; q = a.f()
        r = "😀"; p = a.f()
        y = u.f()
        u.p()
        z = ov(1)
        o.f() if o else None
        n.f()
        m.f()
        e.f()
        d = D(1)
        d.f()
        a(3)
        w = f"é{a.f()}"
        v = f"a{a.f()} c{x:>{z}}e"
        Point(1)
        h = lambda: a.f()
        h()
        (lambda: 2)()
        A.f(a)
        k().f()
        cb()
        logging.getLogger("x")
        Pair(1, 2).left


    def untyped(p):
        b = A()
        b.f()


    if sys.platform == "win32":
        def windows() -> int:
            return A().f()


    def outer() -> None:
        def inner(a: A) -> int:
            return a.f()

        class Local(A):
            pass

        inner(Local())
    '''
)

B_SOURCE = textwrap.dedent(
    """\
    import nosuchmod

    from fx.a import A, B


    class E(B):
        pass


    class F(nosuchmod.Base):
        def own(self) -> None:
            pass


    def use() -> None:
        E().f()
        A().f()
    """
)


@pytest.fixture(scope="module")
def run():
    sources = [(A_PY, A_SOURCE.encode()), (B_PY, B_SOURCE.encode()), (INIT_PY, b"")]
    index = read_modules(sources)
    return index, check(sources, index)


def _span(module: Module, source: str, line: int, text: str, kind: type[ast.AST] = ast.Call) -> Span:
    """The Span of the *kind* node spelled *text* on *line*."""
    found = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, kind) and node.lineno == line and ast.unparse(node) == text
    ]
    assert len(found) == 1, (line, text, len(found))
    node = found[0]
    return Span(module, node.lineno, node.col_offset, node.end_lineno, node.end_col_offset)


def _line(source: str, text: str) -> int:
    """The line holding *text*, once."""
    lines = [number for number, one in enumerate(source.splitlines(), start=1) if text in one]
    assert len(lines) == 1, (text, lines)
    return lines[0]


def _a(name: str, ordinal: int = 0) -> DefKey:
    return DefKey(A_PY, name, ordinal)


def a_call(text: str, at: str = "") -> Span:
    return _span(A_PY, A_SOURCE, _line(A_SOURCE, at or text), text)


def a_expr(text: str, at: str, kind: type[ast.AST]) -> Span:
    return _span(A_PY, A_SOURCE, _line(A_SOURCE, at), text, kind)


_MEMO_SOURCE = textwrap.dedent(
    """\
    class A:
        def go(self) -> None:
            pass


    class B:
        def go(self) -> None:
            pass


    def make() -> A:
        return A()


    def run() -> None:
        make().go()
    """
)


def test_check_reuses_mypy_s_answers_for_the_same_texts_and_reads_a_changed_text_again(monkeypatch):
    """The build's cost (tmaeno 2026-12-07; the auditor's conditions 1-2): a reader that parses its own trees again
    over the same texts -- the build's re-read of each module's stops -- is answered from one mypy run; a module whose
    text changed (here an annotation) is read again and answered by its new text."""
    monkeypatch.setattr(types_mypy, "MEMO_SIZE", 2)
    monkeypatch.setattr(types_mypy, "_MEMO", OrderedDict())
    runs: list[int] = []
    held = types_mypy.build.build

    def counted(*args, **kwargs):
        runs.append(1)
        return held(*args, **kwargs)

    monkeypatch.setattr(types_mypy.build, "build", counted)
    changed = _MEMO_SOURCE.replace("def make() -> A:\n    return A()", "def make() -> B:\n    return B()")
    assert changed != _MEMO_SOURCE
    answers = []
    for text in (_MEMO_SOURCE, _MEMO_SOURCE, changed):
        sources = [(A_PY, text.encode()), (INIT_PY, b"")]
        answers.append(check(sources, read_modules(sources)))  # each reader its own index over its own trees
    call = _span(A_PY, _MEMO_SOURCE, _line(_MEMO_SOURCE, "make().go()"), "make().go()")
    assert len(runs) == 2
    assert answers[1] is answers[0]
    assert answers[0].callee_defs(call) == (_a("A.go"),)
    assert answers[2].callee_defs(call) == (_a("B.go"),)


def test_module_ids():
    assert module_id(Module(CORPUS, "pandaserver/taskbuffer/JobSpec.py")) == "pandaserver.taskbuffer.JobSpec"
    assert module_id(Module(CORPUS, "pandaserver/__init__.py")) == "pandaserver"


def test_two_modules_importing_as_one_name_are_refused():
    other = Module(Corpus("panda", "panda-common"), "fx/a.py")
    sources = [(A_PY, b""), (other, b"")]
    with pytest.raises(ValueError, match="two modules import as fx.a"):
        check(sources, read_modules(sources))


def test_receivers_of_an_instance_a_union_and_an_optional(run):
    _index, types = run
    assert types.receiver_classes(a_expr("a", "q = a.f()", ast.Name)) == (_a("A"),)
    assert types.receiver_classes(a_expr("u", "y = u.f()", ast.Name)) == (_a("A"), _a("C"))
    # ``o`` in ``if o``: ``Optional[B]`` is B and None; ``o`` in ``o.f()``, after the test, is B.
    line = _line(A_SOURCE, "o.f() if o else None")
    receiver, test = sorted(
        (
            Span(A_PY, line, node.col_offset, node.end_lineno, node.end_col_offset)
            for node in ast.walk(ast.parse(A_SOURCE))
            if isinstance(node, ast.Name) and node.id == "o" and node.lineno == line
        ),
        key=lambda span: span.col,
    )
    assert types.receiver_classes(receiver) == (_a("B"),)
    assert types.receiver_classes(test) == (_a("B"), NONE_TYPE)


def test_any_carries_mypy_s_reason(run):
    _index, types = run
    assert types.receiver_classes(a_expr("n", "    n.f()", ast.Name)) == Unknown("unannotated")
    assert types.receiver_classes(a_expr("m", "    m.f()", ast.Name)) == Unknown("missing-import")
    assert types.receiver_classes(a_expr("e", "    e.f()", ast.Name)) == Unknown("explicit")
    assert types.callee_defs(a_call("n.f()")) == Unknown("unannotated")


def test_calls_after_non_ascii_text_join_at_ast_s_columns(run):
    _index, types = run
    for at in ('s = "é"; x = a.f()', 't = "€€"; q = a.f()', 'r = "😀"; p = a.f()'):
        assert types.callee_defs(a_call("a.f()", at)) == (_a("A.f"),), at


def test_mypy_s_own_nodes_are_skipped_and_counted(run):
    _index, types = run
    # The f-string's ``"".join(...)`` / ``format`` calls are mypy's; the call written inside it joins.
    assert types.report["synthetic"] > 0
    assert any(" synthetic MemberExpr join" in miss for miss in types.misses)
    assert not any(" unjoined " in miss for miss in types.misses)
    line = _line(A_SOURCE, 'w = f"é{a.f()}"')
    inner = [
        node
        for node in ast.walk(ast.parse(A_SOURCE))
        if isinstance(node, ast.Call) and node.lineno == line and ast.unparse(node) == "a.f()"
    ]
    assert len(inner) == 1
    span = Span(A_PY, line, inner[0].col_offset, inner[0].end_lineno, inner[0].end_col_offset)
    assert types.callee_defs(span) == (_a("A.f"),)
    # mypy reads the f-string as ``"".join([...])``: that call joins the f-string, and its str answers there.
    joined = _span(A_PY, A_SOURCE, line, "f'é{a.f()}'", ast.JoinedStr)
    assert types.receiver_classes(joined) == (OutsideType("builtins.str"),)
    assert types.callee_defs(joined) == Unknown("not-checked")  # an f-string is no call


def test_an_f_string_s_parts_at_its_own_span_are_not_named(run):
    _index, types = run
    # Python 3.11 places the text parts, the ``{...}`` parts and the format spec's f-string at the f-string's Span.
    line = _line(A_SOURCE, 'v = f"a{a.f()} c{x:>{z}}e"')
    fstring = _span(A_PY, A_SOURCE, line, "f'a{a.f()} c{x:>{z}}e'", ast.JoinedStr)
    assert types.receiver_classes(fstring) == (OutsideType("builtins.str"),)
    assert types.callee_defs(a_call("a.f()", 'v = f"a{a.f()} c{x:>{z}}e"')) == (_a("A.f"),)
    assert types.receiver_classes(_span(A_PY, A_SOURCE, line, "z", ast.Name)) == (OutsideType("builtins.int"),)
    assert types.report["ambiguous"] == 0


def test_an_overloaded_call_runs_the_implementation(run):
    _index, types = run
    # ``ov`` is defined three times: two ``@overload`` items (ordinals 0, 1) and the implementation (2).
    assert types.callee_defs(a_call("ov(1)")) == (_a("ov", 2),)


def test_a_union_receiver_s_call_runs_each_member_s_method(run):
    _index, types = run
    assert types.callee_defs(a_call("u.f()")) == (_a("A.f"), _a("C.f"))


def test_class_objects_and_class_calls(run):
    _index, types = run
    assert types.callee_defs(a_call("D(1)")) == (_a("D"),)
    assert types.receiver_classes(a_expr("A", "A.f(a)", ast.Name)) == (ClassObject(_a("A")),)
    assert types.callee_defs(a_call("A.f(a)")) == (_a("A.f"),)
    assert types.receiver_classes(a_expr("k", "k().f()", ast.Name)) == (ClassObject(_a("A")),)
    assert types.callee_defs(a_call("k()", "k().f()")) == (_a("A"),)
    assert types.callee_defs(a_call("d.f()")) == (_a("B.f"),)


def test_a_union_receiver_s_property_called_runs_the_value_it_holds(run):
    _index, types = run
    assert types.callee_defs(a_call("u.p()")) == Unknown("no-definition")


def test_an_instance_call_runs_dunder_call(run):
    _index, types = run
    assert types.callee_defs(a_call("a(3)")) == (_a("A.__call__"),)


def test_a_callable_value_has_no_definition(run):
    _index, types = run
    assert types.callee_defs(a_call("cb()")) == Unknown("no-definition")


def test_lambdas(run):
    _index, types = run
    # mypy knows a lambda by its signature only, called where it is written or through a name.
    assert types.callee_defs(a_call("(lambda: 2)()")) == Unknown("no-definition")
    assert types.callee_defs(a_call("h()")) == Unknown("no-definition")
    # mypy places a lambda's start only: it joins there, a function value.
    lambda_span = a_expr("lambda: a.f()", "h = lambda: a.f()", ast.Lambda)
    assert types.receiver_classes(lambda_span) == (OutsideType("builtins.function"),)


def test_definitions_outside_the_corpus_are_outside_types(run):
    _index, types = run
    assert types.callee_defs(a_call("logging.getLogger('x')", 'logging.getLogger("x")')) == (
        OutsideType("logging.getLogger"),
    )


def test_a_class_no_class_statement_makes(run):
    _index, types = run
    assert types.receiver_classes(a_call("Pair(1, 2)")) == Unknown("class-without-def")


def test_unannotated_bodies_are_checked_and_unreachable_code_is_not(run):
    _index, types = run
    assert types.callee_defs(a_call("b.f()")) == (_a("A.f"),)
    # a platform's branch: its semantic analysis drops the block
    assert types.callee_defs(a_call("A().f()", "return A().f()")) == Unknown("unreachable")


_NARROWED = """\
def target() -> None:
    pass

def go(x: int) -> int:
    if isinstance(x, str):
        target()
        target()
    target()
    return 1
    target()
"""


def test_a_statement_mypy_reports_unreachable_and_the_ones_after_it_say_so():
    module = Module(CORPUS, "fx/n.py")
    sources = [(module, _NARROWED.encode())]
    types = check(sources, read_modules(sources))
    calls = [n for n in ast.walk(ast.parse(_NARROWED)) if isinstance(n, ast.Call)]
    said = {
        n.lineno: types.callee_defs(Span(module, n.lineno, n.col_offset, n.end_lineno, n.end_col_offset))
        for n in calls
    }
    assert said[6] == said[7] == said[10] == Unknown("unreachable")  # narrowed away; after a return
    assert said[8] == (DefKey(module, "target"),)
    assert types.report["unreachable-statements"] == 3


def test_local_definitions(run):
    _index, types = run
    assert types.callee_defs(a_call("inner(Local())")) == (_a("outer.<locals>.inner"),)
    assert types.callee_defs(a_call("Local()")) == (_a("outer.<locals>.Local"),)
    local = _a("outer.<locals>.Local")
    assert types.mro(local) == (local, _a("A"), OutsideType("builtins.object"))


def test_mro_across_modules_and_past_an_unknown_base(run):
    _index, types = run
    e, f = DefKey(B_PY, "E"), DefKey(B_PY, "F")
    assert types.mro(e) == (e, _a("B"), _a("A"), OutsideType("builtins.object"))
    assert types.mro(f) == (f, OutsideType("builtins.object"), Unknown("base-any"))
    line = _line(B_SOURCE, "E().f()")
    assert types.callee_defs(_span(B_PY, B_SOURCE, line, "E().f()")) == (_a("B.f"),)


def test_a_method_a_plugin_adds_is_generated(run):
    _index, types = run
    # The dataclass plugin adds ``__init__`` (and ``__mypy-replace``) to ``Point``'s body: no def of the corpus.
    assert types.report["defs-generated"] >= 1
    assert types.callee_defs(a_call("Point(1)")) == (_a("Point"),)


def test_every_definition_joins(run):
    _index, types = run
    assert types.report["defs"] == types.report["defs-joined"]
    assert types.report["modules-mypy-left-out"] == 0
    assert types.report["ambiguous"] == 0
    assert types.report["span-of-two"] == 0


def test_no_mypy_object_leaves_the_adapter(run):
    _index, types = run
    allowed = (DefKey, OutsideType, ClassObject, Unknown)
    for table in (types._receivers, types._callees, types._mros):
        for value in table.values():
            parts = (value,) if isinstance(value, Unknown) else value
            assert all(isinstance(one, allowed) for one in parts), value
    assert not any(name.startswith("mypy") for name in vars(types))
    assert types_mypy.MYPY_VERSION == "2.4.1"
