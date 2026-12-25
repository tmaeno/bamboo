"""A ``for`` binds its target anew at the head of each turn (:func:`bamboo.codemap.core.reaching.bound_at`): each reader
that asks whether a name kept its value on a way sees the next turn's binding, past the loop too."""

import ast
import textwrap
from types import SimpleNamespace

import pytest

from bamboo.codemap.core.reaching import bound_at, reaching, reaching_from
from bamboo.codemap.panda import changes, flow, recorded, runs

#: From start() to read(), and whether the ``for`` that names x may bind it on the way, after the last start(): a later
#: turn may not come to start() again.
PAST = "for x in xs:\n    if x:\n        start()\nread(x)\n"
CASES = [
    (PAST, True), ("for x in xs:\n    start()\n    if x:\n        continue\n    log()\nread(x)\n", False),
    ("for x in xs:\n    start()\n    read(x)\n", False),
    ("for x in xs:\n    if x:\n        start()\n    read(x)\n", False),
    ("for y in xs:\n    for x in y:\n        if x:\n            start()\n    read(x)\n", True),
    ("for x in xs:\n    if x:\n        start()\n        break\nread(x)\n", False),
    ("start()\nfor x in xs:\n    pass\nread(x)\n", True),
]  # fmt: skip


def _def(body: str, head: str = "def f(xs, x=None):") -> ast.FunctionDef:
    tree = ast.parse(f"{head}\n" + textwrap.indent(textwrap.dedent(body), "    "))
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child.parent = node  # type: ignore[attr-defined]
    (func,) = tree.body
    assert isinstance(func, ast.FunctionDef)
    return func


def _at(func: ast.FunctionDef, call: str) -> ast.stmt:
    return next(one for one in ast.walk(func) if isinstance(one, ast.stmt) and not isinstance(one, ast.FunctionDef)
                and ast.unparse(one).startswith(call))  # fmt: skip


def _read(body: str) -> tuple[ast.FunctionDef, ast.stmt, ast.stmt, ast.For]:
    func = _def(body)
    loop = next(one for one in ast.walk(func) if isinstance(one, ast.For) and ast.unparse(one.target) == "x")
    return func, _at(func, "start("), _at(func, "read("), loop


def test_a_for_is_bound_at_its_body_s_first_statement() -> None:
    _func, start, _end, loop = _read("for x in xs:\n    start()\nread(x)\n")
    assert bound_at(loop) is start and bound_at(start) is start
    assert not reaching(loop, [start]) and reaching(bound_at(loop), [start])  # its iterable is read once


@pytest.mark.parametrize(("body", "binds"), CASES)
def test_a_binding_of_a_later_turn_is_on_the_way(body: str, binds: bool) -> None:
    _func, start, end, loop = _read(body)
    assert any(one is loop for one in reaching_from(start, end, [loop])) is binds
    assert flow.changed_between(start, end, [loop]) is binds


@pytest.mark.parametrize(("body", "binds"), [
    (PAST, True), ("for x in xs:\n    start()\nread(x)\n", True),  # any way, one past start() again too
    ("for x in xs:\n    start()\n    break\nread(x)\n", False),
    ("for x in xs:\n    if x:\n        start()\n        break\nread(x)\n", False),
])  # fmt: skip
def test_what_runs_between_two_places_takes_in_a_later_turn_s_binding(body: str, binds: bool) -> None:
    _func, start, end, loop = _read(body)
    both: list[list[ast.AST]] = [[], [loop]]
    for killers in both:  # one that ends the way is come to all the same
        assert [one is loop for one in runs._between(start, [loop], end, killers)] == [True] * binds


@pytest.mark.parametrize(("body", "binds"), [
    *((body, True) for body, binds in CASES if binds), ("for x in xs:\n    start()\n    break\nread(x)\n", False)])
def test_a_change_by_a_for_s_target_is_between(body: str, binds: bool) -> None:
    _func, start, end, loop = _read(body)
    asked = SimpleNamespace(runs_between={})
    assert changes._Reading.between(asked, "x", start, loop, end, []) is binds  # type: ignore[arg-type]


def _leaves(body: str) -> bool:
    func = _def(body)
    asked = SimpleNamespace(func=func)
    called = [one for one in ast.walk(func) if isinstance(one, ast.Expr) and ast.unparse(one) == "record()"]
    return recorded._Ways._leaves(asked, _at(func, "end("), called, (), ())  # type: ignore[arg-type]


def test_an_iterator_that_raises_at_the_next_turn_leaves_the_def() -> None:
    body = ("for x in {over}:\n    if x:\n        record()\n"
            "    try:\n        end()\n    except Exception:\n        pass\nrecord()\n")  # fmt: skip
    assert _leaves(body.format(over="xs()")) and not _leaves(body.format(over="xs"))
