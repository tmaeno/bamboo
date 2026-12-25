"""A loop's ``else`` runs past its last turn: a way from the loop's body to its ``else`` goes on through the loop's head
(:func:`bamboo.codemap.core.reaching.reaching_from`), while a ``while``'s test is still of the turn that comes to it."""

import ast
import textwrap

import pytest

from bamboo.codemap.core.reaching import reaching_from
from bamboo.codemap.panda import flow

#: The writes of x that read(x) can see on a way from start(), start() itself where a way runs none of them.
CASES = [
    # the way to the else runs the write below start()
    ("while c():\n    start()\n    x = g()\nelse:\n    read(x)\n", ["x = g()"]),
    ("while c():\n    if d():\n        start()\n    x = g()\nelse:\n    if e():\n        read(x)\n", ["x = g()"]),
    # a later turn may bind x and not come to start() again
    ("for x in xs:\n    if x:\n        start()\nelse:\n    read(x)\n", ["start()", "for x in xs:"]),
    # every binding has start() after it
    ("for x in xs:\n    start()\nelse:\n    read(x)\n", ["start()"]),
    # the loop around both still ends its turn: x = 0 is of the turn before
    ("while o():\n    x = 0\n    while c():\n        start()\n        x = 1\n    else:\n        read(x)\n", ["x = 1"]),
    ("while o():\n    x = 0\n    while c():\n        start()\n    else:\n        read(x)\n", ["start()"]),
    # from the else to the body: only by a turn of the loop around both, which ends first
    ("while o():\n    while c():\n        read(x)\n    else:\n        start()\n    x = g()\n", []),
    ("while c():\n    x = g()\nelse:\n    start()\n    read(x)\n", ["start()"]),  # both in it
    # both in the body: one turn, as before
    ("while c():\n    read(x)\n    start()\n    x = g()\nelse:\n    log()\n", []),
]  # fmt: skip

#: The same, asked at the test ``c(x)`` of a ``while``: come to at the end of start()'s own turn.
TESTS = [
    # the write above start() is not run again on the way: only a later turn does, past the test
    ("while c(x):\n    x = g()\n    if d():\n        start()\n", ["start()"]),
    ("while c(x):\n    start()\n    x = g()\n", ["x = g()"]),
    ("while c(x):\n    x = g()\n    if d():\n        start()\nelse:\n    log()\n", ["start()"]),
]


def _seen(body: str, target: str) -> tuple[ast.stmt, ast.AST, list[ast.AST], list[str]]:
    tree = ast.parse("def f(xs, x=None):\n" + textwrap.indent(textwrap.dedent(body), "    "))
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child.parent = node  # type: ignore[attr-defined]
    start = next(one for one in ast.walk(tree) if isinstance(one, ast.Expr) and ast.unparse(one) == "start()")
    end = next(one for one in ast.walk(tree) if isinstance(one, ast.Call) and ast.unparse(one) == target)
    sites = [one for one in ast.walk(tree) if isinstance(one, (ast.Assign, ast.For))]
    return start, end, list(sites), [ast.unparse(one).split("\n")[0] for one in reaching_from(start, end, sites)]


@pytest.mark.parametrize(("body", "seen"), CASES)
def test_a_way_to_a_loop_s_else_goes_on_through_its_head(body: str, seen: list[str]) -> None:
    start, end, sites, found = _seen(body, "read(x)")
    assert found == seen
    read = end.parent  # type: ignore[attr-defined]
    assert flow.changed_between(start, read, sites) is any(one != "start()" for one in seen)


@pytest.mark.parametrize(("body", "seen"), TESTS)
def test_a_while_s_test_is_of_the_turn_that_comes_to_it(body: str, seen: list[str]) -> None:
    assert _seen(body, "c(x)")[3] == seen
