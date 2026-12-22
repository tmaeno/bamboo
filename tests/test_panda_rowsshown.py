"""What every way to a place says of the rows a run changed (bamboo.codemap.panda.rowsshown; design rows_shown d1)."""

import ast
import textwrap
from typing import Optional

import pytest

from bamboo.codemap.core.corpus import read_modules
from bamboo.codemap.core.flowview import FlowView, ViewError
from bamboo.codemap.core.keys import Module, Span
from bamboo.codemap.panda.view import RowsShown, rows_shown
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")


def _ask(body: str, top: str = "") -> Optional[RowsShown]:
    """rows_shown at the ``self.record(..)`` of a method with *body*, of its ``self.cur.execute(S..)`` statements."""
    text = textwrap.dedent(top) + "class P:\n    def f(self, keys, given=False):\n" + textwrap.indent(
        textwrap.dedent(body), "        ")  # fmt: skip
    view = FlowView(read_modules([(M, text.encode())]))
    runs, place = [], None
    for node in ast.walk(view.index.trees[M]):
        if isinstance(node, ast.stmt) and not hasattr(node, "body"):
            key = Span(M, node.lineno, node.col_offset, node.end_lineno or 0, node.end_col_offset or 0)
            said = ast.unparse(node)
            if "self.cur.execute(S" in said or "self.cur.executemany(S" in said:
                runs.append(key)
            elif "self.record(" in said:
                place = key
    assert runs and place is not None
    return rows_shown(view, runs, place)


RUN = "self.cur.execute(S)\n"
COUNT = RUN + "n = self.cur.rowcount\n"
FLAG = "flag = False\n" + COUNT + "if n > 0:\n    flag = True\n"


@pytest.mark.parametrize(("body", "tests", "flags"), [
    # a test of the count holds the place, or its other side leaves
    (COUNT + "if n > 0:\n    self.record()\n", [(5, "body")], []),
    (COUNT + "if n == 0:\n    pass\nelse:\n    self.record()\n", [(5, "orelse")], []),
    (COUNT + "if n != 1:\n    return\nself.record()\n", [(5, "orelse")], []),
    (COUNT + "if given and n:\n    self.record()\n", [(5, "body")], []),
    (RUN + "if self.cur.rowcount > 0:\n    self.record()\n", [(4, "body")], []),
    (RUN + "said = str(len(keys))\nif self.cur.rowcount > 0:\n    self.record()\n", [(5, "body")], []),
    # nearer than an outer test that says the same
    (COUNT + "if n > 0:\n    if n >= 1:\n        self.record()\n", [(6, "body")], []),
    # a flag set under such a test, or bound to it
    (FLAG + "if flag:\n    self.record()\n", [(8, "body")], [("flag", (7,))]),
    (FLAG + "if not flag:\n    return\nself.record()\n", [(8, "orelse")], [("flag", (7,))]),
    (COUNT + "flag = n > 0\nif flag and given:\n    self.record()\n", [(6, "body")], [("flag", (5,))]),
    ("flag = None\n" + COUNT + "if n > 0:\n    flag = True\nif flag is not None:\n    self.record()\n", [(8, "body")],
     [("flag", (7,))]),
    # other runs after the count is read change nothing; one of two runs is enough where the flag says so
    (FLAG + "self.cur.execute(other)\nif flag:\n    self.record()\n", [(9, "body")], [("flag", (7,))]),
    ("flag = False\nfor k in keys:\n    self.cur.execute(S, k)\n    n = self.cur.rowcount\n    if n > 0:\n"
     "        flag = True\nif flag:\n    self.record()\n", [(9, "body")], [("flag", (8,))]),
    # two runs, each with its own count
    ("if given:\n    self.cur.execute(S1)\n    n = self.cur.rowcount\nelse:\n    self.cur.execute(S2)\n"
     "    n = self.cur.rowcount\nif n > 0:\n    self.record()\n", [(9, "body")], []),
    # set false in each turn; or a loop of one turn, however it is spelled
    ("for i in range(3):\n    flag = False\n    self.cur.execute(S)\n    if self.cur.rowcount == 1:\n"
     "        flag = True\n    if flag:\n        self.record()\n", [(8, "body")], [("flag", (7,))]),
    ("flag = False\nonce = 1\nfor i in range(once):\n    self.cur.execute(S)\n    if self.cur.rowcount == 1:\n"
     "        flag = True\n    if flag:\n        self.record()\n", [(9, "body")], [("flag", (8,))]),
    ("flag = False\nfor i in range(1):\n    self.cur.execute(S)\n    if self.cur.rowcount == 1:\n        flag = True\n"
     "    if flag:\n        self.record()\n", [(8, "body")], [("flag", (7,))]),
])  # fmt: skip
def test_a_changed_row_is_shown(body: str, tests: list, flags: list) -> None:
    assert _ask(body) == RowsShown(tuple(tests), tuple(flags))


ONE_TURN = ("flag = False\nonce = 1\nfor i in range(once):\n    self.cur.execute(S)\n    if self.cur.rowcount == 1:\n"
            "        flag = True\n    if flag:\n        self.record()\n")  # fmt: skip


@pytest.mark.parametrize("body", [
    COUNT + "self.record()\n",  # never tested (makeTaskPending_JEDI)
    COUNT + "if n != 1:\n    log.error('n')\nself.record()\n",  # only logged (registerTaskInOneShot_JEDI)
    COUNT + "if n > 0 or given:\n    self.record()\n", COUNT + "if n >= 0:\n    self.record()\n",
    COUNT + "if n == 0:\n    self.record()\n",
    # the count is another run's, or may be
    RUN + "self.cur.execute(other)\nn = self.cur.rowcount\nif n > 0:\n    self.record()\n",
    RUN + "self.helper()\nn = self.cur.rowcount\nif n > 0:\n    self.record()\n",
    RUN + "if given:\n    self.helper()\nif self.cur.rowcount > 0:\n    self.record()\n",
    # a method by a print's name on what no one says is a logger, and a builtin's name bound here (R1790)
    RUN + "log.debug('done')\nif self.cur.rowcount > 0:\n    self.record()\n",
    "str = keys.get\n" + RUN + "said = str('k')\nif self.cur.rowcount > 0:\n    self.record()\n",
    # a way past every run
    "n = 1\nif given:\n    self.cur.execute(S)\n    n = self.cur.rowcount\nif n > 0:\n    self.record()\n",
    "try:\n    self.cur.execute(S)\n    n = self.cur.rowcount\n    if n == 0:\n        return\n"
    "except Exception:\n    pass\nself.record()\n",
    "self.record()\n" + COUNT,
    # a second run that says nothing, after the first one's test
    "self.cur.execute(S1)\nif self.cur.rowcount == 0:\n    return\nself.cur.execute(S2)\nself.record()\n",
    # the flag: starts true, is set outside the test, is a parameter's, is bound by a call or a loop
    FLAG.replace("flag = False", "flag = True") + "if flag:\n    self.record()\n",
    FLAG + "flag = True\nif flag:\n    self.record()\n",
    FLAG.replace("flag", "given")[14:] + "if given:\n    self.record()\n",
    FLAG + "if keys:\n    flag = bool(keys)\nif flag:\n    self.record()\n",
    FLAG + "for flag in keys:\n    pass\nif flag:\n    self.record()\n",
    FLAG + "if flag or given:\n    self.record()\n",
    "flag = given\n" + COUNT + "if n > 0:\n    flag = True\nif flag:\n    self.record()\n",
    # bound by a def inside it, or to what is false by more than one value
    FLAG + "def g():\n    nonlocal flag\n    flag = True\ng()\nif flag:\n    self.record()\n",
    COUNT + "flag = given and n > 0\nif flag:\n    self.record()\n",
    # false by a value the test takes for true: None is not False
    "flag = 0\n" + COUNT + "if n > 0:\n    flag = True\nif flag is not None:\n    self.record()\n",
    # an earlier turn's value
    ONE_TURN.replace("once = 1", "once = 3"), ONE_TURN.replace("range(once)", "keys"),
    # a loop of one turn it is not: the name bound twice, or by a loop; range another
    ONE_TURN.replace("once = 1", "once = 1\nif given:\n    once = 2"),
    ONE_TURN.replace("once = 1", "for once in keys:\n    pass"),
    "range = keys.get\n" + ONE_TURN, "global once\n" + ONE_TURN,
    # a while, and a loop's else
    "flag = False\nwhile keys:\n    self.cur.execute(S)\n    if self.cur.rowcount == 1:\n        flag = True\n"
    "    if flag:\n        self.record()\n",
    "for k in keys:\n    self.cur.execute(S)\n    if self.cur.rowcount > 0:\n        break\nelse:\n    self.record()\n",
    # many runs in one count; a statement put aside
    COUNT.replace("execute", "executemany") + "if n > 0:\n    self.record()\n",
])  # fmt: skip
def test_a_changed_row_is_not_shown(body: str) -> None:
    assert _ask(body) is None


@pytest.mark.parametrize(("top", "is_builtin"), [
    ("from x import *\n", False), ("from x import range\n", False), ("def range(n):\n    return [n]\n", False),
    ("def other():\n    global range\n    range = list\n", False), ("if x:\n    range = list\n", False),
    ("def other(range):\n    return range\n", True), ("class C:\n    range = 1\n", True), ("", True),  # another scope's
])  # fmt: skip
def test_range_is_the_builtin_by_what_binds_it(top: str, is_builtin: bool) -> None:
    """Where the loop stands, not in the def alone: one turn is Python's range(1) only."""
    assert (_ask(ONE_TURN, top) is not None) is is_builtin


def test_a_run_of_another_def_is_refused() -> None:
    view = FlowView(read_modules([(M, b"def f(c):\n    c.execute(S)\ndef g(c):\n    c.record()\n")]))
    run, place = Span(M, 2, 4, 2, 16), Span(M, 4, 4, 4, 14)
    with pytest.raises(ViewError):
        rows_shown(view, [run], place)
    with pytest.raises(ViewError):
        rows_shown(view, [], place)
