"""What every way to a place says of the rows a run changed (bamboo.codemap.panda.rowsshown; design rows_shown d1)."""

import ast
import textwrap
from typing import Optional

import pytest

from bamboo.codemap.core.corpus import read_modules
from bamboo.codemap.core.flowview import FlowView, ViewError
from bamboo.codemap.core.keys import Module, Span
from bamboo.codemap.panda.view import RowsShown, arms_where_changed, rows_shown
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
    "if given:\n    self.cur.executemany(S1)\n    n = self.cur.rowcount\nelse:\n    self.cur.execute(S2)\n"
    "    n = self.cur.rowcount\nif n > 0:\n    self.record()\n",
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


def _arms(body: str, one_row: bool = False) -> Optional[list[tuple[int, str]]]:
    """arms_where_changed for the first ``self.cur.execute(S..)`` of a method with *body*, by line."""
    text = "class P:\n    def f(self, keys, given=False):\n" + textwrap.indent(textwrap.dedent(body), "        ")
    view = FlowView(read_modules([(M, text.encode())]))
    run = next(Span(M, one.lineno, one.col_offset, one.end_lineno or 0, one.end_col_offset or 0)
               for one in ast.walk(view.index.trees[M]) if isinstance(one, ast.Expr)
               and ast.unparse(one).startswith(("self.cur.execute(S", "self.cur.executemany(S")))  # fmt: skip
    found = arms_where_changed(view, run, one_row)
    return None if found is None else [(one.stmt.line, one.part) for one in found]


@pytest.mark.parametrize(("body", "arms", "with_one_row"), [
    (COUNT + "if n > 0:\n    pass\n", [(5, "body")], None),
    (COUNT + "if n == 0:\n    pass\n", [(5, "orelse")], None),
    (COUNT + "if not n:\n    pass\nelif keys:\n    pass\n", [(5, "orelse")], None),
    # a count of one says it only of a statement that changes one row at most
    (COUNT + "if n == 1:\n    pass\n", [], [(5, "body")]), (COUNT + "if n != 1:\n    pass\n", [], [(5, "orelse")]),
    # another term may fail; where the count alone shuts the body, it does
    (COUNT + "if n > 0 and given:\n    pass\n", [], None),
    (COUNT + "if n == 0 and given:\n    pass\n", [(5, "orelse")], None),
    (COUNT + "if n > 0 or given:\n    pass\n", [(5, "body")], None),  # the count alone is enough
    (COUNT + "if n == 0 or given:\n    pass\n", [], None),
    # the count is another run's, or may be
    (RUN + "self.helper()\nn = self.cur.rowcount\nif n > 0:\n    pass\n", [], None),
    (RUN + "self.cur.execute(other)\nif self.cur.rowcount:\n    pass\n", [], None),
    # a name that holds one constant along those arms (updateTask_JEDI's own flags)
    (FLAG + "if flag:\n    pass\n", [(6, "body"), (8, "body")], None),
    (FLAG + "if given:\n    flag = False\nif flag:\n    pass\n", [(6, "body")], None),
    ("global flag\n" + FLAG + "if flag:\n    pass\n", [(7, "body")], None),  # another thread, or a call, may bind it
    # the last binding on the way, and none of a way that does not come by the run
    (COUNT + "k = 1\nk = 2\nif k == 2:\n    pass\n", [(7, "body")], None),
    ("k = 2\nif given:\n    k = 1\n    self.cur.execute(S)\nif k == 1:\n    pass\n", [(7, "body")], None),
    # each turn's own run
    ("for k in keys:\n    self.cur.execute(S, k)\n    if self.cur.rowcount:\n        pass\n", [(5, "body")], None),
    (COUNT.replace("execute", "executemany") + "if n > 0:\n    pass\n", None, None),
])  # fmt: skip
def test_the_arms_a_run_takes_that_changed_a_row(body: str, arms: Optional[list], with_one_row: Optional[list]) -> None:
    assert _arms(body) == arms
    assert _arms(body, one_row=True) == (with_one_row if with_one_row is not None else arms)


def test_a_print_in_both_arms_of_the_count_is_on_every_way_of_a_run_that_changed_a_row() -> None:
    """reactivatePendingTasks_JEDI prints the row's id in either arm under ``if tmpRow > 0``."""
    view = FlowView(read_modules([(M, b"""class P:
    def f(self, keys, known):
        self.cur.execute(S)
        n = self.cur.rowcount
        if n > 0:
            if known:
                self.log(1)
            else:
                self.log(2)
        self.end()
""")]))
    by_line = {one.lineno: Span(M, one.lineno, one.col_offset, one.end_lineno or 0, one.end_col_offset or 0)
               for one in ast.walk(view.index.trees[M]) if isinstance(one, ast.stmt)}  # fmt: skip
    run, prints, end = by_line[3], [by_line[7], by_line[9]], by_line[10]
    arms = arms_where_changed(view, run)
    assert arms is not None
    assert not view.must_pass(prints, end, start=run) and view.must_pass(prints, end, start=run, taken=arms)
    assert not view.must_pass(prints[:1], end, start=run, taken=arms)


def test_a_run_outside_every_def_has_no_arms_to_ask() -> None:
    view = FlowView(read_modules([(M, b"cur.execute(S)\n")]))
    with pytest.raises(ViewError):
        arms_where_changed(view, Span(M, 1, 0, 1, 14))


def test_a_statement_that_runs_nothing_has_no_count_and_one_row_is_not_taken_unsaid() -> None:
    text = b"def f(c):\n    c.execute(S)\n    if c.rowcount == 1:\n        pass\n    c.fetchone()\n"
    view = FlowView(read_modules([(M, text)]))
    assert arms_where_changed(view, Span(M, 5, 4, 5, 16)) is None
    assert arms_where_changed(view, Span(M, 2, 4, 2, 16)) == ()
