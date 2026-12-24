"""panda.rowcounts: when a row count is a run's own (R2055 2) -- the run's cursor, no other code's turn between, no
other way to the count, and a name bound to nothing else."""

import ast
import textwrap

import pytest

from bamboo.codemap.core.pathcond import attach_parents
from bamboo.codemap.panda import rowcounts


def _asked(body: str, params: str = "self, c") -> tuple[int, int, bool]:
    """(tests of the run on every way, tests of it on the ways from it, whether the printed count is its own)."""
    tree = ast.parse(f"def f({params}):\n" + textwrap.indent(textwrap.dedent(body).strip("\n"), "    ") + "\n")
    attach_parents(tree)
    (func,) = [one for one in tree.body if isinstance(one, ast.FunctionDef)]
    (run,) = [one for one in ast.walk(func) if isinstance(one, ast.Call) and "sqlX" in map(ast.unparse, one.args)]
    shown = [one.args[0] for one in ast.walk(func)
             if isinstance(one, ast.Call) and isinstance(one.func, ast.Name) and one.func.id == "show"]  # fmt: skip
    return (len(rowcounts.tests_of(func, run)), len(rowcounts.tests_from(func, run)),
            bool(shown) and rowcounts.count_of_run(shown[0], func, run))  # fmt: skip


#: ``n`` read by a test and by a print after the run of ``sqlX``.
READ = "\nif n != 1:\n    pass\nshow(n)\n"
OWN = {
    "as PanDA writes it": "self.cur.execute(sqlX)\nn = self.cur.rowcount" + READ,
    "an executemany": "self.cur.executemany(sqlX)\nn = self.cur.rowcount" + READ,
    "in a turn of a loop": (
        "for one in c:\n    self.cur.execute(sqlX)\n    n = self.cur.rowcount" + READ.replace("\n", "\n    ")),
    "in a with entered before": (
        "with self.tx() as (cur, _):\n    cur.execute(sqlX)\n    n = cur.rowcount" + READ.replace("\n", "\n    ")),
    "a constant before": "n = 0\nself.cur.execute(sqlX)\nn = self.cur.rowcount" + READ,
}  # fmt: skip
NOT_OWN = {
    "another cursor's": "self.cur.execute(sqlX)\nn = self.cur2.rowcount" + READ,
    "another object's cursor": "self.cur.execute(sqlX)\nn = c.cur.rowcount" + READ,
    "the cursor bound again": "cur = c.a\ncur.execute(sqlX)\ncur = c.b\nn = cur.rowcount" + READ,
    "the cursor stored again": "self.cur.execute(sqlX)\nself.cur = c.b\nn = self.cur.rowcount" + READ,
    "a with entered between": "self.cur.execute(sqlX)\nwith c:\n    n = self.cur.rowcount" + READ,
    "a loop's head between": "self.cur.execute(sqlX)\nfor one in c:\n    pass\nn = self.cur.rowcount" + READ,
    "a with left between": "with c:\n    self.cur.execute(sqlX)\nn = self.cur.rowcount" + READ,
    "a for's loop left between": "for one in c:\n    self.cur.execute(sqlX)\nn = self.cur.rowcount" + READ,
    "a for's else": "for one in c:\n    self.cur.execute(sqlX)\nelse:\n    n = self.cur.rowcount" + READ,
    "a way from the run that leaves the name as it was": (
        "n = 1\nself.cur.execute(sqlX)\nif c:\n    n = self.cur.rowcount" + READ),
    "a yield between": "self.cur.execute(sqlX)\nyield 1\nn = self.cur.rowcount" + READ,
    "a yield in the count's statement": "self.cur.execute(sqlX)\nn = (yield) or self.cur.rowcount" + READ,
    "a comprehension between": "self.cur.execute(sqlX)\nd = [one for one in c]\nn = self.cur.rowcount" + READ,
    "the name a def's too": "self.cur.execute(sqlX)\nn = self.cur.rowcount\ndef n():\n    pass" + READ,
    "the name a class's too": "self.cur.execute(sqlX)\nn = self.cur.rowcount\nclass n:\n    pass" + READ,
    "the name an import's too": "self.cur.execute(sqlX)\nn = self.cur.rowcount\nimport n" + READ,
    "the name a capture's too": (
        "self.cur.execute(sqlX)\nn = self.cur.rowcount\nmatch c:\n    case n:\n        pass" + READ),
    "the name global": "global n\nself.cur.execute(sqlX)\nn = self.cur.rowcount" + READ,
    "the name set by a def inside": (
        "self.cur.execute(sqlX)\nn = self.cur.rowcount\ndef g():\n    nonlocal n\n    n = 2\ng()" + READ),
    "the name a mapping capture's too": (
        "self.cur.execute(sqlX)\nn = self.cur.rowcount\nmatch c:\n    case {**n}:\n        pass" + READ),
    "the first of two cursors run in one statement": (
        "d = self.cur.execute(sqlX), self.cur2.execute(c)\nn = self.cur.rowcount" + READ),
    "the second of two cursors run in one statement": (
        "d = self.cur.execute(sqlX), self.cur2.execute(c)\nn = self.cur2.rowcount" + READ),
    "a run that a lambda makes when it is called": (
        "go = lambda: self.cur.execute(sqlX)\ngo()\nn = self.cur.rowcount" + READ),
    "the cursor's name global": "global cur\ncur.execute(sqlX)\nn = cur.rowcount" + READ,
    "the cursor bound by the run's own statement": "cur = c.cur\ncur = cur.execute(sqlX)\nn = cur.rowcount" + READ,
    "read by a lambda, whenever that is called": "self.cur.execute(sqlX)\nn = (lambda: self.cur.rowcount)()" + READ,
    "a yield in the run's statement": "d = self.cur.execute(sqlX), (yield)\nn = self.cur.rowcount" + READ,
    "a comprehension in the count's statement": "self.cur.execute(sqlX)\nn = [self.cur.rowcount for _ in c][0]" + READ,
    "a yield from between": "self.cur.execute(sqlX)\nyield from c\nn = self.cur.rowcount" + READ,
    "an await between": "self.cur.execute(sqlX)\nawait c\nn = self.cur.rowcount" + READ,
}  # fmt: skip


@pytest.mark.parametrize("kind", OWN)
def test_a_count_read_as_its_run_left_it_is_the_run_s(kind):
    assert _asked(OWN[kind]) == (1, 1, True)


@pytest.mark.parametrize("kind", NOT_OWN)
def test_a_count_that_may_be_another_s_is_no_run_s(kind):
    assert _asked(NOT_OWN[kind]) == (0, 0, False)


def test_past_the_run_the_count_is_an_earlier_run_s():
    """On the ways from the run it is still its own (tests_from)."""
    body = "if c:\n    self.cur.execute(sqlX)\nn = self.cur.rowcount" + READ
    assert _asked(body) == (0, 1, False)


def test_a_count_that_a_lambda_reads_is_read_whenever_the_lambda_is_called():
    tree = ast.parse("def f(self):\n    self.cur.execute(sqlX)\n"
                     "    show(lambda: self.cur.rowcount)\n    show(self.cur.rowcount)\n")  # fmt: skip
    attach_parents(tree)
    run, *_shows = [one for one in ast.walk(tree) if isinstance(one, ast.Call) and "sqlX" in ast.unparse(one)]
    late, now = sorted((one for one in ast.walk(tree) if isinstance(one, ast.Attribute) and one.attr == "rowcount"),
                       key=lambda one: one.lineno)  # fmt: skip
    assert [rowcounts.count_of_run(one, tree.body[0], run) for one in (late, now)] == [False, True]


def test_a_run_that_its_statement_does_not_make_itself_has_no_count():
    """The run is made whenever the lambda, or the def, is called (R2187 3)."""
    tree = ast.parse("def f(self):\n    go = lambda: self.cur.execute(sqlX)\n    n = self.cur.rowcount\n")
    attach_parents(tree)
    (go, read) = tree.body[0].body
    assert not rowcounts._own(tree.body[0], go, read)
    (call,) = [one for one in ast.walk(go) if isinstance(one, ast.Call)]
    assert not rowcounts.count_of_run(read.value, tree.body[0], call)


def test_a_while_left_gives_no_other_code_a_turn():
    body = "while c:\n    self.cur.execute(sqlX)\n    break\nn = self.cur.rowcount" + READ
    assert _asked(body) == (0, 1, False)


@pytest.mark.parametrize("head", ["for one in c:", "while c:"])
def test_other_code_s_turn_after_the_count_takes_nothing_from_it_in_the_same_turn(head):
    """The next turn may come to the count past no run: that is no way from the run in one turn."""
    turn = "if self.p:\n    self.cur.execute(sqlX)\nn = self.cur.rowcount" + READ + "with c:\n    pass"
    assert _asked(f"{head}\n" + textwrap.indent(turn, "    ")) == (0, 1, False)


def test_other_code_s_turn_before_the_run_takes_no_count_from_it():
    body = "with c:\n    pass\nif c:\n    self.cur.execute(sqlX)\nn = self.cur.rowcount" + READ
    assert _asked(body) == (0, 1, False)


def test_past_every_binding_a_parameter_keeps_what_the_caller_gave():
    body = "if c:\n    self.cur.execute(sqlX)\n    n = self.cur.rowcount" + READ
    assert _asked(body, "self, c, n") == (0, 1, False)
    # with no parameter of the name the read there raises: every way that reads a count reads the run's
    assert _asked(body) == (1, 1, True)
