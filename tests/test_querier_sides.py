"""PATH's two questions of design 3.15.142: whether every run that changed the row prints before its write can stand
(Path.after), and whether a statement runs while the transaction holds the row (Path.past_lock)."""

from __future__ import annotations

import textwrap
from pathlib import Path as FsPath
from types import SimpleNamespace
from typing import Any

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.keys import ArmKey, DefKey, Module, SiteKey, StmtKey
from bamboo.codemap.core.view import FlowView
from bamboo.codemap.panda.view import StandIn, arms_where_changed
from bamboo.codemap.sql.keys import TableKey
from bamboo.querier import aims
from bamboo.querier.path import Path
from tests.codemap_roots import FIXTURE, fixture_roots

M = Module(FIXTURE, "pkg/m.py")
CAUGHT = """\
try:
    {}
except Exception:
    self.rollback()
    return False
"""
#: beside the method: a def that runs a statement, one that calls it, and one that runs none
BESIDE = """
    def runs(self, x):
        self.cur.execute(T, x)

    def deeper(self, x):
        self.runs(x)

    def still(self, x):
        return x
"""


class Def:
    """One method with *body*, its statements found by what they hold."""

    def __init__(self, root: FsPath, body: str) -> None:
        self.source = "class P:\n    def f(self, log, x, xs, g):\n" + textwrap.indent(textwrap.dedent(body), " " * 8)
        self.source += BESIDE
        package = root / "pkg"
        package.mkdir(exist_ok=True)
        (package / "__init__.py").write_text("")
        (package / "m.py").write_text(self.source)
        calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": package}), {}))
        self.flow, self.def_ = FlowView(calls.index), DefKey(M, "P.f")
        sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
        self.path = Path(self.flow, StandIn(self.flow, [], arm_holders=[], table_writers=[]), sites)
        self.stmts = [one.key for one in self.flow.stmts_of(self.def_)]

    def at(self, *words: str) -> list[StmtKey]:
        """The statements that stand in one line and hold one of *words*, and the ``if``s that hold it in their test."""
        lines = self.source.splitlines()
        return [one for one in self.stmts if any(word in lines[one.line - 1] for word in words)]

    def after(self, *prints: str) -> bool:
        (target,) = self.at("execute(S")
        return self.path.after(target, self.at(*prints), commits=self.at("commit()", "ends("),
                               rollbacks=self.at("rollback()"),
                               taken=arms_where_changed(self.flow, target, True) or ())  # fmt: skip

    def may_stand_raised(self) -> bool:
        (target,) = self.at("execute(S")
        return self.path.may_stand_raised(target, self.at("commit()", "ends("), self.at("rollback()"))

    def locked(self, target: StmtKey, stmt: StmtKey, locks: list[StmtKey], ends: list[StmtKey]) -> bool:
        got = self.path.past_lock(target, stmt, locks, ends, self.at("execute("), {DefKey(M, "P.runs")})
        assert got in (None, ())
        return got is not None

    def past_lock(self) -> bool:
        (target,), (stmt,) = self.at("execute(S"), self.at('"p"')
        return self.locked(target, stmt, self.at("execute(LOCK"), self.at("commit()", "rollback()", "ends("))


def _in_try(body: str) -> str:
    return CAUGHT.format(textwrap.indent(textwrap.dedent(body), " " * 4).strip())


S, P, COMMIT = "self.cur.execute(S, x)\n", 'log.info("p")\n', "if not self.commit():\n    raise RuntimeError(x)\n"
COUNT = S + "n = self.cur.rowcount\n"


@pytest.mark.parametrize("body", [
    S + P + COMMIT, S + "g(x)\n" + P + COMMIT + "return True\n", S + "if x:\n    g(x)\n" + P + COMMIT,
    COUNT + "if n > 0:\n    " + P + COMMIT, COUNT + "if n > 0:\n    " + P,  # one that changed no row wrote nothing
    S + "if x:\n    self.rollback()\n    self.commit()\n    return False\n" + P + COMMIT,  # it undid the write
    COUNT + "if n == 0:\n    return False\n" + P + COMMIT, COUNT + "if n == 0:\n    g(x)\nelse:\n    " + P + COMMIT,
    "for one in xs:\n    " + S + "    " + P + COMMIT,
    "for one in xs:\n    if x:\n        " + S + "        " + P + COMMIT,
    "while True:\n    " + S + "    " + P + "    if x:\n        break\n" + COMMIT,
])  # fmt: skip
def test_a_line_shows_every_write_that_stands(tmp_path: FsPath, body: str) -> None:
    assert Def(tmp_path, _in_try(body)).after('"p"')


@pytest.mark.parametrize("body", [
    P + S + COMMIT, S + COMMIT + P, S + "if x:\n    " + P + COMMIT, S + "if x:\n    " + P, S + COMMIT,
    COUNT + "if n > 0:\n    g(x)\nelse:\n    " + P + COMMIT, COUNT + "if n > 0 and x:\n    " + P + COMMIT,
    # past the count on the other side the def ends
    COUNT + "if n == 0:\n    " + P, COUNT + "if x:\n    " + P + "if n == 0:\n    g(x)\n",
    S + "if x:\n    return True\n" + P + COMMIT, S + "self.ends(x)\n" + P + COMMIT, S + "g(x)\n",
    # another turn's line is of another row
    "for one in xs:\n    " + P + "    " + S + COMMIT,
    "for one in xs:\n    " + S + "    if x:\n        continue\n    " + P,
    "for one in xs:\n    " + S + "    if x:\n        break\n    " + P + COMMIT,
    "for one in xs:\n    " + S + "    if x:\n        " + P + COMMIT, "for one in xs:\n    " + S + P + COMMIT,
    "while True:\n    " + P + "    self.commit()\n    " + S,
])  # fmt: skip
def test_a_line_some_write_that_stands_leaves_out_shows_none(tmp_path: FsPath, body: str) -> None:
    assert not Def(tmp_path, _in_try(body)).after('"p"')


def test_a_test_that_runs_the_write_is_a_way_past_the_line_by_itself(tmp_path: FsPath) -> None:
    one, both = "if self.cur.execute(S, x):\n    " + P, "else:\n    log.info(\"q\")\n"
    assert not Def(tmp_path, one).after('"p"')
    assert Def(tmp_path, one + both).after('"p"', '"q"') and not Def(tmp_path, one + both).after('"p"')


def test_of_two_prints_only_both_together_may_show_every_write(tmp_path: FsPath) -> None:
    either = 'if n > 0:\n    if x:\n        log.info("p")\n    else:\n        log.info("q")\n'
    made = Def(tmp_path, _in_try(COUNT + either + COMMIT))
    assert made.after('"p"', '"q"') and not made.after('"p"') and not made.after('"q"') and not made.after()


@pytest.mark.parametrize(("body", "shown"), [
    # what is raised past the write: the handler rolls back, or does not, or there is none, or it takes one kind alone
    ("try:\n    " + S + "    g(x)\n    " + P + "except Exception:\n    self.rollback()\n    return False\n", True),
    ("try:\n    " + S + "    g(x)\n    " + P + "except Exception:\n    return False\n", False),
    ("try:\n    " + S + "    g(x)\n    " + P + "except:\n    self.rollback()\n", True),
    ("try:\n    " + S + "    g(x)\n    " + P + "except ValueError:\n    self.rollback()\n    return False\n", False),
    (S + "g(x)\n" + P, False), (S + P + "g(x)\n", True),
    (S + "pass\n" + P, True), (S + "try:\n    " + P + "except Exception:\n    self.rollback()\n", True),
    # one try's handler takes nothing that another raises, nor what its own raise
    ("try:\n    " + S + "    g(x)\n    " + P + "except ValueError:\n    self.rollback()\ntry:\n    pass\n"
     "except Exception:\n    self.rollback()\n", False),
    ("try:\n    g(x)\nexcept Exception:\n    " + S + "    g(x)\n    " + P, False),
    ("try:\n    for one in xs:\n        " + S + "        g(one)\n        " + P +
     "except Exception:\n    g(x)\n", False),
    # retryChildTasks_JEDI: out of the loop, into a handler that rolls back only where the def began the transaction
    ("try:\n    for one in xs:\n        " + S + "        g(one)\n        " + P +
     "except Exception:\n    if x:\n        self.rollback()\n    return False\n", False),
    ("try:\n    for one in xs:\n        " + S + "        g(one)\n        " + P +
     "except Exception:\n    self.rollback()\n    return False\n", True),
    ("for one in xs:\n    try:\n        " + S + "        g(one)\n        " + P +
     "    except Exception:\n        self.rollback()\n", True),
    ("for one in xs:\n    try:\n        " + S + "        g(one)\n        " + P +
     "    except Exception:\n        pass\n", False),
    # out of the loop, into a handler that may raise before it rolls back
    ("try:\n    for one in xs:\n        " + S + "        g(one)\n        " + P +
     "except Exception:\n    g(x)\n    self.rollback()\n    return False\n", False),
    # what brought the run into a ``finally``, a raise or a return, goes on when it ends
    ("try:\n    g(x)\nfinally:\n    " + S + P, False), ("try:\n    return g(x)\nfinally:\n    " + S + P, False),
    # killChildTasks_JEDI: the line comes right after the write, and only its own print may raise before it is written
    ("try:\n    for one in xs:\n        " + S + "        " + P + "        g(one)\n"
     "except Exception:\n    if x:\n        self.rollback()\n    return False\n", True),
])  # fmt: skip
def test_what_an_exception_past_the_write_leaves_standing_has_no_line(
        tmp_path: FsPath, body: str, shown: bool) -> None:  # fmt: skip
    assert Def(tmp_path, body).after('"p"') == shown


#: getTasksToRefine_JEDI's DELETE: whether the transaction is committed is told by a flag of the def's own, given before
FLAGGED = """\
for one in xs:
    ok = {}
    try:
        self.cur.execute(S, x)
        log.info("p")
        if x:
            self.commit()
            continue
    except Exception:
        log.info(x)
    if ok:
        self.commit()
    else:
        self.rollback()
"""


@pytest.mark.parametrize("body", [
    # _check_task_with_unprocessed_inputs: no try of its own, and what its caller does is not read here
    S + P, S + P + COMMIT, "try:\n    " + S + "    " + P + "except ValueError:\n    self.rollback()\n    return False\n",
    # killChildTasks_JEDI: the handler rolls back only where the def began the transaction
    "try:\n    for one in xs:\n        " + S + "        " + P + "        g(one)\n"
    "except Exception:\n    if x:\n        self.rollback()\n    return False\n",
    # it goes on: to the end, to a commit, to the next turn, or raises again
    "try:\n    " + S + "    " + P + "except Exception:\n    pass\n",
    "try:\n    " + S + "    " + P + "except Exception:\n    self.commit()\n    return False\n",
    "for one in xs:\n    try:\n        " + S + "        " + P + "    except Exception:\n        continue\n" + COMMIT,
    _in_try(FLAGGED.format("True")), _in_try(FLAGGED.format("x")),
    # it raises again, or what it runs before it rolls back may
    "try:\n    " + S + "    " + P + "except Exception:\n    raise\n",
    "try:\n    " + S + "    " + P + "except Exception:\n    if x:\n        raise RuntimeError(x)\n    self.rollback()\n",
    "try:\n    " + S + "    " + P + "except Exception:\n    log.info(x)\n    self.rollback()\n    return False\n",
    FLAGGED.format("False"),
    # a rollback that raised itself is none
    "try:\n    " + S + "    " + P + "except Exception:\n    try:\n        self.rollback()\n    finally:\n        pass\n",
    # what is rolled back past the commit was no longer the write
    "try:\n    " + S + "    " + P + "except Exception:\n    self.commit()\n    self.rollback()\n    return False\n",
    _in_try("try:\n    " + S + "    " + P + "except Exception:\n    self.commit()\n    self.rollback()\n    return False\n"),
    # an inner one that goes on, whatever the outer does
    _in_try("try:\n    " + S + "    " + P + "except Exception:\n    pass\n"),
])  # fmt: skip
def test_a_write_that_raises_itself_may_stand_with_no_line_after_it(tmp_path: FsPath, body: str) -> None:
    """3.15.147: PATH's ways begin once the write ran, so its own exception is asked for by itself."""
    assert Def(tmp_path, body).may_stand_raised()


@pytest.mark.parametrize("body", [
    "try:\n    " + S + "    " + P + "except ValueError:\n    self.rollback()\n    return False\n"
    "except Exception:\n    self.rollback()\n",
    _in_try("try:\n    " + S + "    " + P + "except Exception:\n    log.info(x)\n    self.rollback()\n    return False\n"),
    _in_try("try:\n    " + S + "    " + P + "except Exception:\n    raise\n"),
    _in_try("try:\n    " + S + "    " + P + "except Exception:\n    log.info(x)\n    return self.rollback()\n"),
    "for one in xs:\n    try:\n        " + S + "        " + P + "    except Exception:\n        self.rollback()\n",
    _in_try(FLAGGED.format("False")),
])  # fmt: skip
def test_a_write_whose_own_exception_ends_in_a_rollback_cannot_stand(tmp_path: FsPath, body: str) -> None:
    assert not Def(tmp_path, body).may_stand_raised()


@pytest.mark.parametrize(("run", "table", "rests"), [
    ("execute", "jedi_tasks", aims.RAISED), ("execute", "jobs_statuslog", aims.RAISED),
    # the rows before the one that failed may stand; and a table that the words do not name
    ("executemany", "jedi_tasks", None), ("execute", "jedi_datasets", None), ("execute", "", None),
])  # fmt: skip
def test_that_a_write_which_raised_did_nothing_is_said_of_an_execute_on_the_named_tables_alone(
        tmp_path: FsPath, run: str, table: str, rests: Any) -> None:  # fmt: skip
    write = S.replace("execute", run)

    def said(body: str, *more: Any, alone: bool = False) -> Any:
        made = Def(tmp_path, body)
        (target,) = made.at("(S, x)")
        pin: Any = type("Pin", (), {"path": made.path, "flow": made.flow})()
        own = SimpleNamespace(site=SiteKey(target, "call"), statement="a text", table=TableKey(table) if table else None)
        return aims.if_raised(pin, target, more if alone else [own, *more], made.at("commit()"), made.at("rollback()"))

    assert said(write + P) == rests and said(_in_try(write + P)) == ()  # rolled back, nothing is rested on
    other = SimpleNamespace(site=None, statement=None, table=None)
    assert said(write + P, other) == rests  # a store beside it is no statement
    assert said(write + P, other, alone=True) is None  # and of what is no text nothing is known
    beside = SimpleNamespace(site=_call(Def(tmp_path, write + P), "(S, x)"), statement="b", table=TableKey("jedi_files"))
    assert said(write + P, beside) is None  # nor where one of its texts writes another table


LOCK = "self.cur.execute(LOCK, x)\n"
FAILS = """\
skip = False
try:
    self.cur.execute(LOCK, x)
except Exception:
    skip = {}
if not skip:
    log.info("p")
    self.cur.execute(S, x)
"""


@pytest.mark.parametrize(("body", "held"), [
    (LOCK + P + S, True), (LOCK + "g(x)\n" + P + S + "g(x)\n" + COMMIT, True), ("self.commit()\n" + LOCK + P + S, True),
    # what runs SQL past the line may have written the row, or a history's, before the write: the def's own, one that a
    # call reaches, and one whose target is not known
    (LOCK + P + "self.cur.execute(T, x)\n" + S, False), (LOCK + P + "self.runs(x)\n" + S, False),
    (LOCK + P + "if x:\n    self.deeper(x)\n" + S, False), (LOCK + P + "g(x)\n" + S, False),
    (LOCK + P + "self.still(x)\n" + S, True), (LOCK + "self.runs(x)\n" + P + S + "self.runs(x)\n", True),
    ("for one in xs:\n    " + LOCK + "    " + P + "    " + S + "    self.runs(x)\n", True),
    (LOCK + "if x:\n    " + P + "    " + S, True), ("for one in xs:\n    " + LOCK + "    " + P + "    " + S, True),
    (P + LOCK + S, False), (LOCK + "if x:\n    " + P + S, False), ("if x:\n    " + LOCK + P + S, False), (P + S, False),
    (LOCK + "self.commit()\n" + P + S, False), (LOCK + P + "self.rollback()\n" + S, False),
    (LOCK + P + "if x:\n    self.ends(x)\n" + S, False),
    # one lock for every turn is of one row
    (LOCK + "for one in xs:\n    " + P + "    " + S, False),
    # getTasksToExecCommand_JEDI: a lock that failed is told by a flag of the def's own
    (FAILS.format("True"), True), (FAILS.format("x"), False), (FAILS.format("False"), False),
    # another turn's end is past this turn's lock no longer
    ("for one in xs:\n    " + LOCK + "    " + P + "    " + S + "    self.commit()\n", True),
])  # fmt: skip
def test_a_line_past_the_rows_lock_in_the_writes_transaction(tmp_path: FsPath, body: str, held: bool) -> None:
    assert Def(tmp_path, body).past_lock() == held


def test_the_locks_own_statement_and_the_target_are_no_line_between(tmp_path: FsPath) -> None:
    made: Any = Def(tmp_path, LOCK + P + S)
    (lock,), (target,) = made.at("execute(LOCK"), made.at("execute(S")
    assert not made.locked(target, lock, [lock], []) and not made.locked(target, target, [lock], [])
    assert not made.locked(target, made.at('"p"')[0], [lock], [target])  # what ends in the write's own call
    assert made.path.may_follow(lock, target) and not made.path.may_follow(target, lock)
    assert not made.path.may_follow(target, target)
    turns: Any = Def(tmp_path, "for one in xs:\n    " + P + "    " + S)  # the print's next turn is no line past it
    (target,), (line,) = turns.at("execute(S"), turns.at('"p"')
    assert turns.path.may_follow(line, target) and not turns.path.may_follow(target, line)


def test_arms_that_no_way_takes_together_show_nothing(tmp_path: FsPath) -> None:
    made = Def(tmp_path, _in_try(COUNT + "if n > 0:\n    " + P + "else:\n    g(x)\n" + COMMIT))
    (target,), (test,) = made.at("execute(S"), made.at("if n > 0")
    ends: Any = {"commits": made.at("commit()"), "rollbacks": made.at("rollback()")}
    for sides, shown in ((("body",), True), (("orelse",), False), (("body", "orelse"), False)):
        arms = tuple(ArmKey(test, side, 0) for side in sides)
        assert made.path.after(target, made.at('"p"'), taken=arms, **ends) == shown


RAISED = "try:\n    {}    return False\nexcept Exception:\n    {}\n"


def _call(made: Def, *words: str) -> Any:
    """The one call that stands as a statement and holds one of *words*."""
    (stmt,) = made.at(*words)
    return SiteKey(stmt, "call")


@pytest.mark.parametrize("arm", ["pass", "try:\n        pass\n    finally:\n        pass"])
def test_what_a_call_did_before_it_raised_stands_in_the_handler(tmp_path: FsPath, arm: str) -> None:
    """The way on from a call that raised is its handler's, and what it ran before is of the same transaction."""
    raised, runs = RAISED.format("self.runs(x)\n", arm), {DefKey(M, "P.runs")}
    made = Def(tmp_path, raised + S)
    assert made.path.quiet(made.at("execute(S")[0], runs) is None
    made = Def(tmp_path, S + raised + "self.still(x)\n")
    assert made.path.alone(_call(made, "still(x)"), made.at("execute(S"), [], runs, may_end=[], sure=made.at("execute(S"),
                           handed=False) is None  # fmt: skip
    assert not Def(tmp_path, LOCK + P + raised + S).past_lock()
    made = Def(tmp_path, S + RAISED.format("self.ends(x)\n", arm) + "self.commit()\n" + P)
    assert made.path.committed_by(made.at("execute(S")[0], made.at("commit()"), made.at("ends(")) == ((), ())
    # a handler that does not lead there
    kept = "if x:\n" + textwrap.indent(RAISED.format("self.runs(x)\n", "return True"), "    ")
    made = Def(tmp_path, kept + S)
    assert made.path.quiet(made.at("execute(S")[0], runs) is not None
    assert Def(tmp_path, LOCK + P + kept + S).past_lock()


def test_a_raise_leads_into_the_first_statement_of_a_try_that_begins_the_handler(tmp_path: FsPath) -> None:
    made = Def(tmp_path, "try:\n    self.runs(x)\nexcept Exception:\n    try:\n        " + S + "    finally:\n        pass\n")
    assert made.path.quiet(made.at("execute(S")[0], {DefKey(M, "P.runs")}) is None


def test_a_value_handed_over_in_a_loop_may_be_written_past_it(tmp_path: FsPath) -> None:
    """A ``while`` is left by its header, which is no other turn's then."""
    for loop in ("for one in xs:\n    ", "while x:\n    "):
        for more, alone in (("", True), (S, False), ("self.commit()\n" + S, True)):
            made = Def(tmp_path, loop + S + "    self.still(x)\n" + more)
            writes, call = made.at("execute(S"), _call(made, "still(x)")
            got = made.path.alone(call, writes, made.at("commit()"), set(), may_end=[], sure=writes, handed=True)
            assert (got is not None) == alone


@pytest.mark.parametrize(("body", "first"), [
    (P, True), ("y = x\n" + P, True), ("g(x)\n" + P, False), ("if x:\n    return\n" + P, False),
    ("return\n" + P, False),  # no run comes to it
    (RAISED.format("g(x)\n", "pass") + P, False),  # it comes only where another call failed
    ("(x)\n" + P, False),
])  # fmt: skip
def test_a_print_comes_first_where_nothing_before_it_may_fail(tmp_path: FsPath, body: str, first: bool) -> None:
    made = Def(tmp_path, body)
    assert made.path.comes_first(_call(made, '"p"')) == first


Q = 'log.info("q")\n'


@pytest.mark.parametrize(("body", "ran"), [
    # the place, a line past it, and one before: S, P, Q
    (Q + S + P, True), (Q + S + "g(x)\n" + P, True), (P + S + Q, False),
    (Q + "if x:\n    " + S + P, False), ("if x:\n    " + Q + "    " + S + P, True),
    ("if x:\n    " + Q + "    " + S + "    " + P, True),
    # what S raised may be let go by, with the line all the same
    (Q + "try:\n    " + S + "except Exception:\n    pass\n" + P, False),
    (Q + "try:\n    " + S + "except Exception:\n    return False\n" + P, True),
    (Q + "try:\n    g(x)\n    " + S + "except Exception:\n    pass\n" + P, False),
    # within one turn: the line of a turn that left the place out is no line past it
    ("for one in xs:\n    " + Q + "    " + S + "    " + P, True),
    ("for one in xs:\n    " + Q + "    if x:\n        continue\n    " + S + "    " + P, True),
    ("for one in xs:\n    " + Q + "    if x:\n        " + S + "    " + P, False),
    ("for one in xs:\n    " + Q + "    " + S + P, False),
    ("for one in xs:\n    " + Q + "    if x:\n        continue\n    " + S + P, False),
    # the line of one turn and the later one of the next, in neither of which the place ran
    ("for one in xs:\n    if x:\n        " + Q + "        if g(x):\n            continue\n        " + S + "    " + P,
     False),
    ("if x:\n    " + Q + "    " + S + "    return False\n" + P, False),  # no way leads past the place to it
    ("for one in xs:\n    " + S + "    if x:\n        " + P + "        break\nelse:\n    " + Q, False),
    (Q + "for one in xs:\n    " + S + "    " + P, False),
    ("for one in xs:\n    " + P + "    " + Q + "    " + S, False),  # the next turn's
])  # fmt: skip
def test_a_later_line_that_every_way_from_an_earlier_one_reaches_through_the_place(
        tmp_path: FsPath, body: str, ran: bool) -> None:  # fmt: skip
    """3.15.142 B: a pass whose lines are Q and P ran S."""
    made = Def(tmp_path, body)
    (place,), (to,), (line,) = made.at("execute(S"), made.at('"p"'), made.at('"q"')
    assert made.path.only_through(place, line, to) == ran
    assert not made.path.only_through(place, line, place) and not made.path.only_through(place, place, to)


@pytest.mark.parametrize(("test", "one_row", "several"), [
    ("n == 1", True, False), ("n > 0", True, True), ("n != 0", True, True), ("n == 2", False, False)])  # fmt: skip
def test_a_line_where_one_row_changed_tells_only_of_a_target_that_changes_no_more(
        tmp_path: FsPath, test: str, one_row: bool, several: bool) -> None:  # fmt: skip
    """The archive's copies of one job are two rows: a count that is not one says nothing there of a run that wrote."""
    made = Def(tmp_path, _in_try(COUNT + f"if {test}:\n    " + P + COMMIT))
    (target,), (line,) = made.at("execute(S"), made.at('"p"')
    ends = aims._Ends(tuple(made.at("commit()")), tuple(made.at("rollback()")), ())
    pin: Any = SimpleNamespace(flow=made.flow, path=made.path)
    site = SiteKey(line, "call")  # its print
    for once, told in ((True, one_row), (False, several)):
        assert aims._past(pin, target, {site: line}, ends, once) == ((site,) if told else ())


def test_one_row_is_changed_at_most_where_every_table_written_has_an_identity() -> None:
    pin: Any = SimpleNamespace(tables=[SimpleNamespace(name="LIVE", identity=["id"]), SimpleNamespace(name="OLD", identity=[])])

    def said(*tables: Any) -> bool:
        one: Any = SimpleNamespace(writes=[SimpleNamespace(table=table) for table in tables])
        return aims._one_row(pin, one)

    live, old = TableKey("live"), TableKey("old")
    assert said(live) and said(live, live)
    assert not said(old) and not said(live, old) and not said(TableKey("unknown")) and not said(None)


@pytest.mark.parametrize(("body", "next_"), [
    (S + P, True), (COUNT + P, True), (S + "if x:\n    " + P, True), (S + "if x:\n    y = 1\n" + P, True),
    ("if x:\n    " + S + "    " + P, True), (P + S, False), ("if x:\n    " + S + "else:\n    " + P, False),
    # an end, other SQL, another print or an open call between: on every way to it, or on one alone
    *[(S + between + P, False) for between in (
        "self.commit()\n", "self.rollback()\n", "self.ends(x)\n", "self.cur.execute(T, x)\n", 'log.info("q")\n',
        "self.runs(x)\n", "self.deeper(x)\n", "g(x)\n", "if x:\n    self.commit()\n", 'if x:\n    log.info("q")\n',
        "if x:\n    self.runs(x)\n")],
    (S + "self.still(x)\n" + P, True),
    # where it leads no further, or stands before or after both
    (S + "if x:\n    self.commit()\n    return True\n" + P, True), (S + P + "self.commit()\n", True),
    ("self.cur.execute(T, x)\n" + S + P, True), ("if x:\n    self.cur.execute(T, x)\nelse:\n    " + S + P, True), (S + 'if x:\n    log.info("q")\nelse:\n    ' + P, True),
    # a call in the line itself runs before it is printed
    (S + 'log.info("p", self.runs(x))\n', False), (S + 'log.info("p", self.still(x))\n', True),
    # the next turn of a loop is a way, and one that runs the write again is that run's own
    ("for one in xs:\n    " + S + "    " + P, True), ("for one in xs:\n    " + P + "    " + S, True),
    ("for one in xs:\n    " + P + "    self.cur.execute(T, x)\n    " + S, True),
    ("for one in xs:\n    self.cur.execute(T, x)\n    " + P + "    " + S, False),
    ("for one in xs:\n    " + S + "    " + P + "    self.commit()\n", True), ("for one in xs:\n    " + S + P, True),
    ("for one in xs:\n    " + S + "self.commit()\n" + P, False),
])  # fmt: skip
def test_a_line_that_is_the_next_thing_of_its_run_after_the_write(tmp_path: FsPath, body: str, next_: bool) -> None:
    """3.15.148 (1): between the two no end of the transaction, no other SQL and no other print."""
    made = Def(tmp_path, body)
    (target,), (to,) = made.at("execute(S"), made.at('"p"')
    stops = {*made.at("commit()", "rollback()", "ends("), *made.at("execute("), *made.at('"q"')}
    got = made.path.next_after(target, to, stops, {DefKey(M, "P.runs")})
    assert got == (("no_runtime_methods",) if next_ else None)  # what the call of the log itself rests on
    assert made.path.next_after(target, target, (), {DefKey(M, "P.runs")}) is None  # nor is it that of itself
    assert made.path.next_after(target, to, {*stops, to}, {DefKey(M, "P.runs")}) is None
