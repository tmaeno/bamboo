"""Where a status is written and its history may not say so (bamboo.codemap.panda.recorded; R1904, R1906)."""

from __future__ import annotations

import ast
import json
import textwrap
from dataclasses import replace
from typing import Literal, Optional

import pytest

import bamboo.codemap.panda  # noqa: F401  -- sets the SQL dialect, as the build does
from bamboo.codemap.core import pathcond
from bamboo.codemap.core.corpus import read_modules
from bamboo.codemap.core.keys import Corpus, DefKey, KeyFormError, Module, SiteKey, Span
from bamboo.codemap.core.models import EndWay, ThroughEnd
from bamboo.codemap.panda import recorded, rowids

_M = Module(Corpus("panda", "panda-server"), "mod.py")
_DEF = DefKey(_M, "P.f")
#: The calls below which the transaction may end, by the method called.
_BELOW: dict[str, tuple[tuple[Literal["commit", "rollback"], ...], bool]] = {
    "loads": (("commit", "rollback"), False), "metrics": (("rollback",), False),
    "within": (("commit",), True)}  # fmt: skip


def _read(body: str, below: bool = True, runs: Optional[int] = None, one_row: tuple[bool, ...] = (True,),
          rows: recorded.Rows = lambda _func, _run, _record: "", texts: tuple[tuple[int, ...], ...] = ((),)
          ) -> recorded.Recorded:  # fmt: skip
    """The reading of ``P.f`` with *body*: its status writes run ``UPDATE``, a Write for each of *one_row* and of
    *texts*, each the lines of *body* whose statements write its parts, its recorder is ``self.record(..)``."""
    head = ("class P:\n    def f(self, job, given: list, useCommit=True, keep: bool = given, kind=None, *, "
            "late=False):\n")  # fmt: skip
    source = head + textwrap.indent(textwrap.dedent(body), " " * 8)
    tree = read_modules([(_M, source.encode())]).trees[_M]
    pathcond.attach_parents(tree)
    func = next(one for one in ast.walk(tree) if isinstance(one, ast.FunctionDef))
    calls = [one for one in ast.walk(func) if isinstance(one, ast.Call) and isinstance(one.func, ast.Attribute)]

    def site(call: ast.Call) -> SiteKey:
        return SiteKey(Span(_M, call.lineno, call.col_offset, call.end_lineno or 0, call.end_col_offset or 0), "call")

    elsewhere = Span(_M, runs, 0, runs, 9) if runs is not None else None
    parts = {one.lineno - 2: Span(_M, one.lineno, one.col_offset, one.end_lineno or 0, one.end_col_offset or 0)
             for one in ast.walk(func) if isinstance(one, (ast.Assign, ast.AugAssign))}  # fmt: skip
    writes = [recorded.Write(site(one), _DEF, func, elsewhere, one_row=alone, pieces=tuple(parts[at] for at in text))
              for one in calls if "UPDATE" in ast.unparse(one) for alone in one_row for text in texts]  # fmt: skip
    records = {_DEF: [(site(one), one) for one in calls if getattr(one.func, "attr", "") == "record"]}
    ends = [(one, ThroughEnd(line=one.lineno, leaves=held[1], ends=tuple(
        EndWay(kind=kind, way=("load:9",)) for kind in held[0])))
        for one in calls if (held := _BELOW.get(getattr(one.func, "attr", "")))]  # fmt: skip
    return recorded.read(writes, records, lambda def_: ends if below else [], rows)


def _between(found: recorded.Recorded) -> list[tuple[int, int, bool, tuple[str, ...], int]]:
    """Each entry's lines counted from the body's first."""
    return [(one.write.span.line - 2, one.end - 2, one.own, one.kinds, one.record.span.line - 2)
            for one in found.between]  # fmt: skip


def _unrecorded(found: recorded.Recorded) -> list[tuple[int, list[int], list[int]]]:
    return [(one.write.span.line - 2, [line - 2 for line in one.commits], [line - 2 for line in one.out])
            for one in found.unrecorded]  # fmt: skip


_BOTH = ("commit", "rollback")


@pytest.mark.parametrize(("body", "between", "unrecorded"), [
    # recorded in its own transaction
    ("self.cur.execute('UPDATE t')\nself.record(job)\nself._commit()\n", [], []),
    # insertNewJob: a call that commits, or rolls back and tells nobody.  After a commit there an exception is enough
    # for the status to stand with no record; updateJobStatus: one that only rolls back
    ("self.cur.execute('UPDATE t')\nself.loads()\nself.record(job)\nself._commit()\n",
     [(1, 2, False, _BOTH, 3)], [(1, [2], [])]),
    ("self.cur.execute('UPDATE t')\nself.metrics()\nself.record(job)\nself._commit()\n",
     [(1, 2, False, ("rollback",), 3)], []),
    # what it raises is caught and the call is met all the same
    ("self.cur.execute('UPDATE t')\ntry:\n    self.loads()\nexcept Exception:\n    pass\nself.record(job)\n",
     [(1, 3, False, _BOTH, 6)], []),
    ("self.cur.execute('UPDATE t')\ntry:\n    self.loads()\nexcept KeyError:\n    pass\nself.record(job)\n",
     [(1, 3, False, _BOTH, 6)], [(1, [3], [])]),
    # killJob: the own rollback behind the commit undoes nothing
    ("try:\n    self.cur.execute('UPDATE t')\n    self.loads()\n    self.record(job)\n    self._commit()\n"
     "    return True\nexcept Exception:\n    self._rollback()\n    return False\n",
     [(2, 3, False, _BOTH, 4)], [(2, [3], [])]),
    # before the write, and behind the recorder's call, it breaks nothing
    ("self.loads()\nself.cur.execute('UPDATE t')\nself.record(job)\nself.loads()\nself._commit()\n", [], []),
    # the def's own
    ("self.cur.execute('UPDATE t')\nself._commit()\nself.record(job)\nself._commit()\n",
     [(1, 2, True, ("commit",), 3)], [(1, [2], [])]),
    ("self.cur.execute('UPDATE t')\nif given:\n    self._rollback()\nself.record(job)\nself._commit()\n",
     [(1, 3, True, ("rollback",), 4)], []),
    # another status write on the way to the end: that one's; between the end and the call: still this one's
    ("self.cur.execute('UPDATE t')\nself.cur.execute('UPDATE u')\nself.loads()\nself.record(job)\nself._commit()\n",
     [(2, 3, False, _BOTH, 4)], [(2, [3], [])]),
    ("self.cur.execute('UPDATE t')\nself.loads()\nself.cur.execute('UPDATE u')\nself.record(job)\nself._commit()\n",
     [(1, 2, False, _BOTH, 4)], [(1, [2], [])]),
    # undone before the call that may end it: the own rollback is between, not the call
    ("self.cur.execute('UPDATE t')\nself._rollback()\nself.loads()\nself.record(job)\nself._commit()\n",
     [(1, 2, True, ("rollback",), 4)], []),
    # each end of its own transaction, up to the first the def makes itself; the first call met
    ("self.cur.execute('UPDATE t')\nself.loads()\nself._commit()\nself.record(job)\nself.record(job)\n",
     [(1, 2, False, _BOTH, 4), (1, 3, True, ("commit",), 4)], [(1, [2, 3], [])]),
    # left by the end alone; by an exception out of a handler
    ("self.cur.execute('UPDATE t')\ntry:\n    self.loads()\nexcept Exception:\n    pass\n", [], [(1, [3], [5])]),
    ("self.cur.execute('UPDATE t')\ntry:\n    self.note()\nexcept Exception:\n    self.loads()\nself.record(job)\n",
     [(1, 5, False, _BOTH, 6)], [(1, [5], [])]),
    ("self.cur.execute('UPDATE t')\nself.cur.execute('UPDATE u')\nif given:\n    return\nself.record(job)\n",
     [], [(2, [], [4])]),
    # updateJob: a test not read before the call
    ("self.cur.execute('UPDATE t')\nif given:\n    self.record(job)\nself._commit()\n", [], [(1, [4], [])]),
    # a call may end it or not: where the def is left the transaction may still be open
    ("self.cur.execute('UPDATE t')\nself.loads()\nif given:\n    return False\nself.record(job)\nself._commit()\n",
     [(1, 2, False, _BOTH, 5)], [(1, [2], [4])]),
    ("self.cur.execute('UPDATE t')\nself.loads()\n", [], [(1, [2], [2])]),
    ("self.cur.execute('UPDATE t')\nself.metrics()\n", [], [(1, [], [2])]),
    ("self.cur.execute('UPDATE t')\nif given:\n    return\nself.record(job)\nself._commit()\n", [], [(1, [], [3])]),
    # an exception hands it to the caller, who is told
    ("self.cur.execute('UPDATE t')\nif given:\n    raise ValueError\nself.record(job)\nself._commit()\n", [], []),
])  # fmt: skip
def test_the_ends_between_a_write_and_its_record_and_the_writes_with_none(
        body: str, between: list[tuple[int, int, bool, tuple[str, ...], int]],
        unrecorded: list[tuple[int, list[int], list[int]]]) -> None:  # fmt: skip
    found = _read(body)
    assert (_between(found), _unrecorded(found), found.not_read) == (between, unrecorded, ())


@pytest.mark.parametrize(("body", "unrecorded"), [
    # killJob: the flag a changed row sets; a write that changed none wrote no status
    ("done = False\nself.cur.execute('UPDATE t')\nn = self.cur.rowcount\nif n == 0:\n    self.note()\nelse:\n"
     "    done = True\nif done:\n    self.record(job)\nself._commit()\n", []),
    ("done = False\nself.cur.execute('UPDATE t')\nif self.cur.rowcount == 1:\n    done = True\nif done:\n"
     "    self.record(job)\nself._commit()\n", []),
    # the count of a run a callee may make is not the write's
    ("done = False\nself.cur.execute('UPDATE t')\nself.note()\nif self.cur.rowcount == 1:\n    done = True\nif done:\n"
     "    self.record(job)\nself._commit()\n", [(2, [8], [])]),
    # a flag held from before the write, one that may hold another thing, a parameter
    ("done = True\nself.cur.execute('UPDATE t')\nif done:\n    self.record(job)\nself._commit()\n", []),
    ("done = True\nif given:\n    done = False\nself.cur.execute('UPDATE t')\nif done:\n    self.record(job)\n"
     "self._commit()\n", [(4, [7], [])]),
    ("self.cur.execute('UPDATE t')\nif job:\n    self.record(job)\nself._commit()\n", [(1, [4], [])]),
    ("done = given\nself.cur.execute('UPDATE t')\nif done:\n    self.record(job)\nself._commit()\n", [(2, [5], [])]),
    # bound on some ways only
    ("if given:\n    done = True\nself.cur.execute('UPDATE t')\nif done:\n    self.record(job)\nself._commit()\n",
     [(3, [6], [])]),
    # one constant decides the next
    ("last = False\nself.cur.execute('UPDATE t')\ndone = True\nif done:\n    last = True\nif last:\n"
     "    self.record(job)\nself._commit()\n", []),
    # a constant or another thing; bound by a function inside; a part of a constant; one added to
    ("done = True\nif given:\n    done = job\nself.cur.execute('UPDATE t')\nif done:\n    self.record(job)\n"
     "self._commit()\n", [(4, [7], [])]),
    ("done = True\ndef undo():\n    nonlocal done\n    done = False\nself.cur.execute('UPDATE t')\nundo()\nif done:\n"
     "    self.record(job)\nself._commit()\n", [(5, [9], [])]),
    ("done, more = 'ab'\nself.cur.execute('UPDATE t')\nif done == 'ab':\n    self.record(job)\nself._commit()\n",
     [(2, [5], [])]),
    ("n = 1\nself.cur.execute('UPDATE t')\nn += 1\nif n == 1:\n    self.record(job)\nself._commit()\n", [(2, [6], [])]),
    # executemany's count is of many runs
    ("self.cur.executemany('UPDATE t', given)\nif self.cur.rowcount == 0:\n    return\nself.record(job)\n"
     "self._commit()\n", [(1, [], [3])]),
])  # fmt: skip
def test_a_way_goes_where_a_write_of_one_row_and_the_constants_after_it_take_it(
        body: str, unrecorded: list[tuple[int, list[int], list[int]]]) -> None:  # fmt: skip
    assert _unrecorded(_read(body)) == unrecorded


def test_a_write_of_many_rows_takes_both_sides_of_a_count_of_one_and_the_one_of_some_rows() -> None:
    """``if nRow != 1:`` after an UPDATE of a task's jobs: three rows changed go into it (R1922)."""
    body = """\
        self.cur.execute('UPDATE t')
        if self.cur.rowcount {test}:
            self._commit()
            return
        self.record(job)
        self._commit()
        """
    one, none = (textwrap.dedent(body).replace("{test}", test) for test in ("!= 1", "== 0"))
    # a statement on a table named at run time changes one row where it does in each
    for held in ((False,), (True, False), (False, True)):
        assert _unrecorded(_read(one, one_row=held)) == [(1, [3], [])], held
    assert _unrecorded(_read(one, one_row=(True, True))) == [] and _unrecorded(_read(none, one_row=(False,))) == []


def test_the_parameter_that_decides_the_commit_has_one_value_on_a_way() -> None:
    """archiveJob rolls back with ``useCommit`` and raises without it: no way returns with the write standing;
    ppEventServiceJob returns without it, and its caller does not learn of it."""
    body = """\
        try:
            self.cur.execute('UPDATE t')
            self.record(job)
            if useCommit:
                self._commit()
            return True
        except Exception:
            if useCommit:
                self._rollback()
            {raises}
            return False
        """
    raises_body = textwrap.dedent(body).replace("{raises}", "if not useCommit:\n        raise")
    raises, silent = _read(raises_body), _read(textwrap.dedent(body).replace("{raises}", "self.note()"))
    assert _unrecorded(raises) == []
    assert _unrecorded(silent) == [(2, [], [11])]
    # bound again it may hold another value at the next test
    again = textwrap.dedent(body).replace("{raises}", "useCommit = given\n    if not useCommit:\n        raise")
    assert _unrecorded(_read(again)) == [(2, [], [13])]
    # found by the test around the commit, not by its name; one that is no flag may test otherwise once it is changed
    for name, flag in (("keep", True), ("late", True), ("given", False), ("kind", False)):
        other = textwrap.dedent(body).replace("useCommit", name).replace("{raises}", f"if not {name}:\n        raise")
        assert _unrecorded(_read(other)) == ([] if flag else [(2, [], [12])]), name
    unguarded = raises_body.replace("    if useCommit:\n        self._commit()\n", "    self._commit()\n")
    assert _unrecorded(_read(unguarded)) == [(2, [], [11])]
    # a write that runs with one value alone is read with that one
    only = "if useCommit:\n    self.cur.execute('UPDATE t')\nif useCommit:\n    self.record(job)\n    self._commit()\n"
    assert _unrecorded(_read(only + "return 1\n")) == []


def test_a_call_handed_the_deciding_parameter_may_commit_under_either_value() -> None:
    body = "self.cur.execute('UPDATE t')\nself.loads(useCommit)\nself.record(job)\nif useCommit:\n    self._commit()\n"
    found = _read(body)
    assert (_between(found), _unrecorded(found)) == ([(1, 2, False, _BOTH, 3)], [(1, [2], [])])


def test_one_turn_of_the_loops_round_the_write_is_read() -> None:
    """The next task's end, and its record, are not this one's (getTasksToExecCommand_JEDI)."""
    body = """\
        for one in given:
            if job:
                self.record(one)
                self._commit()
            self.cur.execute('UPDATE t')
            {then}
        self._commit()
        """
    held = [_read(textwrap.dedent(body).replace("{then}", one)) for one in ("self.record(one)", "self.note()")]
    assert [(_between(one), _unrecorded(one)) for one in held] == [([], []), ([], [(5, [7], [])])]
    ahead = _read("for one in given:\n    self.loads()\n    self.record(one)\n    self.cur.execute('UPDATE t')\n"
                  "self._commit()\n")  # fmt: skip
    assert (_between(ahead), _unrecorded(ahead)) == ([], [(4, [5], [])])
    late = "for one in given:\n    self.cur.execute('UPDATE t')\nself.loads()\nself.record(job)\nself._commit()\n"
    assert _between(_read(late)) == [(2, 3, False, _BOTH, 4)]


def test_a_write_that_raised_wrote_nothing() -> None:
    """getTasksToRefine_JEDI's INSERT at 1210, whose handler deletes the task and commits at 1270."""
    body = """\
        try:
            self.cur.execute('UPDATE t')
        except Exception:
            self._commit()
            return
        self.record(job)
        self._commit()
        """
    found = _read(textwrap.dedent(body))
    assert (found.between, found.unrecorded, len(found.writes)) == ((), (), 1)


def test_a_write_whose_ways_are_not_read_says_why() -> None:
    body = "self.cur.execute('UPDATE t')\nself.record(job)\nself._commit()\n"
    assert _read(body, runs=4).not_read == ()  # run in the def itself
    assert [(one.def_, one.why) for one in _read(body, runs=400).not_read] == [(_DEF, "runs in another def")]
    assert len(_read(body, runs=400).writes) == 1
    found = _read("with self.within():\n    self.cur.execute('UPDATE t')\n    self.record(job)\n")
    assert [one.why for one in found.not_read] == ["an end as a with is left"] and not found.between
    site = SiteKey(Span(_M, 1, 0, 1, 9), "call")
    for one, why in ((recorded.Write(site, None, None), "no statement of a def"),
                     (recorded.Write(site, _DEF, None, None, recorded.NO_COLUMNS), "its columns are not read"),
                     (recorded.Write(site, _DEF, None, None, recorded.NO_TABLE), "its table is not read"),
                     (recorded.Write(site, _DEF, None, None, recorded.UNDECLARED),
                      "its table is not one the DDL creates")):  # fmt: skip
        assert recorded.read([one, one], {}, lambda def_: [], lambda *_: "") == recorded.Recorded(
            (site,), (), (), (recorded.NotRead(site, one.def_, why),), ())  # fmt: skip
        if one.open:  # one Write of it that does set the status is enough
            for both in ([one, replace(one, open="")], [replace(one, open=""), one]):
                found = recorded.read(both, {}, lambda def_: [], lambda *_: "")
                assert [x.why for x in found.not_read] == ["no statement of a def"]
    with pytest.raises(KeyFormError):
        recorded.NotRead(site, None, "harmless")


def test_a_def_that_never_records_and_the_form() -> None:
    found = _read("self.cur.execute('UPDATE t')\nself._commit()\n")
    assert _unrecorded(found) == [(1, [2], [])]
    met = _read("self.cur.execute('UPDATE t')\nself.loads()\nself.record(job)\n")
    every = recorded.Recorded(
        found.writes, met.between, found.unrecorded, _read("self.cur.execute('UPDATE t')\n", runs=400).not_read,
        (recorded.RowNotShown(found.writes[0], met.between[0].record, rowids.ANOTHER),))  # fmt: skip
    held = json.loads(json.dumps(recorded.recorded_json(every)))
    assert recorded.recorded_from_json(held) == every and every.between and every.not_read
    assert set(held["row_not_shown"][0]) == {"write", "record", "why"}
    with pytest.raises(KeyFormError):
        recorded.RowNotShown(found.writes[0], met.between[0].record, "harmless")
    assert set(held["between"][0]) == {"write", "def", "end", "own", "kinds", "record"}
    with pytest.raises(KeyFormError):
        recorded.recorded_from_json({"writes": [], "between": [], "unrecorded": [], "not_read": []})


def _not_shown(found: recorded.Recorded) -> list[tuple[int, int, str]]:
    return [(one.write.span.line - 2, one.record.span.line - 2, one.why) for one in found.row_not_shown]


def test_the_recorder_s_calls_a_write_comes_to_first_are_asked_for_its_row() -> None:
    asked: list[tuple[int, int]] = []

    def rows(_func: ast.AST, run: ast.Call, record: ast.Call) -> str:
        asked.append((run.lineno - 2, record.lineno - 2))
        return rowids.ANOTHER if record.lineno == 6 else ""

    body = """\
        self.record(given)
        self.cur.execute('UPDATE t')
        if given:
            self.record(job)
        else:
            self.record(job)
        self.record(job)
        """
    found = _read(textwrap.dedent(body), rows=rows)
    # not the one before the write, nor the last, which no way comes to first
    assert asked == [(2, 4), (2, 6)] and _not_shown(found) == [(2, 4, rowids.ANOTHER)]
    # the ways a changed row takes alone
    counted = "self.cur.execute('UPDATE t')\nif self.cur.rowcount == 0:\n    self.record(job)\n"
    asked.clear()
    assert _not_shown(_read(counted, rows=rows)) == [] and asked == []


def test_a_call_in_a_loop_that_does_not_hold_the_write_is_no_record_of_it() -> None:
    """restartTasksForContentsUpdate_JEDI 1858 comes to 1921 in the loop after its own, for another task (R1935)."""
    later = """\
        for one in given:
            self.cur.execute('UPDATE t')
        for one in given:
            self.record(one)
        self._commit()
        """
    inner = "self.cur.execute('UPDATE t')\nfor one in given:\n    self.record(one)\nself._commit()\n"
    ends = "self.cur.execute('UPDATE t')\nself.metrics()\nfor one in given:\n    self.record(one)\nself._commit()\n"
    own = "for one in given:\n    self.cur.execute('UPDATE t')\n    self.record(one)\nself._commit()\n"
    outer = """\
        for one in given:
            for two in job:
                self.cur.execute('UPDATE t')
            self.record(one)
        self._commit()
        """
    for body, write, record, commit in ((textwrap.dedent(later), 2, 4, 5), (inner, 1, 3, 4), (ends, 1, 4, 5)):
        found = _read(body)
        assert (_unrecorded(found), _not_shown(found), found.between) == (
            [(write, [commit], [])], [(write, record, recorded.LATER_LOOP)], ()), body  # fmt: skip
    for body in (own, textwrap.dedent(outer)):
        found = _read(body)
        assert (found.unrecorded, found.row_not_shown) == ((), ()), body
    # it stands before no other call: the write's own behind it is asked too
    behind = "self.cur.execute('UPDATE t')\nwhile True:\n    self.record(given)\n    break\nself.record(job)\n"
    found = _read(behind, rows=lambda _func, _run, _record: rowids.ANOTHER)
    assert _not_shown(found) == [(1, 3, recorded.LATER_LOOP), (1, 5, rowids.ANOTHER)]
    # nor is one that only the next turn comes to
    turn = "for one in given:\n    if one:\n        self.record(one)\n    else:\n        self.cur.execute('UPDATE t')\n"
    assert _not_shown(_read(turn, rows=lambda _func, _run, _record: rowids.ANOTHER)) == []


#: updateTaskModTimeJEDI: the status goes into the text, and the row into the history, under ``kind is not None``.
_BY_TEXT = """sql = 'UPDATE t SET m=1'
if {before}:
    sql += ',status=:s'
{between}
self.cur.execute(sql + ' UPDATE')
if {after} and self.cur.rowcount > 0:
    self.record(job)
self._commit()
"""


def _by_text(before: str = "kind is not None", after: str = "kind is not None", between: str = "pass",
             text: tuple[int, ...] = (1, 3)) -> list:  # fmt: skip
    return _unrecorded(_read(_BY_TEXT.format(before=before, after=after, between=between), texts=(text,)))


@pytest.mark.parametrize(("before", "after"), [
    ("kind is not None", "kind is not None"), ("kind is not None", "not kind is None"), ("job is None", "job is None"),
    ("kind is not None and given", "kind is not None"), ("not (kind is None or given)", "kind is not None"),
    ("not kind is None", "kind is not None"), ("kind is not None", "(kind is not None or given)"),
])  # fmt: skip
def test_a_write_is_read_by_the_text_that_sets_the_status(before: str, after: str) -> None:
    assert _by_text(before, after) == []
    # the same write with a text of which nothing is known, alone or beside the other, as before
    assert _by_text(before, after, text=(1,)) == [(5, [8], [])]
    found = _read(_BY_TEXT.format(before=before, after=after, between="pass"), texts=((1, 3), (1,)))
    assert _unrecorded(found) == [(5, [8], [])] and len(found.writes) == 1


@pytest.mark.parametrize("asked", [
    {"after": "kind is None"}, {"after": "job is not None"}, {"before": "not kind is None", "after": "job is not None"},
    {"after": "kind"}, {"before": "kind", "after": "kind"},
    {"before": "given", "after": "given"},  # what a name holds may change with the name bound to it still
    # ``==`` runs an ``__eq__``, which may answer otherwise the second time
    {"before": "kind == 1", "after": "kind == 1"}, {"before": "kind == None", "after": "kind == None"},
    {"before": "kind is given", "after": "kind is given"},
    # another thread, or a call, may bind the module's name or store the attribute
    {"before": "FLAG is not None", "after": "FLAG is not None"},
    {"before": "job.kind is not None", "after": "job.kind is not None"},
    {"before": "kind is not None or given"}, {"before": "not (kind is not None and given)"},
    {"after": "kind is not None and given"},
    # the name bound between, or by a def inside
    {"between": "kind = None"}, {"between": "for kind in given:\n    pass"}, {"between": "if given:\n    kind = job"},
    {"between": "def g():\n    nonlocal kind\n    kind = None"},
])  # fmt: skip
def test_a_later_test_goes_as_the_text_s_only_where_it_must(asked: dict[str, str]) -> None:
    body = _BY_TEXT.format(**{"before": "kind is not None", "after": "kind is not None", "between": "pass", **asked})
    found = _unrecorded(_read(body, texts=((1, 3),)))
    assert found and found[0][1]  # a way commits it with no record


def test_the_name_of_both_tests_is_the_def_s_own() -> None:
    body = _BY_TEXT.format(before="FLAG is None", after="FLAG is None", between="pass")
    assert _unrecorded(_read("FLAG = given\n" + body, texts=((2, 4),))) == []
    assert _unrecorded(_read("global FLAG\nFLAG = given\n" + body, texts=((3, 5),))) == [(7, [10], [])]


def test_a_part_written_in_another_turn_or_in_an_else_tells_what_it_tells() -> None:
    turns = ("sql = 'UPDATE t'\nfor one in given:\n    if kind is not None:\n        sql += one\n"
             "self.cur.execute(sql + 'UPDATE')\nif kind is not None and self.cur.rowcount > 0:\n    self.record(job)\n"
             "self._commit()\n")  # fmt: skip
    assert _unrecorded(_read(turns, texts=((1, 4),))) == [(5, [8], [])]  # the loop's if may have gone either way
    each = ("for one in given:\n    if kind is None:\n        pass\n    else:\n        sql = 'UPDATE t'\n"
            "    self.cur.execute(sql + 'UPDATE')\n    if kind is not None and self.cur.rowcount > 0:\n"
            "        self.record(job)\n    self._commit()\n")  # fmt: skip
    assert _unrecorded(_read(each, texts=((5,),))) == []
    several = each.replace("        pass\n    else:\n", "        pass\n        pass\n    else:\n        given.sort()\n")
    assert _unrecorded(_read(several, texts=((7,),))) == []
    under = ("if kind is not None:\n    given.sort()\n    sql = 'UPDATE t'\nself.cur.execute(sql + 'UPDATE')\n"
             "if kind is not None and self.cur.rowcount > 0:\n    self.record(job)\nself._commit()\n")  # fmt: skip
    assert _unrecorded(_read(under, texts=((3,),))) == []


def test_a_recorder_s_call_met_by_one_text_s_way_is_asked_for_its_row() -> None:
    """The write runs a text for a kind and one for none; each has a recorder's call of its own."""
    body = ("if kind is None:\n    sql = 'UPDATE t SET a'\nelse:\n    sql = 'UPDATE t SET b'\n"
            "self.cur.execute(sql + 'UPDATE')\nif kind is None:\n    self.record(job)\nelse:\n    self.record(given)\n"
            "self._commit()\n")  # fmt: skip
    found = _read(body, texts=((2,), (4,)), rows=lambda _func, _run, _record: "another id")
    assert [one.record.span.line - 2 for one in found.row_not_shown] == [7, 9] and found.unrecorded == ()


def test_a_count_that_may_be_of_another_run_is_not_read_beside_the_known_term() -> None:
    """As where the count is tested alone (rowcounts.tests_from): one run comes to it, whichever way."""
    body = ("sql = 'UPDATE t SET m=1'\nif kind is not None:\n    sql += ',status=:s'\n"
            "if given:\n    self.cur.execute(other)\nelse:\n    self.cur.execute(sql + ' UPDATE')\n"
            "if {}self.cur.rowcount > 0:\n    self.record(job)\nself._commit()\n")  # fmt: skip
    for known in ("", "kind is not None and "):
        assert _unrecorded(_read(body.format(known), texts=((1, 3),))) == [(7, [10], [])]


@pytest.mark.parametrize("between", ["self.cur.execute(other)", "if given:\n    self.cur.execute(other)"])
def test_a_count_beside_the_known_term_is_the_write_s_own_run_s(between: str) -> None:
    body = _BY_TEXT.format(before="kind is not None", after="kind is not None", between="pass")
    after = body.replace("if kind is not None and self", between + "\nif kind is not None and self")
    assert _unrecorded(_read(body, texts=((1, 3),))) == []
    assert _unrecorded(_read(after, texts=((1, 3),)))[0][1]
