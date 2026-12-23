"""What a statement is shown to have written (designs 3.15.129 / 3.15.130): on the map's real Statement and Write
records, and its rows_shown over a flow view of real code."""

from __future__ import annotations

import ast
import datetime
import textwrap
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core.corpus import read_modules
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import Module, ModuleBody, SiteKey, Span
from bamboo.codemap.core.models import KEYS_SCHEMA
from bamboo.codemap.panda import view as PV
from bamboo.codemap.panda import writes as MW
from bamboo.codemap.sql import keys as SK
from bamboo.codemap.sql.statement import Deferred, Statement, read_statement
from bamboo.querier import ownwrite as W
from bamboo.querier.pinviews import PinViews
from bamboo.querier.stays import Call, Pass, Recorded
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")
_TABLE = SK.TableKey("tasks")
_ID, _STATUS = SK.ColumnKey(_TABLE, "id"), SK.ColumnKey(_TABLE, "status")
BY_ID = "UPDATE tasks SET status=:status WHERE id=:id"


def _site(line: int) -> SiteKey:
    return SiteKey(Span(M, line, 0, line, 9), "call")


def _statement(text: str, line: int = 1) -> Statement:
    return read_statement(SK.StatementKey(_site(line), SK.digest(text)), text, (), lambda column: None)


def _write(statement: Optional[Statement], if_changed: bool = False) -> MW.Write:
    key = statement.key if statement is not None else None
    return MW.Write(key.site if key is not None else _site(99).span, ModuleBody(M), None, None, "update",
                    MW.WriteValue("runtime"), columns=(_STATUS,), table=_TABLE, statement=key,
                    if_changed=if_changed)  # fmt: skip


# --- C: it set the attribute ------------------------------------------------------------------------------------------


def _surely(*held: tuple[Statement, Optional[bool]]) -> list[int]:
    """The lines of the calls that surely set the attribute, of statements each with its Write's if_changed (None: it
    has no Write of the attribute)."""
    writes = [_write(one, changed) for one, changed in held if changed is not None]
    got = W.surely_set([*writes, _write(None)], {one.key: one for one, _changed in held}, [_STATUS])
    return sorted(site.span.line for site in got)


def test_a_call_surely_sets_the_attribute_where_every_text_it_may_run_does():
    one, other = _statement(BY_ID, 1), _statement(BY_ID + " AND status=:old", 1)
    without, next_ = _statement("UPDATE tasks SET modtime=:t WHERE id=:id", 1), _statement(BY_ID, 2)
    assert _surely((one, False)) == [1] == _surely((one, False), (other, False))
    assert _surely((one, False), (without, None), (next_, False)) == [2]  # updateTaskModTimeJEDI: a text without it
    assert _surely((one, False), (other, True), (next_, False)) == [2]  # changed columns: it may be left out
    assert _surely((one, None)) == [] == _surely((one, True))
    # a text put aside runs at another place, or none
    for later in ({"deferred": Deferred("sqls", "job")}, {"queued": "topic"}):
        assert _surely((replace(one, **later), False), (next_, False)) == [2]


def test_only_a_write_that_names_the_column_hides_what_was_before_it():
    """R1792 2: writers_of's list also holds what may write the attribute with no column named."""
    one = _statement(BY_ID)
    named, statements = _write(one), {one.key: one}
    assert W.surely_set([named], statements, [_STATUS]) == W.surely_set([replace(named, kind="insert")], statements,
                                                                      [_STATUS]) == {one.key.site}  # fmt: skip
    for other in (replace(named, columns=()), replace(named, columns=(_ID,)), replace(named, kind="merge"),
                  replace(named, kind="delete"), replace(named, role="birth"), replace(named, statement=None)):
        assert W.surely_set([other], statements, [_STATUS]) == frozenset()
    assert W.surely_set([named], statements, []) == frozenset()


# --- A: it matched a row ----------------------------------------------------------------------------------------------


def _whole(statement: Any, version: str = KEYS_SCHEMA) -> Any:
    """PinViews.whole_where, over a dump of a keys *version*."""
    pin: Any = SimpleNamespace(fragment=SimpleNamespace(keys_schema=version))
    return PinViews.whole_where(pin, statement)


def _matched(body: str, *texts: str, copied_by: Optional[SK.ColumnKey] = _ID) -> Optional[str]:
    """How, by matched() of the ``self.cur.execute(S)`` of a method with *body*, at its ``self.record()``."""
    text = "class P:\n    def f(self, rows):\n" + textwrap.indent(textwrap.dedent(body), "        ")
    view = FlowView(read_modules([(M, text.encode())]))
    at = {}
    for node in ast.walk(view.index.trees[M]):
        if isinstance(node, ast.stmt) and not hasattr(node, "body"):
            for name in ("self.cur.execute(S)", "self.record()"):
                if name in ast.unparse(node):
                    at[name] = Span(M, node.lineno, node.col_offset, node.end_lineno or 0, node.end_col_offset or 0)
    got = W.matched(view, at["self.cur.execute(S)"], at["self.record()"], [_statement(one) for one in texts],
                    copied_by=copied_by, whole=_whole)  # fmt: skip
    return None if got is None else got.how


COUNTED = "self.cur.execute(S)\nn = self.cur.rowcount\nif n > 0:\n    self.record()\n"
STRAIGHT = "self.cur.execute(S)\nself.record()\n"


def test_a_count_tested_on_every_way_shows_a_row_whatever_the_condition():
    guarded = BY_ID + " AND status=:old"
    assert _matched(COUNTED, guarded) == W.COUNTED == _matched(COUNTED, guarded, copied_by=None)
    assert _matched(COUNTED) == W.COUNTED
    assert _matched("self.cur.execute(S)\nn = self.cur.rowcount\nself.record()\n", guarded) is None
    # registerTaskInOneShot_JEDI: the test only logs
    logs = "self.cur.execute(S)\nn = self.cur.rowcount\nif n != 1:\n    log.error('no row')\nself.record()\n"
    assert _matched(logs, guarded) is None


def test_the_identity_alone_shows_a_row_where_the_recorder_copies_it():
    assert _matched(STRAIGHT, BY_ID) == W.BY_IDENTITY
    assert _matched(STRAIGHT, BY_ID, "UPDATE tasks SET status=:s,reason=:r WHERE id=:id") == W.BY_IDENTITY
    assert _matched(STRAIGHT, BY_ID, copied_by=None) is None  # the value is handed over: nothing says the row is there
    assert _matched(STRAIGHT) is None
    assert _matched(STRAIGHT, BY_ID, copied_by=SK.ColumnKey(_TABLE, "name")) is None
    assert _matched(STRAIGHT, "UPDATE {}.tasks t SET status=:s WHERE t.id=:id /* DBProxy.f */") == W.BY_IDENTITY


def test_the_copy_says_nothing_of_a_row_in_another_table():
    """R1792 1: the attribute lives in two tables.  The UPDATE of one may match no row while the recorder copies the
    other's, which a statement before it changed."""
    archive = SK.ColumnKey(SK.TableKey("tasks_archived"), "id")
    there = "UPDATE tasks_archived SET status=:status WHERE id=:id"
    assert _matched(STRAIGHT, there, copied_by=archive) == W.BY_IDENTITY
    assert _matched(STRAIGHT, there) is None and _matched(STRAIGHT, BY_ID, copied_by=archive) is None
    assert _matched(STRAIGHT, BY_ID, there) is None


@pytest.mark.parametrize("text", [
    BY_ID + " AND status=:old",
    BY_ID + " AND lockedBy IS NULL",
    BY_ID + " OR id=:other",
    BY_ID + " AND EXISTS (SELECT 1 FROM locks)",
    # what the code fills is in no node of the tree: the condition is not the whole WHERE
    BY_ID + " {}",
    BY_ID + " AND {}=:x",
    "UPDATE tasks SET status=:status WHERE {} AND id=:id",
    BY_ID + " AND rownum<2",
    "UPDATE tasks SET status=:status WHERE id IN (:id)",
    "UPDATE tasks SET status=:status WHERE id=:id+1",
    "UPDATE tasks SET status=:status WHERE NOT id=:id",
    "UPDATE tasks SET status=:status WHERE id=1",
    "UPDATE tasks SET status=:status WHERE {}",
    "UPDATE tasks SET status=:status",
    "DELETE FROM tasks WHERE id=:id",
    "INSERT INTO tasks (id,status) VALUES (:id,:status)",
])  # fmt: skip
def test_any_other_condition_may_match_no_row(text: str):
    assert _matched(STRAIGHT, text) is None
    assert _matched(STRAIGHT, BY_ID, text) is None  # one text of the call is enough


def _by_identity(*texts: Statement, whole: Any = _whole) -> Optional[W.Matched]:
    text = "class P:\n    def f(self):\n        self.cur.execute(S)\n        self.record()\n"
    view = FlowView(read_modules([(M, text.encode())]))
    first, second = (view.statement_of(Span(M, line, 8, line, 27 if line == 3 else 21)) for line in (3, 4))
    return W.matched(view, first, second, texts, copied_by=_ID, whole=whole)


def test_a_text_put_aside_is_no_run_by_the_identity():
    one = _statement(BY_ID)
    assert _by_identity(one) == W.Matched(W.BY_IDENTITY)
    assert _by_identity(replace(one, deferred=Deferred("sqls", "job"))) is None
    assert _by_identity(replace(one, queued="topic")) is None


def test_what_the_code_fills_in_the_text_is_a_premise_of_the_identity_alone():
    """Contract v0.10.12 (2): a schema's name filled in leaves the WHERE whole, on a premise that it is no more."""
    filled = _statement("UPDATE {}.tasks SET status=:s WHERE id=:id")
    stays = ((PV.FILLED_STAYS, "assumed"),)
    assert _by_identity(filled) == W.Matched(W.BY_IDENTITY, stays) == _by_identity(_statement(BY_ID), filled, filled)
    assert _by_identity(_statement(BY_ID)) == W.Matched(W.BY_IDENTITY, ())


def test_a_dump_that_does_not_say_what_its_wheres_leave_out_shows_nothing():
    """R1796 / R1798: an older dump's tree may be short of a condition and look whole."""
    assert _by_identity(_statement(BY_ID), whole=lambda one: _whole(one, "0.45.34")) is None
    # and a tree the map does not call whole is not, whatever its one leaf reads as
    assert _whole(_statement(BY_ID)) == () and _whole(_statement(BY_ID + " {}")) is None
    assert _by_identity(_statement(BY_ID), whole=lambda _one: None) is None


def test_the_tree_must_hold_one_comparison_and_nothing_beside_it():
    """The map's answer is asked last: that nothing is left out is not that one term is all there is."""
    one = _statement(BY_ID)
    leaf = one.where
    while leaf.items:
        leaf = leaf.items[0]

    def picked(where: Any) -> Any:
        return W.picked_by(replace(one, where=where), lambda _one: ())

    assert picked(one.where) == W.Picked(_ID, ":id", ()) == picked(leaf)
    beside = replace(leaf, column=_STATUS)
    assert picked(replace(one.where, items=(leaf, beside))) is None is picked(replace(one.where, items=(beside, leaf)))
    assert picked(replace(leaf, node="other")) is None is picked(replace(leaf, op="<"))
    assert picked(replace(leaf, column=None)) is None is picked(replace(leaf, values=()))
    # the column it picks by is told, not judged: matched() compares it with the recorder's
    assert picked(beside) == W.Picked(_STATUS, ":id", ())


@pytest.mark.parametrize(("where", "bind"), [
    ("id=:id", ":id"),
    ("status=:old AND id=:id", ":id"),
    ("id=:id AND (status=:a OR status=:b)", ":id"),
    ("id=:id AND lockedBy IS NULL AND modified<:at", ":id"),
    ("id=:id OR status=:old", None),  # a row of another id may change
    ("(id=:id OR id=:other) AND status=:old", None),
    ("status=:old", None),
    ("id<=:id", None),
    ("id=7", None),  # by no bind
    ("id=:id AND id=:other", None),  # which one it is does not matter: not two
    ("id=:id {}", None),  # what the code fills in may begin with an OR
])
def test_every_row_a_statement_changes_has_the_one_bind_where_the_where_asks_it_of_each(
        where: str, bind: Optional[str]) -> None:  # fmt: skip
    """3.15.139: unlike the identity alone, it may ask more of the row."""
    got = W.takes_by(_statement("UPDATE tasks SET status=:s WHERE " + where), {_ID}, _whole)
    assert got == (None if bind is None else W.Picked(_ID, bind, ()))


def test_what_a_statement_takes_its_rows_by_rests_on_its_where_being_whole() -> None:
    filled = _statement("UPDATE {}.tasks SET status=:s WHERE id=:id AND status=:old")
    got = W.takes_by(filled, {_ID}, _whole)
    assert got == W.Picked(_ID, ":id", ((PV.FILLED_STAYS, "assumed"),))
    assert W.takes_by(_statement(BY_ID), {_STATUS}, _whole) is None  # not the asked row's identity


# --- locks: what is not read yet --------------------------------------------------------------------------------------


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="nothing compares the row a statement took with the row "
                                                             "the call records (design 3.15.129 B)")
def test_a_statement_that_wrote_another_row_is_not_named():
    """The def updates one row and records another: what the call recorded was written elsewhere."""
    body = "self.cur.execute(S)\nif self.cur.rowcount > 0:\n    self.record()\n"  # S by rows[0], record(rows[1])
    seen = Pass("a pass", datetime.datetime(2026, 12, 1), None)
    assert Recorded((Call("the recorder's call", ("S",), (seen,), (), _matched(body, BY_ID)),), True).one is None


@pytest.mark.xfail(strict=True, raises=AttributeError, reason="the map has no view for it yet (design 3.15.130 C 2, "
                                                             "the auditor's R1791)")
def test_a_print_of_the_very_text_a_run_executes_says_what_it_set():
    """updateTask_JEDI prints its UPDATE just before running it, so the pass's own line shows whether status was in its
    SET list.  When this turns: tie the line to the pass, and read its SET list by the map's statement reading."""
    assert callable(PV.prints_text_of)


@pytest.mark.xfail(strict=True, raises=AttributeError, reason="a Statement does not say whether an INSERT puts in one "
                                                             "row or raises (design 3.15.130, way 2 of A)")
def test_an_insert_of_one_row_matched():
    assert callable(PV.puts_one_row)
