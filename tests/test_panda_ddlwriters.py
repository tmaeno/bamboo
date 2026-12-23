"""What writes the rows besides the corpus's own SQL (panda/ddlwriters.py; design_dbwriters d2, R1666 - R1670)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.census import ASSUMED
from bamboo.codemap.core.classes import SUBCLASSES_IN_CORPUS
from bamboo.codemap.core.keys import AttributeKey, DefKey, Module, SiteKey, Span
from bamboo.codemap.core.models import KEYS_SCHEMA, TableRecord
from bamboo.codemap.panda import archive, life, view
from bamboo.codemap.panda import ddlwriters as D
from bamboo.codemap.panda import histories as H
from bamboo.codemap.panda import movers as MV
from bamboo.codemap.panda import premises as P
from bamboo.codemap.panda import writes as W
from bamboo.codemap.panda.speccolumns import KEY, ROW, SIDE, SpecColumn, SpecColumns
from bamboo.codemap.sql.keys import ColumnKey, StatementKey, TableKey
from tests.codemap_roots import FIXTURE

_FACTS: dict[str, Any] = json.loads(D.FACTS_PATH.read_text())
_M = Module(FIXTURE, "pkg/m.py")
_OWNER, _SITE = DefKey(_M, "Spec"), SiteKey(Span(_M, 1, 0, 1, 9), "call")
_NOW = datetime(2026, 12, 22, 7, 0)


def _window(table: str) -> D.Window:
    (one,) = D.windows_of(_FACTS, [table])
    return one


# --- the facts ---


def test_the_facts_name_every_window_and_whether_a_class_keeps_its_rows() -> None:
    held = {one["table"].rsplit(".", 1)[-1]: one["rows_of"] for one in (*_FACTS["windows"], *_FACTS["other_drops"])}
    assert held == {
        "DATASETS": "DatasetSpec", "HARVESTER_WORKERS": "WorkerSpec", "HARVESTER_METRICS": "HarvesterMetricsSpec",
        "JOBS_STATUSLOG": "history of JobSpec", "TASKS_STATUSLOG": "history of JediTaskSpec", "TASK_ATTEMPTS": None,
        "TASKS_COMMANDLOG": None,
        "HARVESTER_DIALOGS": None, "PANDALOG": None, "PILOT_ATTRIBUTES": None, "JEDI_EVENTS": None,
    }  # fmt: skip
    cited = json.dumps(_FACTS)
    assert all(name in cited for name in _FACTS["files"]) and _FACTS["files"] == archive.facts()["files"]


def test_the_facts_are_held_to_the_schema_s_bytes(tmp_path: Path) -> None:
    schema, facts = tmp_path / "schema", tmp_path / "facts.json"
    schema.mkdir()
    facts.write_text(json.dumps({**_FACTS, "files": {"a.sql": hashlib.sha256(b"x").hexdigest()}}))
    assert D.check(None, facts) is None and D.check(schema, facts) is None  # another experiment's schema: no facts
    (schema / "a.sql").write_bytes(b"x")
    stamp = D.check(schema, facts)
    assert stamp is not None and stamp["premise"] == D.ROWS_WRITTEN_BY_CORPUS and len(stamp["windows"]) == 10
    (schema / "a.sql").write_bytes(b"X")
    with pytest.raises(archive.ArchiveFactsError, match="ddl writer facts were read off another DDL"):
        D.check(schema, facts)


# --- a window ---


def test_a_window_bounds_a_drop_from_below_only() -> None:
    window = _window("ATLAS_PANDA.datasets")
    assert (window.table, window.date_column, window.days_at_least) == ("datasets", "modificationdate", 93)
    bound = timedelta(days=93) - D.CLOCK_MARGIN  # SYSDATE may run ahead of the UTC the columns are kept in
    assert window.may_have_dropped(_NOW - bound + timedelta(seconds=1), _NOW) is False
    assert window.may_have_dropped(_NOW - bound, _NOW) is None
    for days in (93, 94, 400, 4000):  # an old row may still be there: never True
        assert window.may_have_dropped(_NOW - timedelta(days=days), _NOW) is None


def test_every_window_names_what_its_answer_rests_on() -> None:
    windows = D.windows_of(_FACTS, [one["table"] for one in _FACTS["windows"]])
    assert len(windows) == 10 and [one.table for one in windows] == sorted(one.table for one in windows)
    assert all(one.premises == ((D.ROWS_WRITTEN_BY_CORPUS, ASSUMED),) for one in windows)
    assert D.windows_of(None, ["datasets"]) == () and D.windows_of(_FACTS, ["jedi_tasks", "jedi_events"]) == ()


# --- the tables written from outside ---


def _columns(*tables: tuple[str, str]) -> SpecColumns:
    attribute = AttributeKey(_OWNER, "a")
    return SpecColumns([SpecColumn(attribute, ColumnKey(TableKey(name), "a"), role) for name, role in tables])


def _insert(table: Optional[str], kind: str = "insert") -> Any:
    return SimpleNamespace(statement="s", kind=kind, table=TableKey(table) if table is not None else None)


def _statement(*tables: str) -> Any:
    return SimpleNamespace(tables=[SimpleNamespace(table=TableKey(one)) for one in tables])


_ARCHIVED = {"tables": [{"target": "ARCH.Kept"}]}
#: The write premises of a build that found nothing against them.
_HELD = tuple(P.Premise(key, "holds", 0) for key in W.PREMISES)


def _table(name: str, *schemas: str) -> Any:
    return SimpleNamespace(name=name, schema_names=list(schemas))


_TABLES = [_table(one, "P") for one in ("jobs", "shares", "side", "notes", "jobsarchived")]


def _outside(*tables: str) -> D.Outside:
    return D.Outside(frozenset(tables))


def test_a_table_is_written_from_outside_where_the_corpus_reads_it_and_nothing_known_makes_its_rows() -> None:
    columns, read = _columns(("shares", ROW), ("jobs", ROW), ("side", KEY)), [_statement("shares", "jobs", "side", "x")]
    both = _outside("shares", "jobs")
    assert D.written_outside([_insert("jobs")], read, columns, _ARCHIVED, _TABLES) == _outside("shares")
    assert D.written_outside([_insert("jobs"), _insert("shares")], read, columns, _ARCHIVED, _TABLES) == _outside()
    for kind in ("copy", "merge"):
        assert D.written_outside([_insert("shares", kind)], read, columns, _ARCHIVED, _TABLES) == _outside("jobs")
    for kind in ("update", "delete"):  # it changes a row some other client made
        assert D.written_outside([_insert("shares", kind)], read, columns, _ARCHIVED, _TABLES) == both
    assert D.written_outside([_insert(None)], read, columns, _ARCHIVED, _TABLES) == both  # not read: none
    assert D.written_outside([], read, columns, {"tables": [{"target": "ARCH.Jobs"}]}, _TABLES) == _outside("shares")
    # JOBSWAITING4: nothing names it
    assert D.written_outside([], [_statement("x")], columns, _ARCHIVED, _TABLES) == _outside()
    beside, use = _columns(("jobs", ROW), ("notes", SIDE)), [_statement("notes")]  # it keeps an attribute's value too
    assert D.written_outside([_insert("jobs")], use, beside, _ARCHIVED, _TABLES) == _outside("notes")
    assert D.written_outside([_insert("jobs"), _insert("notes")], use, beside, _ARCHIVED, _TABLES) == _outside()


def test_a_table_the_corpus_writes_and_the_ddl_does_not_create_is_named() -> None:
    """TASKS_COMMANDLOG on pin j: its record says no schema, and which class's rows it keeps is not known."""
    columns, writes = _columns(("jobs", ROW)), [_insert("jobs"), _insert("commandlog", "update"), _insert(None)]
    for records in (_TABLES, [*_TABLES, _table("commandlog")]):
        got = D.written_outside(writes, [], columns, _ARCHIVED, records)
        assert got == D.Outside(undeclared=frozenset({"commandlog"}))
    assert D.written_outside(writes, [], columns, _ARCHIVED, [*_TABLES, _table("CommandLog", "P")]) == D.Outside()
    assert D.written_outside(writes, [], columns, _ARCHIVED, []).undeclared == {"jobs", "commandlog"}  # none is known
    assert D.written_outside(writes, [], columns, None, _TABLES).undeclared == {"commandlog"}


def test_without_the_archive_facts_it_is_not_known_who_makes_a_table_s_rows() -> None:
    """jobsArchived: a dump with no archive facts must not say that some other client writes it (R1673 1)."""
    columns, read = _columns(("jobsarchived", ROW), ("jobs", ROW)), [_statement("jobsarchived", "jobs")]
    absent: tuple[Optional[dict[str, Any]], ...] = (None, {})
    for archived in absent:
        got = D.written_outside([_insert("jobs")], read, columns, archived, _TABLES)
        assert got == D.Outside(unknown=frozenset({"jobsarchived"}))
    answer = _answer(D.Outside(unknown=frozenset({"jobs"})))
    assert answer.written_outside == () and answer.statements_open == (W.OUTSIDE_UNKNOWN,) and not answer.complete


def _answer(outside: Optional[D.Outside], *more: W.Write, unresolved: bool = False) -> W.Writers:
    below = [_OWNER], [_OWNER] if unresolved else []
    return W.writers_of(more, AttributeKey(_OWNER, "a"), lambda one: [one], lambda one: below, _HELD,
                        _columns(("jobs", ROW)), outside)  # fmt: skip


def test_the_statement_list_says_by_itself_whether_it_is_whole() -> None:
    whole = _answer(_outside())
    assert whole.complete and whole.statements_complete and whole.written_outside == ()
    assert whole.assumed[-1] == (D.ROWS_WRITTEN_BY_CORPUS, ASSUMED)
    store = W.Write(_SITE, _OWNER, None, "a", "assign", W.WriteValue("runtime"))
    held = _answer(_outside(), store)  # a store on an object of no known class: it reaches the row by a statement
    assert not held.complete and held.statements_complete
    sql = W.Write(_SITE, _OWNER, None, None, "update", W.WriteValue("runtime"), statement=StatementKey(_SITE, "0" * 32))
    assert _answer(_outside(), sql).statements_open == (W.OPEN_SQL_WRITE,)
    assert _answer(_outside(), unresolved=True).statements_open == (W.UNRESOLVED_CLASS,)
    assert _answer(None).statements_open == (W.OUTSIDE_UNKNOWN,) and not _answer(None).complete
    outside = _answer(_outside("jobs", "other"), sql, unresolved=True)
    assert outside.written_outside == ("jobs",) and not outside.complete
    assert outside.statements_open == (W.WRITTEN_OUTSIDE, W.OPEN_SQL_WRITE, W.UNRESOLVED_CLASS)
    blind = W.writers_of((sql,), AttributeKey(_OWNER, "a"), lambda one: [one])
    assert set(blind.statements_open) == {W.SQL_UNREAD, W.UNRESOLVED_CLASS, W.NO_WALKED_PAST_SQL}
    assert set(W.STATEMENT_CAUSES) == {W.WRITTEN_OUTSIDE, W.OUTSIDE_UNKNOWN, W.SQL_UNREAD, W.OPEN_SQL_WRITE,
                                       W.UNRESOLVED_CLASS, W.NO_WALKED_PAST_SQL}  # fmt: skip


def test_the_causes_of_an_open_answer_are_one_list_and_empty_exactly_where_it_is_complete() -> None:
    """R1694 4: which statement wrote the row reads statements_open, where its value came from values_open."""
    sql = W.Write(_SITE, _OWNER, None, None, "update", W.WriteValue("runtime"), statement=StatementKey(_SITE, "0" * 32))
    name = W.Write(_SITE, _OWNER, None, "a", "assign", W.WriteValue("runtime"))
    computed = W.Write(_SITE, _OWNER, None, None, "setattr", W.WriteValue("runtime"), role="open")
    hit = P.Hit("p.py", 3, "assign", "why", "any", "a")
    broken = [P.Premise(key, "fails", 1, (hit,)) for key in reversed(W.PREMISES)]
    cases = [
        (_answer(_outside()), ()), (_answer(_outside(), name), (W.OPEN_STORE,)),
        (_answer(_outside(), computed), (W.OPEN_STORE,)), (_answer(_outside(), sql), (W.OPEN_SQL_WRITE,)),
        (_answer(None, name, sql), (W.OUTSIDE_UNKNOWN, W.OPEN_SQL_WRITE, W.OPEN_STORE)),
        (_answer(_outside("jobs"), name, unresolved=True), (W.WRITTEN_OUTSIDE, W.UNRESOLVED_CLASS, W.OPEN_STORE)),
        (W.writers_of((name,), AttributeKey(_OWNER, "a"), lambda one: [one], lambda one: ([one], []), broken,
                      _columns(("jobs", ROW)), _outside()),
         (W.NO_WALKED_PAST_SQL, W.OPEN_STORE, *(key for key in W.PREMISES if key != W.NO_WALKED_PAST_SQL))),
        (W.writers_of((), AttributeKey(_OWNER, "a"), lambda one: [one], lambda one: ([one], []), None,
                      _columns(("jobs", ROW)), _outside()),
         (W.NO_WALKED_PAST_SQL, *(key for key in W.PREMISES if key != W.NO_WALKED_PAST_SQL))),  # none was checked
    ]  # fmt: skip
    for answer, causes in cases:
        assert answer.values_open == causes and answer.complete == (not causes)
        assert answer.statements_open == tuple(one for one in causes if one in W.STATEMENT_CAUSES)
        moved = MV.moving_off(answer, (), AttributeKey(_OWNER, "a"), "x", {})
        assert moved.values_open == causes and moved.complete == answer.complete
    delete = dataclasses.replace(sql, kind="delete")
    unread = MV.moving_off(cases[1][0], (delete,), AttributeKey(_OWNER, "a"), "x", {})
    assert unread.values_open == (W.OPEN_SQL_WRITE, W.OPEN_STORE) and not unread.complete


def test_a_claim_of_which_statement_wrote_the_row_rests_on_no_store() -> None:
    other = AttributeKey(DefKey(_M, "Other"), "a")
    left_out = W.Write(_SITE, _OWNER, other, None, "assign", W.WriteValue("runtime"))
    answer = _answer(_outside(), left_out)
    kept = ((SUBCLASSES_IN_CORPUS, ASSUMED), (D.ROWS_WRITTEN_BY_CORPUS, ASSUMED))
    assert [key for key, _verdict in answer.assumed] == [SUBCLASSES_IN_CORPUS, *W.STORE_KEYS, D.ROWS_WRITTEN_BY_CORPUS]
    assert answer.statements_assumed == kept
    sent = W.BindValues((E.Constant("x", "str"),), True)
    drop = W.Write(_SITE, _OWNER, None, None, "update", W.WriteValue("runtime", bind=":a", bind_values=sent),
                   columns=(ColumnKey(TableKey("jobs"), "a"),), table=TableKey("jobs"),
                   statement=StatementKey(_SITE, "0" * 32))  # fmt: skip
    moved = MV.moving_off(_answer(_outside(), left_out, drop), (), AttributeKey(_OWNER, "a"), "x", {})
    assert moved.dropped == (drop,) and moved.statements_assumed == (*kept, (MV.RUNNER_READS_ONLY, ASSUMED))


# --- the readers of a window ---


def test_moving_off_names_the_windows_of_its_tables_apart_from_its_movers() -> None:
    writers = W.Writers((), True, (), tables=frozenset({"datasets", "jobs"}))
    got = MV.moving_off(writers, (), AttributeKey(_OWNER, "a"), "x", {}, None, _FACTS)
    assert got.movers == () and got.complete and got.windows == (_window("datasets"),)
    assert MV.moving_off(writers, (), AttributeKey(_OWNER, "a"), "x", {}).windows is None  # not read, never "none"
    delete = W.Write(_SITE, _OWNER, None, None, "delete", W.WriteValue("runtime"),
                     statement=StatementKey(_SITE, "0" * 32))  # fmt: skip
    unread = MV.moving_off(writers, (delete,), AttributeKey(_OWNER, "a"), "x", {})  # it may take the row away
    assert got.statements_complete and unread.statements_open == (W.OPEN_SQL_WRITE,) and not unread.complete
    other = W.Writers((), True, (), tables=frozenset({"jobs"}))
    assert MV.moving_off(other, (), AttributeKey(_OWNER, "a"), "x", {}, None, _FACTS).windows == ()


def test_life_of_and_the_histories_name_the_windows_of_their_tables() -> None:
    held: dict[str, Any] = {**dict.fromkeys(("writes", "moves", "move_strays", "transactions"), ()),
                            "keys_schema": KEYS_SCHEMA, "tables": [TableRecord(name="datasets", rows_of="DatasetSpec")]}
    answer = life.life_of(SimpleNamespace(**held, ddl_writers=_FACTS), "DatasetSpec")
    assert answer.windows == (_window("datasets"),) and answer.deletions == ()
    assert life.life_of(SimpleNamespace(**held), "DatasetSpec").windows is None
    clock = H.Clock(ColumnKey(TableKey("jobs_statuslog"), "modiftime_extended"), None, None, "db")
    record = H.HistoryOf(AttributeKey(_OWNER, "a"), TableKey("jobs_statuslog"),
                         ColumnKey(TableKey("jobs_statuslog"), "a"), (), clock, None, ())  # fmt: skip
    read = H.Histories([record], _FACTS)
    assert read.windows_read and read.window_of(record) == _window("jobs_statuslog")
    blind = H.Histories([record])
    assert blind.window_of(record) is None and not blind.windows_read


def test_a_build_refuses_a_spec_column_a_trigger_sets() -> None:
    """R1718 1: no Write shows the trigger, so the attribute's writers would be called complete without it."""
    columns = SpecColumns([SpecColumn(AttributeKey(_OWNER, "a"), ColumnKey(TableKey("jedi_tasks"), "amiflag"), ROW)])
    assert D.triggered(_FACTS, columns) == ["jedi_tasks.amiflag"] and D.triggered(_FACTS, _columns(("jobs", ROW))) == []
    with pytest.raises(D.TriggeredColumns, match="jedi_tasks.amiflag"):
        D.refuse_triggered(_FACTS, columns)
    D.refuse_triggered(_FACTS, _columns(("jobs", ROW)))
    D.refuse_triggered(None, columns)  # no DDL read: no trigger known, and every window answer says not read
    off = {"triggers": [{**one, "enabled": False} for one in _FACTS["triggers"]]}
    D.refuse_triggered(off, columns)


def test_the_history_rows_key_is_published_with_its_text_as_approved() -> None:
    """The text approved on 2026-12-23, word for word, its words one space apart."""
    text = D.PREMISE_TEXTS[view.HISTORY_ROWS_WRITTEN_BY_CORPUS]
    assert view.HISTORY_ROWS_WRITTEN_BY_CORPUS == "history-rows-written-by-corpus"
    said = hashlib.sha256(text.encode()).hexdigest()
    assert said == "80521939cf6a19590efae8b01f27f4b050198677c6bcbccaa3bf3f7dfd467e25"
