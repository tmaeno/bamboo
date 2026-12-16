"""The SQL Writes (panda/sqlwrites.py; M2 step 3, R760-R762): one per (run, write statement, set), with the opens that
keep writers_of fail-closed, and the co-writes view by statement and table."""

from __future__ import annotations

import ast
from types import SimpleNamespace
from typing import Optional

import bamboo.codemap.panda  # noqa: F401  -- sets the SQL dialect, as the build does
from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import AttributeKey, Corpus, DefKey, Module, SiteKey, Span
from bamboo.codemap.panda import sqlwrites as S
from bamboo.codemap.panda import writes as W
from bamboo.codemap.panda.sqlruns import StatementRun
from bamboo.codemap.sql import keys as K
from bamboo.codemap.sql import text as sqltext
from bamboo.codemap.sql.statement import (
    read_statement,
    statement_from_json,
    statement_json,
)

_M = Module(Corpus("panda", "panda-server"), "pandaserver/taskbuffer/db_proxy_mods/job_module.py")
_FUNC = DefKey(_M, "JobModule.update")
_RECORDER = DefKey(_M, "JobModule.record_job_status_change")
_HELPER = DefKey(_M, "JobModule.helper")
_JOBSPEC = DefKey(Module(Corpus("panda", "panda-server"), "pandaserver/taskbuffer/JobSpec.py"), "JobSpec")
_OPEN = sqltext.REPEAT_OPEN
_CLOSE = sqltext.REPEAT_CLOSE


def _site(line: int) -> SiteKey:
    return SiteKey(Span(_M, line, 8, line, 60), "call")


class _View:
    def statement_of(self, span):  # type: ignore[no-untyped-def]
        return span

    def function_of(self, stmt):  # type: ignore[no-untyped-def]
        return _RECORDER if stmt.line >= 900 else _FUNC


def _statement(text: str, site: SiteKey):  # type: ignore[no-untyped-def]
    return read_statement(K.StatementKey(site, K.digest(text)), text, (), lambda column: None)


def _build(texts: dict[int, str], schema: Optional[dict] = None, many: tuple = (), calls=None):  # type: ignore[no-untyped-def]
    with sqltext.with_schema(schema or {}):
        statements = {}
        runs = []
        for line, text in texts.items():
            one = _statement(text, _site(line))
            statements[one.key] = one
            runs.append(StatementRun(_site(line), [one.key], {one.key: ()}, True, "literal"))
        builder = S.SqlWriteBuilder(_View(), statements, runs, {_site(line) for line in many}, sqltext.table_columns,
                                    calls)  # fmt: skip
        return builder.writes(), statements


def _one(writes, column: str):  # type: ignore[no-untyped-def]
    (found,) = [one for one in writes if one.columns and one.columns[0].column == column]
    return found


def test_an_update_writes_one_write_a_set_with_its_value_by_kind() -> None:
    writes, _ = _build({10: "UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus=:jobStatus,modificationTime=CURRENT_DATE,"
                            "stateChangeTime=CURRENT_DATE-1,lockedBy='x' WHERE PandaID=:PandaID"})  # fmt: skip
    assert len(writes) == 4 and {one.kind for one in writes} == {"update"} and all(one.co_writes == () for one in writes)
    assert _one(writes, "jobstatus").value.bind == ":jobStatus" and _one(writes, "jobstatus").value.kind == "runtime"
    assert _one(writes, "modificationtime").value.clock == "db" and _one(writes, "modificationtime").value.offset is None
    offset = _one(writes, "statechangetime").value.offset
    assert _one(writes, "statechangetime").value.clock == "db" and isinstance(offset, E.Other) and offset.text == "-1"
    literal = _one(writes, "lockedby").value
    assert literal.kind == "literal" and isinstance(literal.value, E.Constant) and literal.value.value == "x"
    assert _one(writes, "jobstatus").table == K.TableKey("jobsactive4") and _one(writes, "jobstatus").statement is not None


def test_a_set_in_a_repeated_part_is_if_changed_and_the_record_says_may() -> None:
    text = f"UPDATE ATLAS_PANDA.jobsActive4 SET {_OPEN}jobStatus=:jobStatus,lockedBy=:lockedBy{_CLOSE},modificationTime=CURRENT_DATE WHERE PandaID=:PandaID"  # noqa: E501
    writes, statements = _build({10: text})
    assert _one(writes, "jobstatus").if_changed and _one(writes, "lockedby").if_changed
    assert not _one(writes, "modificationtime").if_changed
    (statement,) = statements.values()
    out = statement_json(statement)
    assert [one.get("may", False) for one in out["sets"]] == [True, True, False]
    assert "may" not in out["sets"][2]  # additive: written only where true
    assert statement_from_json(out) == statement


def test_a_column_hole_a_set_form_not_read_and_a_merge_are_open() -> None:
    writes, _ = _build({
        10: "UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus=:jobStatus,{}=:{} WHERE PandaID=:PandaID",
        11: "UPDATE ATLAS_PANDA.TASK_ATTEMPTS SET (endtime, endstatus) = (SELECT a, b FROM x) WHERE id=:id",
        12: "MERGE INTO ATLAS_PANDA.network_matrix_kv nm USING (SELECT a FROM t) s ON (nm.a = s.a) WHEN MATCHED THEN UPDATE SET nm.b = s.b",  # noqa: E501
    })
    opens = [(one.site.span.line, one.kind, one.table.name) for one in writes if one.role == "open"]
    assert (10, "update", "jobsactive4") in opens and (11, "update", "task_attempts") in opens
    assert any(line == 12 and kind == "merge" for line, kind, _table in opens)


def test_the_empty_changed_set_writes_nothing() -> None:
    writes, _ = _build({10: "UPDATE ATLAS_PANDA.JEDI_Tasks SET WHERE jediTaskID=:jediTaskID"})
    assert writes == []


def test_an_insert_with_no_column_list_writes_each_ddl_column_or_is_open() -> None:
    text = "INSERT INTO ATLAS_PANDA.Metrics VALUES (:site, :gshare)"
    writes, _ = _build({10: text}, schema={"metrics": frozenset({"site", "gshare"})})
    assert sorted(one.columns[0].column for one in writes) == ["gshare", "site"] and not any(one.role for one in writes)
    writes, _ = _build({10: text})
    assert [one.role for one in writes] == ["open"]


def test_a_copy_a_delete_and_many() -> None:
    writes, _ = _build({
        10: "INSERT INTO ATLAS_PANDA.jobsArchived4 (PandaID, jobStatus) SELECT PandaID, jobStatus FROM ATLAS_PANDA.jobsActive4 WHERE PandaID=:p",  # noqa: E501
        11: "DELETE FROM ATLAS_PANDA.jobsActive4 WHERE PandaID=:PandaID",
        12: "INSERT INTO ATLAS_PANDA.jobsDefined4 (PandaID, jobStatus) VALUES (:PandaID, :jobStatus)",
    }, many=(12,))
    assert {one.kind for one in writes if one.site.span.line == 10} == {"copy"}
    (delete,) = [one for one in writes if one.site.span.line == 11]
    assert delete.kind == "delete" and delete.columns == () and delete.role is None
    assert all(one.many for one in writes if one.site.span.line == 12) and not any(one.many for one in writes if one.site.span.line == 10)


def test_many_sites_reads_executemany() -> None:
    call = ast.parse("cur.executemany(sql, rows)").body[0].value  # type: ignore[attr-defined]
    found = S.many_sites([(None, call, _M)], lambda module, node: Span(module, 1, 0, 1, 26))
    assert found == {SiteKey(Span(_M, 1, 0, 1, 26), "call")}


def test_records_history_reaches_a_recorder_through_a_helper() -> None:
    def call(site_line: int, *targets: DefKey):  # type: ignore[no-untyped-def]
        return SimpleNamespace(site=_site(site_line), outcomes=(SimpleNamespace(targets=tuple(SimpleNamespace(def_=t) for t in targets)),))

    graph = {_FUNC: [call(20, _HELPER), call(21)], _HELPER: [call(30, _RECORDER)], _RECORDER: []}
    writes, _ = _build({
        10: "UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus=:jobStatus WHERE PandaID=:PandaID",
        950: "INSERT INTO ATLAS_PANDA.jobs_StatusLog (PandaID, jobStatus) VALUES (:PandaID, :jobStatus)",
    }, calls=lambda scope: graph.get(scope, []))
    update = _one([one for one in writes if one.site.span.line == 10], "jobstatus")
    assert update.records_history == (_site(20),)
    graph[_HELPER] = []
    writes, _ = _build({
        10: "UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus=:jobStatus WHERE PandaID=:PandaID",
        950: "INSERT INTO ATLAS_PANDA.jobs_StatusLog (PandaID, jobStatus) VALUES (:PandaID, :jobStatus)",
    }, calls=lambda scope: graph.get(scope, []))
    assert _one([one for one in writes if one.site.span.line == 10], "jobstatus").records_history == ()  # none known


def test_writers_of_reads_sql_writes_by_table_and_column_and_leaves_deletes_out() -> None:
    writes, _ = _build({
        10: "UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus=:jobStatus WHERE PandaID=:PandaID",
        11: "DELETE FROM ATLAS_PANDA.jobsActive4 WHERE PandaID=:PandaID",
        12: "UPDATE ATLAS_PANDA.jobsDefined4 SET lockedBy=:lockedBy WHERE PandaID=:PandaID",
    })
    tables = {_JOBSPEC: ("jobsActive4", "jobsDefined4")}
    status = W.writers_of(writes, AttributeKey(_JOBSPEC, "jobStatus"), lambda c: [c], lambda c: ([c], []), [],
                          lambda c: tables.get(c, ()))  # fmt: skip
    assert status.complete and [one.site.span.line for one in status.writes] == [10]  # the delete is moving_off's
    blind = W.writers_of(writes, AttributeKey(_JOBSPEC, "jobStatus"), lambda c: [c], lambda c: ([c], []), [])
    assert not blind.complete and W.SQL_NOT_READ in blind.opened
    holed, _ = _build({10: "UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus=:jobStatus,{}=:{} WHERE PandaID=:PandaID"})
    opened = W.writers_of(holed, AttributeKey(_JOBSPEC, "lockedBy"), lambda c: [c], lambda c: ([c], []), [],
                          lambda c: tables.get(c, ()))  # fmt: skip
    assert not opened.complete and [one.role for one in opened.writes] == ["open"]


def test_the_co_writes_view_is_the_statement_on_the_same_table() -> None:
    writes, _ = _build({
        10: "UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus=:jobStatus,lockedBy=:lockedBy WHERE PandaID=:PandaID",
        11: "UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus=:jobStatus WHERE PandaID=:PandaID",
    })
    view = W.CoWrites(writes)
    status = _one([one for one in writes if one.site.span.line == 10], "jobstatus")
    assert [one.columns[0].column for one in view.of(status)] == ["lockedby"]
    alone = _one([one for one in writes if one.site.span.line == 11], "jobstatus")
    assert view.of(alone) == []


def test_a_hole_in_an_inserts_column_list_is_open() -> None:
    # R763 2: JEDI_Output_Template's `(outTempID, {})`
    writes, _ = _build({10: f"INSERT INTO ATLAS_PANDA.JEDI_Output_Template (outTempID,{_OPEN}{{}}{_CLOSE}) VALUES (:outTempID,{_OPEN}{{}}{_CLOSE})"})
    assert [one.role for one in writes if not one.columns] == ["open"]
    assert [one.columns[0].column for one in writes if one.columns] == ["outtempid"]
