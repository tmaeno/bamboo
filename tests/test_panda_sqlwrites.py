"""The SQL Writes (panda/sqlwrites.py; M2 step 3, R760-R762): one per (run, write statement, set), with the opens that
keep writers_of fail-closed, and the co-writes view by statement and table."""

from __future__ import annotations

import ast
import dataclasses
from types import SimpleNamespace
from typing import Optional

import pytest

import bamboo.codemap.panda  # noqa: F401  -- sets the SQL dialect, as the build does
from bamboo.codemap.core import expr as E
from bamboo.codemap.core.census import ASSUMED
from bamboo.codemap.core.keys import AttributeKey, Corpus, DefKey, Module, SiteKey, Span
from bamboo.codemap.panda import movers, premises
from bamboo.codemap.panda import sqlwrites as S
from bamboo.codemap.panda import writes as W
from bamboo.codemap.panda.ddlwriters import Outside
from bamboo.codemap.panda.speccolumns import SpecColumn, SpecColumns
from bamboo.codemap.panda.sqlruns import StatementRun
from bamboo.codemap.sql import keys as K
from bamboo.codemap.sql import text as sqltext
from bamboo.codemap.sql.statement import (
    Piece,
    TextSpan,
    read_statement,
    statement_from_json,
    statement_json,
)

_M = Module(Corpus("panda", "panda-server"), "pandaserver/taskbuffer/db_proxy_mods/job_module.py")
_FUNC = DefKey(_M, "JobModule.update")
_RECORDER = DefKey(_M, "JobModule.record_job_status_change")
_HELPER = DefKey(_M, "JobModule.helper")
_JOBSPEC = DefKey(Module(Corpus("panda", "panda-server"), "pandaserver/taskbuffer/JobSpec.py"), "JobSpec")
#: The write premises of a build that found nothing against them.
_HELD = tuple(premises.Premise(key, "holds", 0) for key in W.PREMISES)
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


def test_a_set_of_an_object_s_changed_columns_is_told_from_a_loop_s() -> None:
    """R1675 4: if_changed says a run may leave the set out; changed_set, that the object's changed set names it."""
    text = (f"UPDATE ATLAS_PANDA.jobsActive4 SET {_OPEN}jobStatus=:jobStatus,lockedBy=:lockedBy{_CLOSE},prio=:prio "
            "WHERE PandaID=:id")  # fmt: skip
    read, call = _statement(text, _site(10)), Span(_M, 9, 30, 9, 70)
    at = read.text.index("jobStatus=")
    from_the_call = Piece(TextSpan(at, at + len("jobStatus=:jobStatus")), "literal", call)
    from_a_loop = Piece(TextSpan(from_the_call.at.end + 1, read.text.index(_CLOSE)), "literal", Span(_M, 8, 0, 8, 9))
    whole = Piece(TextSpan(read.text.index(",prio"), len(read.text)), "literal", call)
    statement = dataclasses.replace(read, text_spans=(from_the_call, from_a_loop, whole))
    run = StatementRun(_site(10), [statement.key], {statement.key: ()}, True, "literal")
    for known, want in ((frozenset({call}), {"jobstatus"}), (frozenset(), set())):
        writes = S.SqlWriteBuilder(_View(), {statement.key: statement}, [run], set(), sqltext.table_columns,
                                   changed_at=known).writes()  # fmt: skip
        assert {one.columns[0].column for one in writes if one.changed_set} == want  # prio is always written
        assert {one.columns[0].column for one in writes if one.if_changed} == {"jobstatus", "lockedby"}
        for one in writes:
            held = W.write_json(one)
            assert ("changed_set" in held) == one.changed_set and W.write_from_json(held) == one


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


def _columns(*tables: str) -> SpecColumns:
    """The SpecColumn records of a JobSpec whose rows *tables* hold."""
    return SpecColumns(SpecColumn(AttributeKey(_JOBSPEC, name), K.ColumnKey(K.TableKey(table), name.lower()), "row")
                       for table in tables for name in ("jobStatus", "lockedBy"))  # fmt: skip


def test_writers_of_reads_sql_writes_by_table_and_column_and_leaves_deletes_out() -> None:
    writes, _ = _build({
        10: "UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus=:jobStatus WHERE PandaID=:PandaID",
        11: "DELETE FROM ATLAS_PANDA.jobsActive4 WHERE PandaID=:PandaID",
        12: "UPDATE ATLAS_PANDA.jobsDefined4 SET lockedBy=:lockedBy WHERE PandaID=:PandaID",
    })
    columns = _columns("jobsactive4", "jobsdefined4")
    status = W.writers_of(writes, AttributeKey(_JOBSPEC, "jobStatus"), lambda c: [c], lambda c: ([c], []), _HELD,
                          columns, Outside())  # fmt: skip
    assert status.complete and [one.site.span.line for one in status.writes] == [10]  # the delete is moving_off's
    told = W.writers_of(writes, AttributeKey(_JOBSPEC, "jobStatus"), lambda c: [c], lambda c: ([c], []), _HELD, columns)
    assert not told.complete and told.opened == (W.OUTSIDE_NOT_READ,)
    blind = W.writers_of(writes, AttributeKey(_JOBSPEC, "jobStatus"), lambda c: [c], lambda c: ([c], []), _HELD)
    assert not blind.complete and W.SQL_NOT_READ in blind.opened
    holed, _ = _build({10: "UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus=:jobStatus,{}=:{} WHERE PandaID=:PandaID"})
    opened = W.writers_of(holed, AttributeKey(_JOBSPEC, "lockedBy"), lambda c: [c], lambda c: ([c], []), _HELD,
                          columns)  # fmt: skip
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


def test_a_write_whose_table_is_not_read_opens_every_class() -> None:
    # the querier's step 3 note: insertDataset's `INSERT INTO {tablename} (...)` was dropped by writers_of
    writes, _ = _build({10: "INSERT INTO {} (vuid, name) VALUES (:vuid, :name)"})
    assert [(one.role, one.table) for one in writes] == [("open", None)]
    found = W.writers_of(writes, AttributeKey(_JOBSPEC, "jobStatus"), lambda c: [c], lambda c: ([c], []), _HELD,
                         _columns("jobsactive4"))  # fmt: skip
    assert not found.complete and [one.role for one in found.writes] == ["open"]
    # a DELETE whose table is not read is no writer of A, and a DELETE on every table for moving_off (R770 3)
    (delete,), _ = _build({20: "DELETE FROM {} WHERE vuid=:vuid"})
    assert delete.table is None and W.on_tables(delete, {"jobsactive4"}) is None
    assert W.on_tables(writes[0], set()) is None
    found = W.writers_of([*writes, delete], AttributeKey(_JOBSPEC, "jobStatus"), lambda c: [c], lambda c: ([c], []),
                         _HELD, _columns("jobsactive4"))  # fmt: skip
    assert [one.kind for one in found.writes] == ["insert"]
    assert S.tableless_sites([*writes, delete]) == [f"{_M.path}:10", f"{_M.path}:20"]


# --- a table named by a parameter's default (R767 2, R768 3) ---

_DEFAULTS = """\
class Proxy:
    def insertDataset(self, dataset, tablename="ATLAS_PANDA.Datasets"):
        sql1 = f"INSERT INTO {tablename} "
        sql1 += "(vuid,name) VALUES(:vuid,:name)"
        self.cur.execute(sql1, {})

    def deleteDataset(self, vuid, tablename="ATLAS_PANDA.Datasets"):
        sql1 = f"DELETE FROM {tablename} "
        sql1 += "WHERE vuid=:vuid"
        self.cur.execute(sql1, {})

    def passedByPosition(self, dataset, tablename="ATLAS_PANDA.Datasets"):
        sql1 = f"INSERT INTO {tablename} "
        sql1 += "(vuid,name) VALUES(:vuid,:name)"
        self.cur.execute(sql1, {})

    def passedByKeyword(self, dataset, tablename="ATLAS_PANDA.Datasets"):
        sql1 = f"INSERT INTO {tablename} "
        sql1 += "(vuid,name) VALUES(:vuid,:name)"
        self.cur.execute(sql1, {})

    def boundAgain(self, dataset, tablename="ATLAS_PANDA.Datasets"):
        tablename = tablename + "_ARCH"
        sql1 = f"INSERT INTO {tablename} "
        sql1 += "(vuid,name) VALUES(:vuid,:name)"
        self.cur.execute(sql1, {})

    def notCalled(self, dataset, tablename="ATLAS_PANDA.Datasets"):
        sql1 = f"INSERT INTO {tablename} "
        sql1 += "(vuid,name) VALUES(:vuid,:name)"
        self.cur.execute(sql1, {})


def run(dataset):
    proxy = Proxy()
    proxy.insertDataset(dataset)
    Proxy.insertDataset(proxy, dataset)
    proxy.deleteDataset("v")
    proxy.passedByPosition(dataset, "ATLAS_PANDA.Datasets_ARCH")
    proxy.passedByKeyword(dataset, tablename="X")
    proxy.boundAgain(dataset)
"""


@pytest.fixture(scope="module")
def defaults(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    """The SQL Writes of _DEFAULTS' methods, on the real views; each text's pieces as the renderings make them (a
    literal's span the statement that wrote it, a hole's none: insertDataset's on the pins)."""
    from bamboo.codemap.core import calls as calls_mod
    from bamboo.codemap.core import view
    from bamboo.codemap.core.callsites import Builder
    from bamboo.codemap.core.corpus import span_of
    from bamboo.codemap.sql.statement import Piece, TextSpan
    from tests.codemap_roots import FIXTURE, fixture_roots

    root = tmp_path_factory.mktemp("defaults") / "pkg"
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(_DEFAULTS)
    module = Module(FIXTURE, "pkg/m.py")
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": root}), {}))
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    flow = view.FlowView(calls.index)
    found = {}
    with sqltext.with_schema({}):
        for func in calls.index.trees[module].body[0].body:  # type: ignore[attr-defined]
            first, rest = [one for one in func.body if isinstance(one, (ast.Assign, ast.AugAssign))][-2:]
            head = f"{first.value.values[0].value}"
            text = f"{head}{{}} {rest.value.value}"
            pieces = (Piece(TextSpan(0, len(head)), "literal", span_of(module, first)),
                      Piece(TextSpan(len(head), len(head) + 2), "hole", None),
                      Piece(TextSpan(len(head) + 2, len(head) + 3), "literal", span_of(module, first)),
                      Piece(TextSpan(len(head) + 3, len(text)), "literal", span_of(module, rest)))  # fmt: skip
            site = SiteKey(span_of(module, func.body[-1].value), "call")
            statement = read_statement(K.StatementKey(site, K.digest(text)), text, pieces, lambda column: None)
            run = StatementRun(site, [statement.key], {statement.key: ()}, True, "rendered")
            found[func.name] = S.SqlWriteBuilder(flow, {statement.key: statement}, [run], set(), sqltext.table_columns,
                                                 sites.calls_from, sites.callers_of).writes()  # fmt: skip
    return found


def _read(writes):  # type: ignore[no-untyped-def]
    return [(one.kind, one.role, getattr(one.table, "name", None), one.columns[0].column if one.columns else None,
             one.value.bind) for one in writes]  # fmt: skip


def test_a_table_from_a_parameters_default_every_call_leaves_is_read(defaults) -> None:  # type: ignore[no-untyped-def]
    assert _read(defaults["insertDataset"]) == [("insert", None, "datasets", "vuid", ":vuid"),
                                                ("insert", None, "datasets", "name", ":name")]  # fmt: skip
    assert _read(defaults["deleteDataset"]) == [("delete", None, "datasets", None, None)]
    assert S.tableless_sites([*defaults["insertDataset"], *defaults["deleteDataset"]]) == []


def test_a_passed_table_a_name_bound_again_or_no_caller_leave_it_open(defaults) -> None:  # type: ignore[no-untyped-def]
    for name in ("passedByPosition", "passedByKeyword", "boundAgain", "notCalled"):
        assert _read(defaults[name]) == [("insert", "open", None, None, None)], name


# --- the bind stand-in and its closure rule (M2 step 3b, R773 / R775) ---

_BINDS = """\
class Proxy:
    def kept(self, x):
        varMap: dict = {}
        varMap[":status"] = "done"
        if ":status" in varMap:
            tmp_log.debug(varMap.get(":status"))
        self.cur.execute(SQL, varMap)
        tmp_log.debug(str(varMap))
        varMap = {}
        varMap[":other"] = x
        self.helper(varMap)
        self.cur.execute(SQL, varMap)

    def handed(self):
        varMap = {}
        varMap[":status"] = "done"
        self.helper(varMap)
        self.cur.execute(SQL, varMap)

    def updated(self, extra):
        varMap = {}
        varMap[":status"] = "done"
        varMap.update(extra)
        self.cur.execute(SQL, varMap)

    def computed(self, k):
        varMap = {}
        varMap[":status"] = "done"
        varMap[k] = 1
        self.cur.execute(SQL, varMap)

    def spread(self, extra):
        varMap = {**extra, ":status": "done"}
        self.cur.execute(SQL, varMap)

    def parameter(self, varMap):
        varMap[":status"] = "done"
        self.cur.execute(SQL, varMap)

    def from_call(self, job):
        varMap = job.valuesMap()
        varMap[":status"] = "done"
        self.cur.execute(SQL, varMap)

    def aliased(self):
        varMap = {}
        other = varMap
        other[":status"] = "other"
        varMap[":status"] = "done"
        self.cur.execute(SQL, varMap)

    def attribute(self):
        varMap = {}
        self.vm = varMap
        varMap[":status"] = "done"
        self.cur.execute(SQL, varMap)

    def returned(self):
        varMap = {}
        varMap[":status"] = "done"
        self.cur.execute(SQL, varMap)
        return varMap

    def closure(self):
        varMap = {}
        fill = lambda: varMap.update(status="other")
        varMap[":status"] = "done"
        self.cur.execute(SQL, varMap)

    def two_reach(self, c):
        if c:
            varMap = {":status": "a"}
        else:
            varMap = {":status": "b"}
        self.cur.execute(SQL, varMap)

    def joined_get(self, c):
        varMap = {}
        varMap[":status"] = "done"
        self.cur.execute(SQL, varMap)
        if c:
            varMap = {}
            self.helper(varMap)
        tmp_log.debug(varMap.get(":status"))

    def joined_helper(self, c):
        varMap = {}
        varMap[":status"] = "done"
        self.cur.execute(SQL, varMap)
        if c:
            varMap = {}
        self.helper(varMap)

    def looped(self, items):
        varMap = {}
        varMap[":status"] = "done"
        for item in items:
            self.cur.execute(SQL, varMap)
            varMap[":other"] = item
            varMap[":STATUS"] = item

    def looped_other(self, items):
        varMap = {}
        varMap[":status"] = "done"
        for item in items:
            self.cur.execute(SQL, varMap)
            varMap[":other"] = item

    def logged(self):
        varMap = {}
        varMap[":status"] = "done"
        tmp_log.debug(varMap)
        self.cur.execute(SQL, varMap)

    def named_like_a_runner(self):
        varMap = {}
        varMap[":status"] = "done"
        self.cur.execute(SQL, varMap)
        Helper().execute(SQL, varMap)

    def looped_fresh(self, items):
        for item in items:
            varMap = {}
            varMap[":status"] = "done"
            self.cur.execute(SQL, varMap)
            varMap[":status"] = item


class Helper:
    def execute(self, sql, d):
        d[":status"] = "other"
"""


@pytest.fixture(scope="module")
def binds(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    """The real FlowView over _BINDS, and each method's first run (its DefKey, the run's SiteKey)."""
    from bamboo.codemap.core import calls as calls_mod
    from bamboo.codemap.core import view
    from bamboo.codemap.core.corpus import span_of
    from tests.codemap_roots import FIXTURE, fixture_roots

    root = tmp_path_factory.mktemp("binds") / "pkg"
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(_BINDS)
    module = Module(FIXTURE, "pkg/m.py")
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": root}), {}))
    flow = view.FlowView(calls.index)
    runs = {}
    for func in calls.index.trees[module].body[0].body:  # type: ignore[attr-defined]
        call = next(node for node in ast.walk(func)
                    if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "execute")  # fmt: skip
        runs[func.name] = (DefKey(module, f"Proxy.{func.name}"), SiteKey(span_of(module, call), "call"))
    return flow, runs


def test_a_dict_let_out_nowhere_keeps_closed_and_any_other_use_opens(binds) -> None:  # type: ignore[no-untyped-def]
    flow, runs = binds
    said = {name: S._let_out_at(flow, site, scope) for name, (scope, site) in runs.items()}
    assert said == {
        "kept": None,  # a constant-key store, `in`, get, the run, a logger; the later dict is another binding's
        "handed": "handed to helper",
        "updated": "its update",
        "computed": "a store under a computed key",
        "spread": "the binding reaching the run is no dict display",
        "parameter": "the binding reaching the run is no dict display",
        "from_call": "the binding reaching the run is no dict display",
        "aliased": "used in Assign",
        "attribute": "used in Assign",
        "returned": "used in Return",
        "closure": "used in a nested scope",
        "two_reach": "not one binding reaches the run",
        "joined_get": None,  # the branch's helper has the branch's dict; the read after the join is judged: get
        "joined_helper": "handed to helper",  # reached by the run's binding and the branch's: judged, not skipped
        "looped": None, "looped_other": None, "looped_fresh": None,  # the run's dict let out nowhere
        "logged": "handed to debug",  # a logger is no reader since R779
        "named_like_a_runner": None,  # Helper.execute fills the dict, but a callee is read by its name (the limit)
    }
    # a store of the bind's key (case ignored) after the run in a loop holding the run, not the binding (R776 2)
    carried = {name: S._let_out_at(flow, runs[name][1], runs[name][0], ":status")
               for name in ("looped", "looped_other", "looped_fresh", "kept")}  # fmt: skip
    assert carried == {"looped": "a store a loop carries to the run", "looped_other": None, "looped_fresh": None,
                       "kept": None}  # fmt: skip


def _bind_write(site: SiteKey, scope: DefKey, bind: str = ":status"):  # type: ignore[no-untyped-def]
    table = "jobsactive4"
    column = K.ColumnKey(K.TableKey(table), "status")
    value = W.WriteValue("runtime", bind=bind)
    return W.Write(site, scope, None, None, "update", value, None, None, None, False, (column,), K.TableKey(table),
                   statement=K.StatementKey(site, "0" * 32), persisted_open=())  # fmt: skip


def _set_from(site: SiteKey, func: str, names: tuple, kinds: Optional[tuple] = None, stops: tuple = (),
              text: str = ":status"):  # type: ignore[no-untyped-def]
    kinds = kinds or ("constant",) * len(names)
    sources = [SimpleNamespace(kind=kind, name=name) for name, kind in zip(names, kinds, strict=True)]
    return SimpleNamespace(value="bind", owner=f"{site.span.module.path}::{func}", statement=site.span.line,
                           table="ATLAS_PANDA.jobsActive4", column="jobsactive4.status", text=text, sources=sources,
                           stops=list(stops))  # fmt: skip


def test_bind_values_unite_typed_constants_closed_where_every_way_is_one(binds) -> None:  # type: ignore[no-untyped-def]
    flow, runs = binds
    kept, handed = runs["kept"], runs["handed"]
    writes = [_bind_write(kept[1], kept[0]), _bind_write(handed[1], handed[0])]
    froms = [_set_from(kept[1], "kept", ("1",)), _set_from(kept[1], "kept", ("'1'", "None")),
             _set_from(handed[1], "handed", ("'done'",))]  # fmt: skip
    out, counts, missed = S.with_bind_values(writes, froms, flow)
    closed, opened = (one.value.bind_values for one in out)
    assert closed == W.BindValues((E.Constant(1, "int"), E.Constant("1", "str"), E.Constant(None, "none")), True)
    assert opened == W.BindValues((E.Constant("done", "str"),), False)  # the dict is handed to a helper
    assert counts["closed"] == 1 and counts["open"] == 1 and counts["opened: handed to helper"] == 1 and missed == []
    one = W.write_json(out[0])["value"]["bind_values"]
    assert one["closed"] is True and one["by"] == "set_froms" and len(one["values"]) == 3
    assert "bind_values" not in W.write_json(writes[0])["value"]
    # what a reader is told of the build's own lists: the values out of their Constants
    said = [movers.values_of(one) for one in out]
    assert (said[0].values, said[0].closed) == ((1, "1", None), True)
    assert said[0].premises == ((movers.RUNNER_READS_ONLY, ASSUMED),)
    assert (said[1].values, said[1].closed) == (("done",), False) and said[1].may_write("done") is True


def test_a_way_not_constant_a_stop_or_no_setfrom_leaves_it_open(binds) -> None:  # type: ignore[no-untyped-def]
    flow, runs = binds
    scope, site = runs["kept"]
    write = _bind_write(site, scope)
    for froms in ([_set_from(site, "kept", ("'done'", "status"), ("constant", "parameter"))],
                  [_set_from(site, "kept", ("'done'",), stops=(SimpleNamespace(kind="no_bind"),))],
                  [_set_from(site, "kept", ("'done'", "object()"))],
                  # a container source, a literal or not: a closed bind value is a bool / str / int / float / None
                  # literal only, so an in-place change of a value object cannot falsify it (R1076; the bulk tie's
                  # census closes the containers, spec 11.3)
                  [_set_from(site, "kept", ("'done'", "[]"))],
                  [_set_from(site, "kept", ("'done'", "{}"))]):
        (out,), _, _ = S.with_bind_values([write], froms, flow)
        assert out.value.bind_values == W.BindValues((E.Constant("done", "str"),), False)
    # an exact bind only: a case-different one holds nothing, and is named among the keys no Write holds
    (out,), counts, missed = S.with_bind_values([write], [_set_from(site, "kept", ("'done'",), text=":STATUS")], flow)
    assert out.value.bind_values is None and counts["bind writes no SetFrom holds"] == 1
    assert missed == [(site.span.module.path, site.span.line, "jobsactive4", "status", ":STATUS")]
