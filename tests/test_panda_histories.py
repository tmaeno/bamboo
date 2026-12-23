"""The tables keeping an attribute's past values (spec 1.4 HistoryOf; panda/histories.py; M3 row 1, plan_row1 d2, the
auditor's R1617 - R1627, the querier's fd35810d): found by their writes, with how each value was come by, the finest
clock apart from the partition's, and the premise on the status columns alone."""

from __future__ import annotations

import ast
import hashlib
import json
from types import SimpleNamespace
from typing import Any, Optional

import pytest

import bamboo.codemap.panda  # noqa: F401  -- sets the SQL dialect, as the build does
from bamboo.codemap.core import pathcond
from bamboo.codemap.core.keys import (
    AttributeKey,
    Corpus,
    DefKey,
    KeyFormError,
    Module,
    SiteKey,
    Span,
    to_json,
)
from bamboo.codemap.core.models import KEYS_SCHEMA, EndWay, ThroughEnd
from bamboo.codemap.panda import ddl, view
from bamboo.codemap.panda import histories as H
from bamboo.codemap.panda.speccolumns import KEY, ROW, SpecColumn, SpecColumns
from bamboo.codemap.sql.keys import ColumnKey, TableKey

_M = Module(Corpus("panda", "panda-server"), "mod.py")
_JOB, _TASK = DefKey(_M, "JobSpec"), DefKey(_M, "JediTaskSpec")
_RECORDERS = '''\
class M:
    def record_job(self, pandaID, jobStatus, jobInfo: "JobSpec | None" = None, infoMap={}):
        varMap = {}
        varMap[":PandaID"] = pandaID
        varMap[":jobStatus"] = jobStatus
        varMap[":host"] = self.host
        if jobInfo is not None:
            varMap[":cloud"] = jobInfo.cloud
        else:
            varMap[":cloud"] = infoMap["cloud"]
        for key in varMap:
            if varMap[key] == "NULL":
                varMap[key] = None
        self.cur.execute(sql, varMap)

    def by_spec(self, job):
        self.record_job(job.PandaID, job.jobStatus, jobInfo=job)

    def by_dict(self, row):
        self.record_job(row[0], "failed", infoMap={"cloud": row[1]})
'''
_COLUMNS = SpecColumns([
    *(SpecColumn(AttributeKey(_JOB, name), ColumnKey(TableKey("jobsactive4"), name.lower()), ROW)
      for name in ("PandaID", "jobStatus", "cloud", "host", "modificationTime")),
    SpecColumn(AttributeKey(_JOB, "PandaID"), ColumnKey(TableKey("metatable"), "pandaid"), KEY),
    *(SpecColumn(AttributeKey(_TASK, name), ColumnKey(TableKey("jedi_tasks"), name.lower()), ROW)
      for name in ("jediTaskID", "status", "attemptNr", "errorDialog")),
])  # fmt: skip
_TABLES = [SimpleNamespace(name="jobsactive4", schema_names=["S"], rows_of="JobSpec", identity=["pandaid"]),
           SimpleNamespace(name="jedi_tasks", schema_names=["S"], rows_of="JediTaskSpec", identity=["jeditaskid"]),
           *(SimpleNamespace(name=one, schema_names=["S"], rows_of="", identity=[])
             for one in ("jobs_statuslog", "tasks_statuslog", "Shares")),
           SimpleNamespace(name="commandlog", schema_names=[], rows_of="", identity=[])]  # fmt: skip
_TYPES = {"jobs_statuslog": {"modificationtime": "DATE", "modiftime_extended": "TIMESTAMP (6)"},
          "tasks_statuslog": {"modificationtime": "TIMESTAMP (6)"}}  # fmt: skip
_SOLID = {"jobs_statuslog": frozenset({"pandaid", "modificationtime"}),
          "tasks_statuslog": frozenset({"modificationtime"})}  # fmt: skip
_PARTS = dict.fromkeys(_TYPES, ("range", ("modificationtime",)))


def _scope(qualname: str) -> dict[str, Any]:
    return {"module": {"path": "mod.py"}, "qualname": qualname, "ordinal": 0}


def _write(table: str, column: str, value: dict[str, Any], line: int = 14, kind: str = "insert",
           scope: str = "M.record_job", text: str = "t") -> dict[str, Any]:  # fmt: skip
    return {"site": {"line": line}, "scope": _scope(scope), "kind": kind, "table": {"name": table}, "value": value,
            "columns": [{"table": {"name": table}, "column": column}],
            "statement": {"site": {}, "text": text}}  # fmt: skip


def _jobs(**more: Any) -> list[dict[str, Any]]:
    values: dict[str, dict[str, Any]] = {
        "pandaid": {"bind": ":PandaID"}, "jobstatus": {"bind": ":jobStatus"}, "cloud": {"bind": ":cloud"},
        "host": {"bind": ":host"}, "modificationtime": {"clock": "db"}, "modiftime_extended": {"clock": "db"}, **more,
    }  # fmt: skip
    return [_write("jobs_statuslog", name, value) for name, value in values.items() if value]


def _status_writes(*scopes: str) -> list[dict[str, Any]]:
    return [_write("jobsactive4", "jobstatus", {"bind": ":s"}, 30 + at, "update", scope)
            for at, scope in enumerate(scopes)]  # fmt: skip


def _tasks(status: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
    values: dict[str, dict[str, Any]] = {
              "jeditaskid": {"value": {"text": "jediTaskID"}}, "modificationtime": {"clock": "db"},
              "status": status or {"value": {"text": "status"}}, "attemptnr": {"value": {"text": "attemptNr"}},
              "errordialog": {"value": {"text": "SUBSTR(errorDialog,0,255)"}}}  # fmt: skip
    return [_write("tasks_statuslog", name, value, 50, "copy", "M.record_task", "c") for name, value in values.items()]


def _on(write: dict[str, Any], line: int, table: str, column: str) -> dict[str, Any]:
    """*write* at another line, on another table, of one column or of none that is read."""
    return {**write, "site": to_json(SiteKey(Span(_M, line, 0, line, 1), "call")), "table": {"name": table},
            "columns": [{"table": {"name": table}, "column": column}] if column else []}  # fmt: skip


def _build(writes: list[dict[str, Any]], source: str | ast.Module = _RECORDERS, known: bool = True, own: bool = False,
           types: Any = None,
           sources: tuple[str, ...] = ("tasks_statuslog", "jedi_tasks"),
           below: Any = None, one_row: Any = lambda _write: False,
           rows: Any = lambda _cls: lambda *_: "") -> dict[str, H.HistoryOf]:  # fmt: skip
    tree = ast.parse(source) if isinstance(source, str) else source
    functions = {f"M.{one.name}": one for one in tree.body[0].body}  # type: ignore[attr-defined]

    def callers(_path: str, qualname: str, _ordinal: int) -> Optional[list[H.Caller]]:
        name = qualname.rsplit(".", 1)[-1]
        found = []
        for held, func in functions.items():
            for call in ast.walk(func):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == name:
                    at = Span(_M, call.lineno, call.col_offset, call.end_lineno or 0, call.end_col_offset or 0)
                    found.append(H.Caller(SiteKey(at, "call"), ("mod.py", held), call, DefKey(_M, held)))
        return found if known else None

    ctx = H.Context(lambda _p, q, _o: functions.get(q), callers, _TYPES if types is None else types, _SOLID, _PARTS,
                    lambda _p, _q, _o: own, below, one_row, rows)  # fmt: skip
    found = H.build(writes, _TABLES, _COLUMNS, {"c": frozenset(sources), "t": frozenset({"jobs_statuslog"})}, ctx)
    return {f"{one.table.name}.{one.value.column}": one for one in found}


_CALLERS = ("M.by_spec", "M.by_dict")


def test_a_jobs_history_says_how_each_value_was_come_by() -> None:
    found = _build([*_jobs(), *_status_writes(*_CALLERS)])
    # the host column is the recorder's own host, not the job's attribute of that name: no record
    assert sorted(found) == ["jobs_statuslog.cloud", "jobs_statuslog.jobstatus"]
    status, cloud = found["jobs_statuslog.jobstatus"], found["jobs_statuslog.cloud"]
    assert status.attribute == AttributeKey(_JOB, "jobStatus") and status.derivations == (H.Derivation(H.PARAMETER),)
    assert [one.kind for one in cloud.derivations] == [H.SPEC_OBJECT, H.HANDED_DICT]
    assert [at.span.line for at in cloud.derivations[1].open_at] == [20]  # the one call handing a dict
    assert [one.column for one in status.row_key] == ["pandaid"]


def test_time_is_the_finest_clock_and_the_partition_s_is_apart() -> None:
    status = _build([*_jobs(), *_status_writes(*_CALLERS)])["jobs_statuslog.jobstatus"]
    assert (status.time.column.column, status.time.type, status.time.nullable) == (
        "modiftime_extended", "TIMESTAMP (6)", True)  # fmt: skip
    assert status.partition_time is not None
    assert (status.partition_time.column.column, status.partition_time.type, status.partition_time.nullable) == (
        "modificationtime", "DATE", False)  # fmt: skip
    task = _build(_tasks())["tasks_statuslog.status"]
    assert task.time == task.partition_time and task.time.clock == "db" and task.time.nullable is False
    # two clocks the DDL does not order: no time to name, so no record
    with pytest.raises(H.HistoryNotFound):
        _build([*_jobs(), *_status_writes(*_CALLERS)], types={})


def test_followed_is_the_premise_s_key_on_the_status_columns_alone() -> None:
    found = {**_build([*_jobs(), *_status_writes(*_CALLERS)]), **_build(_tasks())}
    assert {name: one.followed for name, one in found.items()} == {
        "jobs_statuslog.jobstatus": H.STATUS_LOG_RECORDS_COMMITS, "jobs_statuslog.cloud": None,
        "tasks_statuslog.status": H.STATUS_LOG_RECORDS_COMMITS, "tasks_statuslog.attemptnr": None,
    }  # fmt: skip
    # its text is an answer given word for word (2026-12-23)
    text = H.PREMISE_TEXTS[H.STATUS_LOG_RECORDS_COMMITS]
    assert hashlib.sha256(text.encode()).hexdigest() == (
        "4fd0489f3dd3d52450dbb5c68e06f45e1645f94dc6de40d4a4f475069984e361")
    # a recorder committing for itself is outside the premise (panda-server before b142dc89)
    assert _build([*_jobs(), *_status_writes(*_CALLERS)], own=True)["jobs_statuslog.jobstatus"].followed is None


_WRITER = _RECORDERS + '''
    def moves(self, job):
        self.cur.execute("INSERT INTO jobsActive4", job)
        self.loads()
        self.record_job(job.PandaID, job.jobStatus, jobInfo=job)
        self.cur.execute("UPDATE jobsActive4 SET", job)
        self.commit()
'''


def test_a_followed_history_says_where_its_status_is_written_and_no_row_may_say_so() -> None:
    tree = ast.parse(_WRITER)
    pathcond.attach_parents(tree)
    moves = next(one for one in ast.walk(tree) if isinstance(one, ast.FunctionDef) and one.name == "moves")
    calls = {one.lineno: one for one in ast.walk(moves) if isinstance(one, ast.Call)
             and ast.unparse(one.func) in ("self.cur.execute", "self.loads")}  # fmt: skip
    first, loads, second = sorted(calls)

    def write(line: int, columns: bool = True, **more: Any) -> dict[str, Any]:
        call = calls[line]
        span = Span(_M, line, call.col_offset, line, call.end_col_offset or 0)
        held = _write("jobsactive4", "jobstatus", {"bind": ":s"}, kind="update", scope="M.moves")
        return {**held, "site": to_json(SiteKey(span, "call")), "scope": to_json(DefKey(_M, "M.moves")),
                **({} if columns else {"columns": []}), **more}  # fmt: skip

    end = ThroughEnd(line=loads, ends=(EndWay(kind="commit", way=("loads:9",)),))
    unread: dict[str, Any] = {"site": to_json(SiteKey(Span(_M, 90, 0, 90, 1), "call")), "table": {"name": ""}}
    writes = [*_jobs(), *_status_writes("M.by_spec", "M.by_dict"), write(first), write(first), write(second, False),
              write(second, kind="delete"), write(second, False, **unread),
              # no status: another column, on no table read and on one of the class
              {**write(second, **unread), "site": to_json(SiteKey(Span(_M, 91, 0, 91, 1), "call")),
               "columns": [{"table": {"name": ""}, "column": "attemptnr"}]},
              {**write(second), "site": to_json(SiteKey(Span(_M, 92, 0, 92, 1), "call")),
               "columns": [{"table": {"name": "jobsactive4"}, "column": "cloud"}]},
              # of a table the DDL creates, a class's or none's; of one it does not, a column of the status's name, none
              # read, another one
              *(_on(write(second), line, table, column) for line, table, column in (
                  (93, "shares", "jobstatus"), (94, "shares", ""), (95, "commandlog", "jobstatus"),
                  (96, "commandlog", ""), (97, "commandlog", "cloud"), (98, "unheard", "jobstatus")))]  # fmt: skip
    for one in writes[len(_jobs()):-13]:  # the recorder's other callers write the status too, in a statement not found
        one["site"] = to_json(SiteKey(Span(_M, one["site"]["line"], 0, one["site"]["line"], 1), "call"))
        one["scope"] = to_json(DefKey(_M, one["scope"]["qualname"]))
    built = _build(writes, tree, below=lambda def_: [(calls[loads], end)] if def_.qualname == "M.moves" else [])
    got = built["jobs_statuslog.jobstatus"].recorded
    assert got is not None and built["jobs_statuslog.cloud"].recorded is None  # not a followed attribute
    assert [(one.write.span.line, one.end, one.kinds) for one in got.between] == [(first, loads, ("commit",))]
    assert [(one.write.span.line, one.commits) for one in got.unrecorded] == [(first, (loads,))]
    assert [(one.write.span.line, one.why) for one in got.not_read] == [
        (second, "its columns are not read"), (30, "no statement of a def"), (31, "no statement of a def"),
        (90, "its table is not read"),
        *((line, "its table is not one the DDL creates") for line in (95, 96, 98))]  # fmt: skip
    assert len(got.writes) == 8
    # each statement is asked whether it changes one row
    asked: set[int] = set()

    def one_row(one: dict[str, Any]) -> bool:
        asked.add(one["site"]["span"]["line"])
        return True

    _build(writes, tree, below=lambda _def: [], one_row=one_row)
    assert asked == {30, 31, first, second, 90, 95, 96, 98}
    held = json.loads(json.dumps(H.history_json(built["jobs_statuslog.jobstatus"])))
    assert H.history_from_json(held) == built["jobs_statuslog.jobstatus"]
    # not read: the calls that may end a transaction are not handed in, or the class's rows are named by no one column
    assert _build(writes, tree)["jobs_statuslog.jobstatus"].recorded is None
    known = _build(writes, tree, below=lambda _def: [], rows={"JobSpec": lambda *_: "another id"}.get)
    said = known["jobs_statuslog.jobstatus"].recorded
    assert said is not None and [one.why for one in said.row_not_shown] == ["another id"]
    unnamed = _build(writes, tree, below=lambda _def: [], rows=lambda _cls: None)
    assert unnamed["jobs_statuslog.jobstatus"].recorded is None


def test_a_copy_holds_the_row_s_value_only_off_the_class_s_own_row() -> None:
    found = _build(_tasks())
    # errorDialog's column is an expression over it, not the attribute
    assert sorted(found) == ["tasks_statuslog.attemptnr", "tasks_statuslog.status"]
    assert all(one.derivations == (H.Derivation(H.COPIED),) for one in found.values())
    with pytest.raises(H.HistoryNotFound):
        _build(_tasks(), sources=("tasks_statuslog", "t_task"))


def test_a_parameter_is_the_attribute_only_where_every_caller_writes_it() -> None:
    for writes, known in ((_status_writes("M.by_spec"), True), (_status_writes(*_CALLERS), False)):
        with pytest.raises(H.HistoryNotFound):  # the premise names the pair, so not finding it stops the build
            _build([*_jobs(), *writes], known=known)
    # a caller with a write of no column named may write it: it is one of the writers
    wide = {**_status_writes("M.by_dict")[0], "columns": []}
    assert "jobs_statuslog.jobstatus" in _build([*_jobs(), *_status_writes("M.by_spec"), wide])


def test_a_value_the_recorder_may_change_is_no_record() -> None:
    writes = [*_jobs(), *_status_writes(*_CALLERS)]
    for old, new in (('varMap[":jobStatus"] = jobStatus', 'jobStatus = "x"\n        varMap[":jobStatus"] = jobStatus'),
                     ("varMap[key] = None", "varMap[key] = other"),
                     ('varMap[":jobStatus"] = jobStatus', 'varMap[":jobStatus"] = jobStatus + "x"')):  # fmt: skip
        assert old in _RECORDERS
        with pytest.raises(H.HistoryNotFound):
            _build(writes, source=_RECORDERS.replace(old, new))


def test_a_table_that_is_updated_or_a_class_s_own_is_no_history() -> None:
    held = [{**one, "table": {"name": "job_metrics"}, "columns": [{"table": {"name": "job_metrics"},
             "column": one["columns"][0]["column"]}]} for one in _jobs(modiftime_extended={})]  # fmt: skip
    assert sorted(_build([*held, *_status_writes(*_CALLERS)])) == ["job_metrics.cloud", "job_metrics.jobstatus"]
    update = _write("job_metrics", "cloud", {"bind": ":c"}, 60, "update")
    assert _build([*held, update, *_status_writes(*_CALLERS)]) == {}
    for name in ("jobsactive4", "metatable"):  # the class's rows, and a side table keyed by one
        own = [{**one, "table": {"name": name},
                "columns": [{"table": {"name": name}, "column": one["columns"][0]["column"]}]}
               for one in held]  # fmt: skip
        assert _build(own) == {}


def test_the_records_come_back_from_a_dump_by_attribute_and_by_class() -> None:
    built = list(_build([*_jobs(), *_status_writes(*_CALLERS)]).values()) + list(_build(_tasks()).values())
    rows = json.loads(json.dumps([H.history_json(one) for one in built]))
    held = view.Histories.of_fragment(SimpleNamespace(keys_schema=KEYS_SCHEMA, histories=rows))
    assert list(held.records) == built and KEYS_SCHEMA in H.HISTORY_KEYS
    assert [one.value.column for one in held.of(AttributeKey(_TASK, "status"))] == ["status"]
    assert held.of(AttributeKey(_JOB, "PandaID")) == ()
    assert {one.attribute.name for one in held.of_class("JobSpec")} == {"jobStatus", "cloud"}
    # 0.45.36: followed with no call of the recorder read as an end; 0.45.37: no recorded; 0.45.38: no row_not_shown;
    # 0.45.39: silent on a write on a table the DDL does not create; 0.45.41: on ends made with no call written
    for stamp in ("0.45.25", "0.45.36", "0.45.37", "0.45.38", "0.45.39", "0.45.41"):
        with pytest.raises(H.HistoriesMissing):
            H.Histories.of_fragment(SimpleNamespace(keys_schema=stamp, histories=rows))
    for broken in ({**rows[0], "followed": "other"}, {**rows[0], "extra": 1},
                   {**rows[0], "derivations": [{"kind": "guessed", "open_at": []}]}):  # fmt: skip
        with pytest.raises(KeyFormError):
            H.history_from_json(broken)


def test_the_ddl_s_types_and_not_null_read_the_alter_lines_too(tmp_path) -> None:  # type: ignore[no-untyped-def]
    (tmp_path / "A.sql").write_text(
        'CREATE TABLE "A"."JOBS_STATUSLOG"\n   (\t"PANDAID" NUMBER(11,0),\n\t"MODIFICATIONTIME" DATE,\n'
        '\t"HOST" VARCHAR2(128 BYTE) NOT NULL ENABLE,\n\t"MODIFTIME_EXTENDED" TIMESTAMP (6)\n   ) ;\n'
        '  ALTER TABLE "A"."JOBS_STATUSLOG" MODIFY ("MODIFICATIONTIME" CONSTRAINT "X_NN" NOT NULL ENABLE);\n'
        '  ALTER TABLE "A"."JOBS_STATUSLOG" MODIFY ("PANDAID" NOT NULL ENABLE);\n')  # fmt: skip
    assert ddl.read_types(tmp_path)["jobs_statuslog"] == {
        "pandaid": "NUMBER(11,0)", "modificationtime": "DATE", "host": "VARCHAR2(128 BYTE)",
        "modiftime_extended": "TIMESTAMP (6)"}  # fmt: skip
    assert ddl.read_not_null(tmp_path)["jobs_statuslog"] == {"pandaid", "modificationtime", "host"}
