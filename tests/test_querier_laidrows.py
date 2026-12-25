"""ROWS part R0 (bamboo.querier.laidrows): the laid row's identity value (PLACE's build note, R1155).

The rows file and the table records are made in the test, in the shapes of the harness's rows.json and the map's
TableRecord: no real row, no real name.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from bamboo.codemap.sql.keys import ColumnKey, TableKey
from bamboo.querier import laidrows as R


@dataclass(frozen=True)
class Table:
    name: str
    rows_of: str = ""
    identity: Sequence[str] = ()
    identity_attrs: Sequence[str] = ()


def _rows(cls: str = "job", spec: str = "JobSpec", **columns: Any) -> dict[str, Any]:
    laid = {c: {"value": v, "source": "s", "as_of": "t", "clock": "db"} for c, v in columns.items()}
    return {"classes": {cls: spec}, "spellings": {cls: []}, "rows": {cls: laid}}


TABLES = [
    Table("jobsactive4", "JobSpec", ["pandaid"], ["JobSpec.PandaID"]),
    Table("jobsarchived4", "JobSpec", ["pandaid"], ["JobSpec.PandaID"]),
    Table("jobsarchived", "JobSpec", [], []),  # rows_of JobSpec, no key read
    Table("jobparamstable", "", ["pandaid"], []),  # a side table: spec_class JobSpec, rows_of ""
]


def _key(table: str, column: str) -> ColumnKey:
    return ColumnKey(TableKey(table), column)


def test_the_identity_value_is_answered_for_every_table_holding_the_class():
    got = R.key_values(_rows(PandaID=7, jobStatus="running"), TABLES, 2, "rows.json")
    assert got.value(_key("jobsactive4", "pandaid")).value == 7
    assert got.value(_key("jobsarchived4", "pandaid")).value == 7
    assert got.value(_key("jobsactive4", "jobstatus")) is None  # not an identity column: not known until INTAKE


def test_a_side_table_and_a_table_with_no_identity_answer_nothing():
    got = R.key_values(_rows(PandaID=7), TABLES, 2, "rows.json")
    assert got.value(_key("jobparamstable", "pandaid")) is None
    assert any("jobsarchived has no identity" in w for w in got.why())


def test_a_dated_partition_column_is_never_handed_out_as_a_key_value():
    tables = [Table("jobsarchived4", "JobSpec", ["pandaid"], ["JobSpec.PandaID"])]  # key would hold modificationtime
    got = R.key_values(_rows(PandaID=7, modificationTime="2026-12-01 10:00:00"), tables, 2, "rows.json")
    assert set(got.values) == {_key("jobsarchived4", "pandaid")}


def test_the_laid_column_is_matched_by_identity_attrs_else_by_the_lowered_name():
    tables = [Table("jedi_tasks", "JediTaskSpec", ["jeditaskid"], [])]
    got = R.key_values(_rows("task", "JediTaskSpec", jediTaskID=12), tables, 1, "rows.json")
    assert got.value(_key("jedi_tasks", "jeditaskid")).value == 12


def test_a_class_no_table_holds_and_an_identity_not_laid_are_named():
    got = R.key_values(_rows("dataset", "DatasetSpec", name="d"), TABLES, 1, "rows.json")
    assert got.values == {} and got.why() == ["dataset: no table's rows_of names 'DatasetSpec'"]
    got = R.key_values(_rows(jobStatus="running"), TABLES[:1], 1, "rows.json")
    assert got.why() == ["job: jobsactive4.pandaid is not laid"]


def test_the_token_points_at_the_laid_entry():
    got = R.key_values(_rows(PandaID=7), TABLES[:1], 3, "case/rows.json")
    token = got.value(_key("jobsactive4", "pandaid")).token.to_json()
    assert token == {"source": "rows", "round": 3, "file": "case/rows.json", "at": "/rows/job/PandaID/value"}


def test_identity_attrs_in_another_order_never_pair_by_position():
    tables = [Table("jedi_dataset_contents", "JediFileSpec", ["jeditaskid", "datasetid", "fileid"],
                    ["JediFileSpec.fileID", "JediFileSpec.jediTaskID", "JediFileSpec.datasetID"])]
    got = R.key_values(_rows("file", "JediFileSpec", jediTaskID=1, datasetID=2, fileID=3), tables, 1, "rows.json")
    assert {k.column: v.value for k, v in got.values.items()} == {"jeditaskid": 1, "datasetid": 2, "fileid": 3}


# R1, the value reading (design 3.15.102; R1580 - R1582).

import datetime  # noqa: E402

import pytest  # noqa: E402


@dataclass(frozen=True)
class RowsTable:
    name: str
    rows_of: str
    identity: Sequence[str] = ()
    identity_attrs: Sequence[str] = ()
    partitioned_by_attrs: Sequence[str] = ()


@dataclass(frozen=True)
class Archive:
    """The archive's rule as the map's facts give it: copy at TRUNC(sysdate - name) >= 1, drop 2 days after."""

    rules: dict[str, str]
    copy_days: int = 1
    drop_days: int = 2

    def rule_of(self, spec_class: str) -> str:
        return self.rules.get(spec_class, R.WITHHOLD)


ARCHIVE = Archive({"JediTaskSpec": R.FREE, "JobSpec": R.TIME_RULE, "FileSpec": R.WITHHOLD})
ROWS_TABLES = [RowsTable("jedi_tasks", "JediTaskSpec", ["jeditaskid"]),
               RowsTable("jobsactive4", "JobSpec", ["pandaid"]),  # no partition key on the live table (e6s)
               RowsTable("jobsarchived4", "JobSpec", ["pandaid"], partitioned_by_attrs=["JobSpec.modificationTime"]),
               RowsTable("filestable4", "FileSpec", ["row_id"], partitioned_by_attrs=["FileSpec.modificationTime"])]


def _laid(cls: str, spec: str, fetched: str, **columns: Any) -> dict[str, Any]:
    laid = {c: {"value": v, "source": "s", "as_of": fetched, "clock": "client"} for c, v in columns.items()}
    return {"classes": {cls: spec}, "rows": {cls: laid}}


def _value(rows: dict[str, Any], table: str, column: str) -> R.ValueAnswer:
    return R.value(rows, ROWS_TABLES, _key(table, column), ARCHIVE, 1, "rows.json")


def test_a_table_with_no_archive_reads_freely():
    got = _value(_laid("task", "JediTaskSpec", "2026-12-19 17:00:00", status="running"), "jedi_tasks", "status")
    assert got.laid is not None and got.laid.value == "running" and got.premises == ()


def test_a_job_row_inside_the_bound_is_read_resting_on_the_archive_key_and_one_outside_withholds():
    """R1581: R < trunc(m) + 3 days; the read names archive-as-stamped-ddl and identity-names-one-object."""
    inside = _laid("job", "JobSpec", "2026-12-21 23:59:59", jobStatus="finished",
                   modificationTime="2026-12-19 08:00:00")
    got = _value(inside, "jobsarchived4", "jobstatus")
    assert got.laid is not None and got.laid.value == "finished"
    assert got.premises == ((R.ARCHIVE_KEY, R.ASSUMED), (R.IDENTITY_KEY, R.ASSUMED))
    outside = _laid("job", "JobSpec", "2026-12-22 00:00:00", jobStatus="finished",
                    modificationTime="2026-12-19 08:00:00")
    assert _value(outside, "jobsarchived4", "jobstatus") == R.ValueAnswer(None, why=R.MAY_BE_ARCH_ONLY)
    # every column of the row withholds outside the bound, not only the ten the map lists
    assert _value(outside, "jobsarchived4", "modificationtime").laid is None


@pytest.mark.parametrize("m, fetched, read", [
    ("2026-12-19 00:00:00", "2026-12-21 23:59:59", True), ("2026-12-19 00:00:00", "2026-12-22 00:00:00", False),
    ("2026-12-19 23:59:59", "2026-12-21 23:59:59", True), ("2026-12-19 23:59:59", "2026-12-22 00:00:00", False)])
def test_the_bound_at_a_days_edges(m: str, fetched: str, read: bool):
    """R1581's edges: m at 00:00:00 and 23:59:59, R one second on each side of trunc(m) + 3 days."""
    assert R.live_bound(datetime.datetime.fromisoformat(m), ARCHIVE) == datetime.datetime(2026, 12, 22)
    got = _value(_laid("job", "JobSpec", fetched, jobStatus="x", modificationTime=m), "jobsarchived4", "jobstatus")
    assert (got.laid is not None) is read


def test_a_live_tables_key_reads_by_the_archived_tables_partition_key():
    """R1583 1: jobsactive4 carries no partitioned_by_attrs; the class's archived table's (JobSpec.modificationTime)
    applies to the row's own value whatever table the key names."""
    inside = _laid("job", "JobSpec", "2026-12-19 09:00:00", jobStatus="running",
                   modificationTime="2026-12-19 08:00:00")
    got = _value(inside, "jobsactive4", "jobstatus")
    assert got.laid is not None and got.premises == ((R.ARCHIVE_KEY, R.ASSUMED), (R.IDENTITY_KEY, R.ASSUMED))
    outside = _laid("job", "JobSpec", "2026-12-29 09:00:00", jobStatus="running",
                    modificationTime="2026-12-19 08:00:00")
    assert _value(outside, "jobsactive4", "jobstatus").why == R.MAY_BE_ARCH_ONLY


def test_a_zoned_time_is_compared_in_utc():
    """R1583 2: 2026-12-22 00:30:00+01:00 is 2026-12-21 23:30:00 UTC, inside trunc(m) + 3 days for m on 12-19."""
    zoned = _laid("job", "JobSpec", "2026-12-22T00:30:00+01:00", jobStatus="x",
                  modificationTime="2026-12-19 08:00:00")
    assert _value(zoned, "jobsarchived4", "jobstatus").laid is not None
    assert R.when("2026-12-22T00:30:00+01:00") == datetime.datetime(2026, 12, 21, 23, 30)
    assert R.when("2026-12-19 08:00:00") == datetime.datetime(2026, 12, 19, 8)


def test_a_file_row_withholds_every_column_and_a_missing_time_withholds():
    files = _laid("file", "FileSpec", "2026-12-19 09:00:00", status="ready", modificationTime="2026-12-19 08:00:00")
    assert _value(files, "filestable4", "status").why == R.MAY_BE_ARCH_ONLY
    no_time = _laid("job", "JobSpec", "2026-12-19 09:00:00", jobStatus="x")
    assert _value(no_time, "jobsarchived4", "jobstatus").why == R.NO_TIME


def test_a_column_not_laid_and_a_class_no_table_holds_are_named():
    rows = _laid("task", "JediTaskSpec", "2026-12-19 17:00:00", status="running")
    assert _value(rows, "jedi_tasks", "walltime").why == f"{R.NOT_LAID}: task.walltime"
    assert _value(rows, "jobsarchived4", "jobstatus").why == R.NO_TABLE


def test_copies_of_one_identity_are_one_object_and_a_differing_pair_is_named():
    """3.15.95 / 3.15.98: a task's job rows grouped by PandaID; a pair differing in a column read breaks the premise."""
    rows = [{"pandaid": 1, "jobstatus": "finished"}, {"pandaid": 2, "jobstatus": "failed"},
            {"pandaid": 1, "jobstatus": "finished"}, {"pandaid": 2, "jobstatus": "running"}]
    objects, broken = R.group_by_identity(rows, "pandaid", ["jobstatus"])
    assert sorted(objects) == [1, 2] and broken == ((2, "jobstatus"),)


def test_a_laid_value_says_the_table_its_row_was_read_from_where_the_file_does():
    rows = _rows(jobStatus="running", PandaID=1)
    rows["rows"]["job"]["jobStatus"]["table"] = "jobsActive4"
    said = [R.raw_value(rows, "JobSpec", column, 1, "rows.json") for column in ("jobStatus", "PandaID")]
    assert [one.table for one in said if one is not None] == ["jobsActive4", None]
