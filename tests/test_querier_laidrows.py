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
