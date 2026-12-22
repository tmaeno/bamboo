"""The columns a spec attribute lives in (spec 1.4 SpecColumn, 1.3 attribute_named; panda/speccolumns.py; M3 row 1,
plan_row1 d2, the auditor's R1617 - R1620): a side table's own row time and key are no columns of the class, one rule
for the statements' subjects, writers_of and the stores' flush tables."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import bamboo.codemap.panda  # noqa: F401  -- sets the SQL dialect, as the build does
from bamboo.codemap.core.keys import (
    AttributeKey,
    Corpus,
    DefKey,
    KeyFormError,
    Module,
    SiteKey,
    Span,
)
from bamboo.codemap.core.models import KEYS_SCHEMA
from bamboo.codemap.panda import speccolumns as SC
from bamboo.codemap.panda import view
from bamboo.codemap.sql import keys as K
from bamboo.codemap.sql import text as sqltext
from bamboo.codemap.sql.statement import Statement, read_statement

_M = Module(Corpus("panda", "panda-server"), "pandaserver/taskbuffer/JobSpec.py")
_JOB = DefKey(_M, "JobSpec")
_DECLARED = {"JobSpec": ("PandaID", "jobStatus", "modificationTime", "jobParameters", "metadata")}
_ROW = frozenset({"pandaid", "jobstatus", "modificationtime", "jobparameters", "metadata", "extra"})
#: The DDL's columns: two tables of JobSpec's rows, and the two side tables keyed by a job.
_SCHEMA = {
    "jobsactive4": _ROW, "jobsarchived4": _ROW,
    "metatable": frozenset({"pandaid", "modificationtime", "metadata"}),
    "jobparamstable": frozenset({"pandaid", "modificationtime", "jobparameters"}),
}  # fmt: skip
_LEARNED = {"JobSpec": ("jobsActive4", "ATLAS_PANDA.metaTable", "jobParamsTable")}


def _build(declared=None, owners=None, schema=None, learned=None):  # type: ignore[no-untyped-def]
    return SC.SpecColumns(SC.build(
        _DECLARED if declared is None else declared, owners or {"JobSpec": [_JOB]},
        _SCHEMA if schema is None else schema,
        lambda cls: (learned or _LEARNED).get(cls, ()), lambda table: {"pandaid"},
        lambda owner: {"jobParameters", "metadata"},
    ))  # fmt: skip


def _column(table: str, name: str) -> K.ColumnKey:
    return K.ColumnKey(K.TableKey(table), name)


def _a(name: str) -> AttributeKey:
    return AttributeKey(_JOB, name)


def _statement(text: str, columns: SC.SpecColumns) -> Statement:
    key = K.StatementKey(SiteKey(Span(_M, 1, 0, 1, 9), "call"), K.digest(text))
    with sqltext.with_schema(_SCHEMA, {table: frozenset({"pandaid"}) for table in _SCHEMA}, {}):
        return read_statement(key, text, (), columns.attribute_of, lambda c: columns.attribute_of(c, written=True))


def test_a_side_tables_own_time_is_not_the_classs() -> None:
    columns = _build()
    assert columns.attribute_of(_column("jobsactive4", "modificationtime")) == _a("modificationTime")
    assert columns.attribute_of(_column("metatable", "modificationtime")) is None
    assert columns.attribute_of(_column("jobparamstable", "modificationtime")) is None
    assert columns.columns_of(_a("modificationTime")) == (
        _column("jobsactive4", "modificationtime"), _column("jobsarchived4", "modificationtime"))  # fmt: skip


def test_a_table_only_its_column_names_make_the_classs_is_left_out() -> None:
    """R1718 2: a trigger's audit table has every column of the class, and no statement names it."""
    built = _build(schema={**_SCHEMA, "jobs_audit": _ROW, "jobsarchived": _ROW})
    named = ["ATLAS_PANDA.jobsActive4", "metaTable"]
    archive = {"tables": [{"target": "ATLAS_PANDAARCH.JOBSARCHIVED"}]}
    columns = SC.SpecColumns(SC.held(built.records, named, archive))
    assert columns.tables_of([_JOB], "jobStatus") == {"jobsactive4", "jobsarchived"}
    # a side table and a key stay as they are: the class's own statements taught them
    others = [[one for one in held.records if one.role != SC.ROW] for held in (columns, built)]
    assert others[0] == others[1] != []
    assert SC.SpecColumns(SC.held(built.records, named, None)).tables_of([_JOB], "jobStatus") == {"jobsactive4"}


def test_an_overridden_attribute_lives_in_its_side_table_too() -> None:
    columns = _build()
    assert [(one.column.table.name, one.role) for one in columns.records if one.attribute == _a("metadata")] == [
        ("jobsactive4", SC.ROW), ("jobsarchived4", SC.ROW), ("metatable", SC.SIDE)]  # fmt: skip
    assert columns.tables_of([_JOB], "metadata") == {"jobsactive4", "jobsarchived4", "metatable"}
    assert columns.tables_of([_JOB], "modificationTime") == {"jobsactive4", "jobsarchived4"}


def test_a_side_tables_key_ties_a_row_and_is_no_column_of_the_attribute() -> None:
    columns = _build()
    key = _column("metatable", "pandaid")
    assert columns.attribute_of(key) == _a("PandaID") and columns.attribute_of(key, written=True) is None
    assert key not in columns.columns_of(_a("PandaID")) and key in columns.columns_of(_a("PandaID"), keys=True)
    assert columns.tables_of([_JOB], "PandaID") == {"jobsactive4", "jobsarchived4"}


def test_a_write_of_a_side_table_names_its_key_and_time_as_columns() -> None:
    # the auditor's three planted cases (R1617 (a))
    columns = _build()
    insert = _statement("INSERT INTO ATLAS_PANDA.metaTable (PandaID,metadata) VALUES (:PandaID,:metaData)", columns)
    assert [one.subject for one in insert.sets] == [_column("metatable", "pandaid"), _a("metadata")]
    delete = _statement("DELETE FROM ATLAS_PANDA.jobParamsTable WHERE PandaID=:x", columns)
    assert delete.sets == () and [pair.subject for pair in delete.pairs] == [_a("PandaID")]
    update = _statement("UPDATE ATLAS_PANDA.metaTable SET metadata=:m,modificationTime=:t WHERE PandaID=:x", columns)
    assert [one.subject for one in update.sets] == [_a("metadata"), _column("metatable", "modificationtime")]
    assert [pair.subject for pair in update.pairs] == [_a("PandaID")]
    # on the class's own row nothing changes: the key is written as the attribute
    own = _statement("INSERT INTO ATLAS_PANDA.jobsActive4 (PandaID,jobStatus) VALUES (:PandaID,:s)", columns)
    assert [one.subject for one in own.sets] == [_a("PandaID"), _a("jobStatus")]


def test_a_statement_read_with_one_reading_uses_it_for_both() -> None:
    text = "UPDATE ATLAS_PANDA.metaTable SET pandaID=:n WHERE PandaID=:x"
    key = K.StatementKey(SiteKey(Span(_M, 1, 0, 1, 9), "call"), K.digest(text))
    columns = _build()
    with sqltext.with_schema(_SCHEMA, {}, {}):
        read = read_statement(key, text, (), columns.attribute_of)
    assert [one.subject for one in read.sets] == [_a("PandaID")]


def test_a_table_the_ddl_does_not_declare_is_read_by_the_learned_class() -> None:
    columns = _build(schema={})
    assert columns.attribute_of(_column("jobsactive4", "jobstatus")) == _a("jobStatus")
    assert {one.role for one in columns.records} == {SC.ROW}


def test_a_class_name_of_two_definitions_settles_on_neither() -> None:
    other = DefKey(Module(_M.corpus, "pandajedi/JobSpec.py"), "JobSpec")
    columns = _build(owners={"JobSpec": [_JOB, other]})
    assert columns.attribute_of(_column("jobsactive4", "jobstatus")) is None
    named = SC.attribute_named(columns, "JobSpec.jobStatus")
    assert named.attribute is None and named.reason == SC.TWO_DEFINITIONS
    assert set(named.candidates) == {_a("jobStatus"), AttributeKey(other, "jobStatus")}


def test_two_attributes_differing_by_case_settle_on_neither() -> None:
    columns = _build(declared={"JobSpec": (*_DECLARED["JobSpec"], "jobstatus")})
    assert columns.attribute_of(_column("jobsactive4", "jobstatus")) is None
    assert SC.attribute_named(columns, "JobSpec.jobStatus").attribute == _a("jobStatus")  # the question spells one


def test_attribute_named_settles_on_the_exact_spelling_only() -> None:
    columns = _build()
    assert SC.attribute_named(columns, "JobSpec.jobStatus") == SC.Named(_a("jobStatus"))
    near = SC.attribute_named(columns, "JobSpec.jobstatus")
    assert (near.attribute, near.candidates, near.reason) == (None, (_a("jobStatus"),), SC.SPELLED_OTHERWISE)
    assert SC.attribute_named(columns, "JobSpec.nothing").reason == SC.ATTRIBUTE_NOT_HELD
    assert SC.attribute_named(columns, "SiteSpec.status").reason == SC.CLASS_NOT_HELD
    for text in ("jobStatus", "JobSpec.", ".jobStatus", "JobSpec.a.b", ""):
        assert SC.attribute_named(columns, text).reason == SC.NOT_CLASS_DOT_ATTRIBUTE


def test_the_records_come_back_from_a_dump_and_an_older_one_is_refused() -> None:
    columns = _build()
    rows = json.loads(json.dumps([SC.spec_column_json(one) for one in columns.records]))
    held = view.SpecColumns.of_fragment(SimpleNamespace(keys_schema=KEYS_SCHEMA, spec_columns=rows))
    assert held.records == columns.records and KEYS_SCHEMA in SC.SPEC_COLUMN_KEYS
    for stamp in ("0.45.25", None):
        with pytest.raises(SC.SpecColumnsMissing):
            SC.SpecColumns.of_fragment(SimpleNamespace(keys_schema=stamp, spec_columns=rows))
    with pytest.raises(KeyFormError):
        SC.spec_column_from_json({**rows[0], "role": "other"})
    with pytest.raises(KeyFormError):
        SC.spec_column_from_json({key: value for key, value in rows[0].items() if key != "role"})
