"""The statement record (spec 11.1 Statement, 7.5; v0.25 / v0.26): one text a call runs, read for what it asks."""

from __future__ import annotations

import json
from typing import Optional

import bamboo.codemap.panda  # noqa: F401  -- sets the SQL dialect, as the build does
from bamboo.codemap.core.keys import (
    AttributeKey,
    Corpus,
    DefKey,
    Module,
    ModuleTable,
    SiteKey,
    Span,
)
from bamboo.codemap.sql import keys as K
from bamboo.codemap.sql.statement import (
    Piece,
    Statement,
    TextSpan,
    read_statement,
    statement_from_json,
    statement_json,
)

_M = Module(Corpus("panda", "panda-server"), "pandaserver/taskbuffer/OraDBProxy.py")
_SITE = SiteKey(Span(_M, 381, 8, 381, 60), "call")
_JOBSPEC = DefKey(Module(Corpus("panda", "panda-server"), "pandaserver/taskbuffer/JobSpec.py"), "JobSpec")


def _subject_of(column: K.ColumnKey) -> Optional[AttributeKey]:
    if column.table.name == "jobsactive4" and column.column == "jobstatus":
        return AttributeKey(_JOBSPEC, "jobStatus")
    return None


def _read(text: str, pieces: tuple[Piece, ...] = ()) -> Statement:
    return read_statement(K.StatementKey(_SITE, K.digest(text)), text, pieces, _subject_of)


def _at(statement: Statement, span: Optional[TextSpan]) -> Optional[str]:
    return None if span is None else statement.text[span.start : span.end]


_SELECT = (
    "SELECT PandaID FROM ATLAS_PANDA.jobsActive4\n"
    "   WHERE jobStatus=:jobStatus AND modificationTime<:modificationTime\n"
    " AND prodSourceLabel IN ('managed','test') AND computingSite<>'X' AND rownum<=:nJobs ORDER BY PandaID"
)


def test_the_record_holds_the_normalized_text_and_reads_it():
    statement = _read(_SELECT)
    assert statement.text == " ".join(_SELECT.split())
    assert statement.key == K.StatementKey(_SITE, K.digest(_SELECT))
    assert statement.op == "select"
    assert [use.table.name for use in statement.tables] == ["jobsactive4"]
    assert statement.order_by == ("PandaID",)
    assert [(limit.op, _at(statement, limit.value)) for limit in statement.limits] == [("le", ":nJobs")]
    assert [(bind.name, _at(statement, bind.at)) for bind in statement.binds] == [
        (":jobStatus", ":jobStatus"),
        (":modificationTime", ":modificationTime"),
        (":nJobs", ":nJobs"),
    ]
    assert not statement.for_update


def test_a_pair_is_a_value_in_the_text_and_a_bind_is_named_not_filled():
    """v0.26: a pair's value is a place in the text; what a bind is filled with is not in the record."""
    statement = _read(_SELECT)
    found = [
        (K.display(pair.column), pair.excluding, pair.bind, _at(statement, pair.value)) for pair in statement.pairs
    ]
    assert found == [
        ("jobsactive4.jobstatus", False, ":jobStatus", ":jobStatus"),
        ("jobsactive4.prodsourcelabel", False, None, "'managed'"),
        ("jobsactive4.prodsourcelabel", False, None, "'test'"),
        ("jobsactive4.computingsite", True, None, "'X'"),
    ]
    # The subject is the attribute where the database's layer places one, else the column.
    assert statement.pairs[0].subject == AttributeKey(_JOBSPEC, "jobStatus")
    assert statement.pairs[1].subject == K.ColumnKey(K.TableKey("jobsactive4"), "prodsourcelabel")
    # The pairs of one term share its place.
    assert [pair.term for pair in statement.pairs] == [0, 1, 1, 2]


def test_a_value_the_text_does_not_name_is_none():
    statement = _read("SELECT tabT.jediTaskID FROM {0}.JEDI_Tasks tabT WHERE tabT.status IN ({1})")
    (pair,) = statement.pairs
    assert (K.display(pair.column), pair.value, pair.bind) == ("jedi_tasks.status", None, None)


def test_the_where_is_the_whole_where_and_each_pair_is_one_of_its_leaves():
    """Spec 11.1's where, whole (the auditor's Q308 2): every term the WHERE ANDs together, the compared ones too;
    today's ``conditions`` is a call's field, the fold's.  A clock's base and offset are not in the record (Q308 1)."""
    statement = _read(
        "SELECT tabT.jediTaskID FROM JEDI_Tasks tabT WHERE tabT.status=:status AND (tabT.lockedTime IS NULL OR "
        "tabT.lockedTime<:timeLimit) AND tabT.creationTime>CURRENT_DATE-3 AND NOT EXISTS (SELECT 1 FROM "
        "JEDI_Datasets tabD WHERE tabD.jediTaskID=tabT.jediTaskID AND tabD.masterID IS NULL)"
    )
    assert statement.where.node == "all"
    assert [entry.entry for entry in statement.where.items] == [
        "tabT.status=:status",
        "tabT.lockedTime IS NULL OR tabT.lockedTime<:timeLimit",
        "tabT.creationTime>CURRENT_DATE-3",
        "NOT EXISTS (SELECT 1 FROM JEDI_Datasets tabD WHERE tabD.jediTaskID=tabT.jediTaskID AND tabD.masterID IS NULL)",
    ]
    (pair,) = statement.pairs
    assert pair.leaf == (0, 0, 0)
    leaf = statement.where.items[0].items[0].items[0]
    assert (leaf.node, leaf.column, _at(statement, leaf.text)) == ("equal", pair.column, "tabT.status=:status")
    either = statement.where.items[1]
    leaves = [leaf for branch in either.items for leaf in branch.items]
    assert [(leaf.node, _at(statement, leaf.text)) for leaf in leaves] == [
        ("null", "tabT.lockedTime IS NULL"),
        ("compare", "tabT.lockedTime<:timeLimit"),
    ]
    assert [(value.kind, _at(statement, value.at)) for value in leaves[1].values] == [("bind", ":timeLimit")]
    (clock,) = statement.where.items[2].items[0].items[0].values
    assert (clock.kind, _at(statement, clock.at)) == ("clock", "CURRENT_DATE-3")
    rows = statement.where.items[3].items[0].items[0].rows
    assert rows is not None and rows.op == "NOT EXISTS"
    assert [table.name for table in rows.tables] == ["jedi_datasets"]


def test_a_write_says_what_it_sets_and_what_with():
    statement = _read(
        "UPDATE ATLAS_PANDA.JEDI_Tasks SET status=:status,modificationTime=CURRENT_DATE WHERE jediTaskID=:jediTaskID"
    )
    assert statement.op == "update"
    assert [(K.display(one.column), one.kind, _at(statement, one.value)) for one in statement.sets] == [
        ("jedi_tasks.status", "bind", ":status"),
        ("jedi_tasks.modificationtime", "expression", "CURRENT_DATE"),
    ]
    assert statement.items is None


def test_the_pieces_are_the_ones_handed_in():
    pieces = (Piece(TextSpan(0, 6), "literal", Span(_M, 370, 14, 370, 40)), Piece(TextSpan(7, 14), "hole"))
    assert _read(_SELECT, pieces).text_spans == pieces


def test_the_record_reads_back_from_its_json():
    statement = _read(_SELECT)
    for table in (None, ModuleTable()):
        written = json.loads(json.dumps(statement_json(statement, table)))
        assert statement_from_json(written, table) == statement


def test_the_where_holds_every_conjunct_and_each_row_pair_points_into_it():
    """The auditor's Q309 2: a bind pair, a constant pair, a constant IN list, an OR group, a NOT and a subquery term
    are each an entry of where, and every pair's leaf is one of them -- None only for the subquery's own term."""
    text = (
        "SELECT tabT.jediTaskID FROM JEDI_Tasks tabT WHERE tabT.status=:status AND tabT.taskType='prod' "
        "AND tabT.prodSourceLabel IN ('managed','test') AND (tabT.lockedBy IS NULL OR tabT.lockedTime<:t) "
        "AND NOT tabT.useJumbo='D' AND tabT.jediTaskID IN (SELECT jediTaskID FROM JEDI_Datasets WHERE type=:type)"
    )
    statement = _read(text)
    conjuncts = [
        "tabT.status=:status",
        "tabT.taskType='prod'",
        "tabT.prodSourceLabel IN ('managed','test')",
        "tabT.lockedBy IS NULL OR tabT.lockedTime<:t",
        "NOT tabT.useJumbo='D'",
        "tabT.jediTaskID IN (SELECT jediTaskID FROM JEDI_Datasets WHERE type=:type)",
    ]
    assert [entry.entry for entry in statement.where.items] == conjuncts
    leaves = {
        pair.leaf: statement.where.items[pair.leaf[0]].entry for pair in statement.pairs if pair.leaf is not None
    }
    found = [(K.display(pair.column), pair.scope, pair.leaf and leaves[pair.leaf]) for pair in statement.pairs]
    assert found == [
        ("jedi_datasets.type", "consult", None),
        ("jedi_tasks.status", "row", "tabT.status=:status"),
        ("jedi_tasks.tasktype", "row", "tabT.taskType='prod'"),
        ("jedi_tasks.prodsourcelabel", "row", "tabT.prodSourceLabel IN ('managed','test')"),
        ("jedi_tasks.prodsourcelabel", "row", "tabT.prodSourceLabel IN ('managed','test')"),
        ("jedi_tasks.usejumbo", "row", "NOT tabT.useJumbo='D'"),
        ("jedi_tasks.jeditaskid", "row", "tabT.jediTaskID IN (SELECT jediTaskID FROM JEDI_Datasets WHERE type=:type)"),
    ]
