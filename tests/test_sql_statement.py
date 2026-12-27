"""The statement record (spec 11.1 Statement, 7.5; v0.25 / v0.26): one text a call runs, read for what it asks."""

from __future__ import annotations

import itertools
import json
import re
import sqlite3
from types import SimpleNamespace
from typing import Optional

import pytest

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
from bamboo.codemap.core.models import KEYS_SCHEMA
from bamboo.codemap.panda import view
from bamboo.codemap.sql import keys as K
from bamboo.codemap.sql import statement as sql_statement
from bamboo.codemap.sql import view as sql_view
from bamboo.codemap.sql.statement import (
    Cond,
    Piece,
    Statement,
    TextSpan,
    filled_where,
    read_statement,
    reads_whole,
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


# --- what the reading of the WHERE leaves out (0.45.35; design_where) -------------------------------------------------


def _said(statement: Statement, node: Cond):  # noqa: ANN202 -- nested lists of the tree's words
    if node.node in ("any", "all"):
        items = [_said(statement, one) for one in node.items]
        return items[0] if node.node == "any" and len(items) == 1 else [node.node, *items]
    said = f"{node.node} {_at(statement, node.text)}"
    return said if node.rows is None or node.rows.tree is None else [said, _said(statement, node.rows.tree)]


#: A WHERE, its tree -- each ``any`` of one branch and ``all`` of one term as what it holds --, whether it is whole.
_TREES = [
    ("id=:id {}", ["equal id=:id", "other {}"], False),
    ("{}", ["other {}"], False),
    ("{} id=:id", ["other None"], False),  # does not parse
    ("{} AND a=:a", ["equal a=:a", "other {}"], False),
    ("a=:a AND {}", ["equal a=:a", "other {}"], False),
    ("NOT (a=:a AND {})", [["any", "unequal NOT (a=:a AND {})", "other NOT (a=:a AND {})"]], False),
    ("NOT a=:a", ["unequal NOT a=:a"], True),
    ("id=:id AND NOT (a=:a AND b=0)", ["equal id=:id", ["any", *["unequal NOT (a=:a AND b=0)"] * 2]], True),
    ("NOT a LIKE :a", ["other NOT a LIKE :a"], False),
    ("NOT (a=:a OR rownum<2)", [["all", *[f"{one} NOT (a=:a OR rownum<2)" for one in ("unequal", "other")]]], False),
    ("(a=:a AND {}) OR b=:b", [["any", "equal a=:a", "equal b=:b"], "other {}"], False),
    ("a=:a OR {}", [["any", "equal a=:a", "other {}"]], False),
    ("a=:a AND rownum<2", ["equal a=:a", "other rownum<2"], False),
    ("a=:a AND 1=1", ["equal a=:a", "other 1=1"], False),
    ("a={}", ["equal a={}"], False),
    ("a=:a_{}", ["equal a=:a_{}"], False),
    ("{}=:a", ["other {}=:a"], False),
    ("\ue000k=:k{} AND \ue001a=:a", ["equal a=:a", "other \ue000k=:k{} AND \ue001"], False),
    ("(id=:id)", ["equal id=:id"], True),
    ("id=:id AND (a=:a OR b IS NULL)", ["equal id=:id", ["any", "equal a=:a", "null b IS NULL"]], True),
    ("id=:id AND a IN (:a1,:a2)", ["equal id=:id", "equal a IN (:a1,:a2)"], True),
]


def _flat(tree):  # noqa: ANN001, ANN202
    if isinstance(tree, str):
        return tree
    if tree[0] == "all" and len(tree) == 2:
        return _flat(tree[1])
    return [_flat(one) if not isinstance(one, str) else one for one in tree]


@pytest.mark.parametrize(("clause", "tree", "whole"), _TREES)
def test_what_a_where_leaves_out_stands_in_it(clause, tree, whole):
    statement = _read(f"UPDATE t SET s=:s WHERE {clause}")
    assert [_flat(one) for one in _said(statement, statement.where)[1:]] == tree
    assert reads_whole(statement) is whole
    back = statement_from_json(json.loads(json.dumps(statement_json(statement))))
    assert back == statement and reads_whole(back) is whole


#: A clause under ``NOT``s, and what it asks: each term as its column, its operator and its values.
_DENIED = [
    ("NOT a=1", "a <> 1"),
    ("NOT a<>1", "a = 1"),
    ("NOT 1<a", "a <= 1"),
    ("NOT a<=1", "a > 1"),
    ("NOT a>1", "a <= 1"),
    ("NOT a>=1", "a < 1"),
    ("NOT NOT a=1", "a = 1"),
    ("NOT a IN (1,2)", "a NOT IN 1 2"),
    ("NOT a IS NULL", "a not_null"),
    ("NOT a BETWEEN 1 AND 2", "(a < 1 any a > 2)"),
    ("NOT (NOT a BETWEEN 1 AND 2)", "(a >= 1 all a <= 2)"),
    ("NOT (a=1 AND NOT b=2)", "(a <> 1 any b = 2)"),
    ("NOT (NOT (a=1 AND b=2))", "(a = 1 all b = 2)"),
    ("NOT (NOT (a=1 OR b=2))", "(a = 1 any b = 2)"),
    ("NOT (a=1 OR (b<2 AND a IS NULL))", "(a <> 1 all (b >= 2 any a not_null))"),
]


def _asked(statement: Statement, node: Cond) -> str:
    if node.node in ("any", "all"):
        items = [_asked(statement, one) for one in node.items]
        return items[0] if len(items) == 1 else f"({f' {node.node} '.join(items)})"
    assert node.column is not None
    said = [node.column.column, *([node.op] if node.values else [node.node])]
    return " ".join([*said, *(str(_at(statement, one.at)) for one in node.values)])


@pytest.mark.parametrize(("clause", "asked"), _DENIED)
def test_a_not_is_carried_to_the_terms_it_stands_before(clause, asked):
    """And the rows the terms ask for are the rows SQL gives for the clause, a NULL's among them."""
    statement = _read(f"SELECT a FROM t WHERE {clause}")
    assert _asked(statement, statement.where) == asked
    assert reads_whole(statement)
    spelled = asked.replace("NOT IN 1 2", "NOT IN (1,2)").replace("not_null", "IS NOT NULL")
    spelled = spelled.replace(" any ", " OR ").replace(" all ", " AND ")
    rows = sqlite3.connect(":memory:")
    rows.execute("CREATE TABLE t (a, b)")
    rows.executemany("INSERT INTO t VALUES (?,?)", itertools.product((None, 0, 1, 2, 3), repeat=2))
    of = [rows.execute(f"SELECT a, b FROM t WHERE {one} ORDER BY a, b").fetchall() for one in (clause, spelled)]
    assert of[0] == of[1]


def test_a_join_is_a_leaf_and_a_subquery_is_read_through():
    joined = _read("SELECT t.a FROM t,u WHERE t.x=u.x AND t.a=:a")
    assert [_flat(one) for one in _said(joined, joined.where)[1:]] == ["equal t.a=:a", "equal t.x=u.x"]
    assert reads_whole(joined)
    inner = "UPDATE t SET s=:s WHERE id=:id AND x IN (SELECT y FROM u WHERE y=:y{})"
    whole, not_whole = _read(inner.format("")), _read(inner.format(" AND {}"))
    assert reads_whole(whole) and not reads_whole(not_whole)
    (_id, leaf) = [_flat(one) for one in _said(not_whole, not_whole.where)[1:]]
    assert leaf[1] == ["all", "equal y=:y", "other {}"]
    # what ties the subquery's rows to the statement's is Rows.correlated's, and left out of nothing
    tied = _read("UPDATE t SET s=:s WHERE NOT EXISTS (SELECT 1 FROM u WHERE u.x=t.x AND u.y=:y)")
    ((_other, tree),) = [_flat(one) for one in _said(tied, tied.where)[1:]]
    assert tree == "equal u.y=:y" and reads_whole(tied)
    # a subquery that asks by another one, and what is no WHERE's: a join's ON, a HAVING, what a MINUS takes away
    for text in ("UPDATE t SET s=:s WHERE x IN (SELECT y FROM (SELECT y FROM u WHERE z=:z) WHERE y=:y)",
                 "UPDATE t SET s=:s WHERE x IN (SELECT v.y FROM v,(SELECT y FROM u WHERE z=:z) w WHERE v.y=:y)",
                 "UPDATE t SET s=:s WHERE x IN (SELECT y FROM u WHERE y=:y AND rownum<2)",
                 "SELECT t.a FROM t JOIN u ON t.x=u.x WHERE t.a=:a", "SELECT a FROM t WHERE a=:a GROUP BY a HAVING a>1",
                 "SELECT a FROM t WHERE a=:a MINUS SELECT a FROM u WHERE b=:b", "SELECT a FROM t WHERE a=:a LIMIT 1",
                 "DELETE FROM t WHERE a=:a LIMIT 5", "SELECT a FROM t WHERE a=:a FETCH FIRST 1 ROWS ONLY",
                 "SELECT LEVEL FROM t WHERE a=:a CONNECT BY LEVEL<3", "SET TRANSACTION READ ONLY",
                 "MERGE INTO t USING u ON (t.a=u.a) WHEN MATCHED THEN UPDATE SET t.b=u.b"):  # fmt: skip
        assert not reads_whole(_read(text)), text
    either = _read("SELECT a FROM t WHERE a=:a UNION SELECT u.a FROM u,v WHERE u.a=:a AND u.x=v.x")
    assert [_flat(one) for one in _said(either, either.where)[1:]] == [
        ["any", "equal a=:a", "equal u.a=:a"], ["any", ["all"], "equal u.x=v.x"]]
    assert reads_whole(either)  # what each side asks beside what both do
    assert reads_whole(_read("UPDATE t SET s=:s")) is True


def test_a_leaf_is_where_its_own_term_is():
    """The words of a term may stand in the SET too: the WHERE's is the WHERE's (28 UPDATEs on each pin)."""
    statement = _read("UPDATE t SET vuid=:vuid,name=:name WHERE vuid=:vuid")
    (leaf,) = statement.where.items[0].items[0].items
    assert leaf.text is not None and leaf.text.start == statement.text.index("WHERE ") + 6
    assert leaf.values[0].at == TextSpan(leaf.text.start + 5, leaf.text.end)
    (pair,) = [one for one in statement.pairs if one.scope == "row"]
    assert pair.leaf == (0, 0, 0)
    looped = _read("UPDATE t SET \ue000{}=:{},\ue001a=:a WHERE a=:a AND \ue000b=:b{} AND \ue001c=:c")
    assert [_at(looped, one.text) for one in (item.items[0].items[0] for item in looped.where.items)] == [
        "a=:a", "c=:c", "\ue000b=:b{} AND \ue001"]  # fmt: skip
    # a bind of the SET's loop is where the text has it first, as before
    (bind,) = [one for one in _read("UPDATE t SET \ue000a=:a,\ue001b=1 WHERE a=:a").binds if one.name == ":a"]
    assert bind.at is not None and bind.at.start == len("UPDATE t SET \ue000a=")


def test_a_word_is_placed_as_a_word_and_a_set_value_at_its_own_name():
    statement = _read("UPDATE t4 SET a=:now,b=4,c=:now,d='run',e=run WHERE f IN (:p10,:p1)")
    at = {K.display(one.column).split(".")[1]: one.value.start for one in statement.sets if one.value is not None}
    assert at == {name: statement.text.index(f"{name}=") + 2 + (name == "d") for name in "abcde"}
    (long, short) = statement.pairs[-2:]
    assert (_at(statement, long.value), _at(statement, short.value)) == (":p10", ":p1")
    assert short.value is not None and short.value.start == statement.text.index(":p1)")
    (hs,) = [one for one in _read("INSERT INTO t (x,y) VALUES(:hs06sec,:hs06)").binds if one.name == ":hs06"]
    assert hs.at is not None and hs.at.start == len("INSERT INTO t (x,y) VALUES(:hs06sec,")
    digit = _read("UPDATE t SET s=:s WHERE a4=4")
    assert digit.where.items[0].items[0].items[0].values[0].at == TextSpan(len(digit.text) - 1, len(digit.text))


@pytest.mark.parametrize(("text", "values"), [
    # a part a loop repeats, alone and beside others, with the marks in the text
    ("UPDATE t SET \ue000a=:a,\ue001b=1 WHERE c=:c", {"a": ":a", "b": "1"}),
    ("UPDATE t SET c=:c,\ue000a=:a,b=:b\ue001 WHERE a=:old", {"a": ":a", "b": ":b", "c": ":c"}),
    ("UPDATE t SET \ue000a=:a\ue001,b=:b,\ue000c=:c\ue001,d=:d WHERE \ue000e=:e\ue001", dict.fromkeys("abcd")),
    # a value that fills a repeated part whole, begins right after one, or ends where one begins
    ("UPDATE t SET a=:a\ue000,b=:b\ue001 WHERE x=:x", {"a": ":a", "b": ":b"}),
    ("UPDATE t SET a=\ue000:a\ue001 WHERE x=:x", {"a": ":a"}),
    ("UPDATE t SET \ue000b=:b,a=\ue001:a,c=:c", dict.fromkeys("abc")),
    # NULL, and a string that spells what the reader calls it by
    ("UPDATE t SET a=NULL WHERE b IS NULL", {"a": "NULL"}), ("UPDATE t SET a = null", {"a": "null"}),
    ("UPDATE t SET a=NULL,b='None'", {"a": "NULL", "b": "None"}),
    ("INSERT INTO t (a,b) VALUES ('None',NULL)", {"a": "None", "b": "NULL"}),
    # the same value elsewhere in the text, before it and after
    ("UPDATE t SET a=5,b=5 WHERE c=5", {"a": "5", "b": "5"}),
    ("INSERT INTO t (a,b) VALUES (:a,:a)", {"a": ":a", "b": ":a"}),
    ("INSERT INTO t (a,b) SELECT a,b FROM u", {"a": "a", "b": "b"}),
    ("UPDATE t SET a='it''s',b=''", {"a": "it''s", "b": ""}),
    ("UPDATE t SET a = CURRENT_DATE - 3", {"a": "CURRENT_DATE - 3"}),
    ("UPDATE t SET a=NVL(NULL,:x)", {"a": "NVL(NULL,:x)"}),
])  # fmt: skip
def test_a_set_s_value_is_placed_where_the_reader_read_it(text: str, values: dict) -> None:
    statement = _read(text)
    placed = {K.display(one.column).split(".")[1]: one.value for one in statement.sets}
    assert all(place is not None for place in placed.values()) and placed.keys() == values.keys()
    said = {name: statement.text[place.start : place.end] for name, place in placed.items() if place is not None}
    assert said == {name: value if value is not None else f":{name}" for name, value in values.items()}
    for name, place in placed.items():  # its own, not another's of the same word
        head = re.split(r"(?i)\bwhere\b", statement.text)[0]
        assert place is not None and (statement.op == "insert" or re.search(
            rf"(?<!\w){name}\s*=\s*'?$", re.sub("[\ue000\ue001]", "", head[: place.start])) is not None)  # fmt: skip


def test_the_entries_of_today_do_not_move_by_what_is_left_out():
    text = "SELECT a FROM t,u WHERE t.x=u.x AND (t.a=:a AND {} OR t.b IS NULL) AND t.c>:c AND rownum<2"
    statement = _read(text)
    entries = [one.entry for one in statement.where.items]
    assert entries == ["t.a=:a OR t.b IS NULL", "t.c>:c", "", "", ""]
    assert [one.entry for one in sql_view.conditions_of(statement)] == entries[:2]


def test_a_part_the_code_fills_in_the_where_but_a_schema_s_name():
    for clause in ("a=:a AND {}", "a={}", "a=:a_{}", "a=:a AND ({} OR b=:b)",
                   "a=:a AND b IN (SELECT b FROM {}.u WHERE {})"):  # fmt: skip
        assert filled_where(_read(f"UPDATE t SET s=:s WHERE {clause}")), clause
    assert not filled_where(_read("UPDATE {}.t SET {}=:s WHERE a=:a AND b IN (SELECT b FROM {}.u WHERE c=:c)"))
    assert not filled_where(_read("UPDATE t SET {}"))


def test_whole_where_refuses_a_dump_whose_trees_leave_parts_out():
    statement = _read("UPDATE t SET s=:s WHERE id=:id")
    assert view.whole_where(SimpleNamespace(keys_schema=KEYS_SCHEMA), statement) is True
    for older in ("0.45.34", None):
        with pytest.raises(view.WhereNotKept):
            view.whole_where(SimpleNamespace(keys_schema=older), statement)


@pytest.mark.parametrize("comment", [" /* a */", "/*...*/", " /* a */ /* b */"])
@pytest.mark.parametrize(
    "where, says",
    [("taskID=:t%s", [":t"]), ("taskID=:t%s AND status=:o", [":t", ":o"]), ("status='x'%s", ["'x'"]), ("taskID=%s:t", [":t"]), ("taskID%s=:t", [":t"]),
     ("taskID IN (:a%s,:b)", [":a", ":b"])],
)  # fmt: skip
def test_a_comment_beside_a_value_is_no_part_of_it(where, says, comment):
    """The parser hangs a comment on the node beside it, and the value spelled with it stood nowhere in the text."""
    read = _read("UPDATE tasks SET status=:s WHERE " + where % comment)
    values = [value for _path, leaf in sql_statement._leaves(read.where) for value in leaf.values]
    assert [read.text[value.at.start : value.at.end] for value in values] == says
