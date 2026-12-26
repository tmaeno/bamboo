"""What gives the row an INSERT makes its id: a sequence, by the text or by the column method that writes it, or why none
is said to (M9 stage 1c)."""

import dataclasses
import json
from types import SimpleNamespace

import pytest

import bamboo.codemap.panda  # noqa: F401  -- sets the SQL dialect, as the build does
from bamboo.codemap.core.keys import Module, SiteKey, Span
from bamboo.codemap.panda import newrows as N
from bamboo.codemap.panda.columnmethods import DB_ASSIGNED
from bamboo.codemap.panda.sqlruns import _tell_whys
from bamboo.codemap.sql import keys as K
from bamboo.codemap.sql.statement import Piece, TextSpan, read_statement
from tests.codemap_roots import FIXTURE

SITE = SiteKey(Span(Module(FIXTURE, "pkg/m.py"), 3, 0, 3, 9), "call")
IDENTITY = {"jobs": {"PANDAID"}, "files": {"TASKID", "FILEID"}}


def _read(text, whys=()):
    """The records of *text*; *whys*: why each hole of it is one, in order."""
    key = K.StatementKey(SITE, K.digest(text))
    at = [index for index in range(len(text)) if text.startswith("{}", index)]
    held = {TextSpan(start, start + 2): why for start, why in zip(at, whys, strict=True)} if whys else {}
    return N.new_rows([read_statement(key, text, (), lambda column: None)], {key: held}, lambda table: IDENTITY.get(table, ()))


def _said(text, whys=()):
    (one,) = _read(text, whys)
    return [column.column for column in one.by_sequence] or one.why


@pytest.mark.parametrize("sequence", ["JOBS_SEQ.nextval", "ATLAS_PANDA.JOBS_SEQ.NEXTVAL", "{}.JOBS_SEQ.nextval"])
def test_a_sequence_written_in_the_text_gives_the_id(sequence):
    assert _said(f"INSERT INTO jobs (pandaID,name) VALUES ({sequence},:name)") == ["pandaid"]
    assert _said(f"INSERT INTO jobs (pandaID,name) SELECT {sequence},name FROM old") == ["pandaid"]


def test_a_sequence_a_column_method_writes_gives_the_id():
    text = "INSERT INTO jobs (pandaID,name) VALUES ({},:name)"
    assert _said(text, [DB_ASSIGNED]) == ["pandaid"]
    assert _said(text, ["a parameter"]) == N.BY_HOLE == _said(text)


def test_one_column_of_the_identity_is_enough_and_a_column_beside_it_is_none():
    assert _said("INSERT INTO files (taskID,fileID) VALUES (:taskID,F_SEQ.nextval)") == ["fileid"]
    assert _said("INSERT INTO files (taskID,fileID,row_ID) VALUES (:taskID,:fileID,F_SEQ.nextval)") == N.BY_BIND


@pytest.mark.parametrize("value, why", [(":id", N.BY_BIND), ("J_SEQ.nextval+1", N.BY_OTHER), ("J_SEQ.currval", N.BY_OTHER),
                                        ("'J_SEQ.nextval'", N.BY_OTHER), ("0", N.BY_OTHER)])  # fmt: skip
def test_what_else_gives_the_id_is_named(value, why):
    assert _said(f"INSERT INTO jobs (pandaID,name) VALUES ({value},:name)") == why


def test_what_is_not_read_is_named():
    assert _said("INSERT INTO jobs (name) VALUES (:name)") == N.NOT_NAMED
    assert _said("INSERT INTO other (id) VALUES (S.nextval)") == N.NO_IDENTITY
    assert _said("INSERT INTO jobs VALUES (S.nextval)") == N.NO_TABLE
    assert _said("INSERT INTO files (taskID,fileID) VALUES ({},:fileID)") == N.BY_BIND  # the first of WHYS


def test_a_set_that_a_run_may_leave_out_gives_no_id():
    text = "INSERT INTO jobs (pandaID) VALUES (S.nextval)"
    whole = read_statement(K.StatementKey(SITE, K.digest(text)), text, (), lambda column: None)
    left_out = dataclasses.replace(whole, sets=tuple(dataclasses.replace(one, may=True) for one in whole.sets))
    (one,), (other,) = (N.new_rows([each], {}, lambda table: {"pandaid"}) for each in (whole, left_out))
    assert (len(one.by_sequence), other.by_sequence, other.why) == (1, (), N.MAY_BE_LEFT_OUT)


def test_only_an_insert_makes_a_row():
    assert _read("UPDATE jobs SET pandaID=S.nextval WHERE name=:name") == [] == _read("SELECT S.nextval FROM dual")


def test_a_record_says_its_columns_or_why_none():
    key, column = K.StatementKey(SITE, K.digest("x")), K.ColumnKey(K.TableKey("jobs"), "pandaid")
    for columns, why in (((), None), ((column,), N.BY_BIND), ((), "another reason")):
        with pytest.raises(ValueError):
            N.NewRow(key, None, columns, why)


def test_the_records_read_back_from_their_json_and_an_older_dump_is_refused():
    held = [*_read("INSERT INTO jobs (pandaID) VALUES (S.nextval)"), *_read("INSERT INTO jobs VALUES (:id)")]
    said = json.loads(json.dumps([N.new_row_json(one) for one in held]))
    fragment = SimpleNamespace(new_rows=said, keys_schema=N.NEW_ROW_KEYS[0])
    assert N.new_rows_of(fragment) == {one.statement: one for one in held}
    assert N.counts_of(held) == {"by a sequence": 1, N.NO_TABLE: 1}
    for version in ("0.45.50", "", None):
        fragment.keys_schema = version
        with pytest.raises(N.NewRowsMissing):
            N.new_rows_of(fragment)


def test_the_whys_of_a_text_are_those_every_build_of_it_gives():
    first, second = TextSpan(5, 7), TextSpan(9, 11)
    pieces = [Piece(TextSpan(0, 5), "literal"), Piece(first, "hole"), Piece(second, "hole")]
    whys = {}
    _tell_whys(whys, "text", pieces, ("one", "two"))
    assert whys == {"text": {first: "one", second: "two"}}
    _tell_whys(whys, "text", pieces, ("one", "other"))
    assert whys == {"text": {first: "one"}}
    _tell_whys(whys, "text", pieces, ("one",))  # a hole in a repeated part: which is which is not said
    assert whys == {"text": {}}
    _tell_whys(whys, "text", pieces, ("one", "two"))
    assert whys == {"text": {}}
