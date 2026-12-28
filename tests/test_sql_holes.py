"""Where the holes of a text stand (sql.holes): at a statement's beginning, and behind a part that is whole."""

from __future__ import annotations

import pytest

import bamboo.codemap.panda  # noqa: F401  (sets the SQL dialect)
from bamboo.codemap.sql.holes import begins_at, loose
from bamboo.codemap.sql.text import _where_read, unread_columns

T = "ATLAS_PANDA.JEDI_Tasks"

BEGINS = [
    f"UPDATE {T} SET a=:a; {{}}", "WITH x AS (SELECT 1 FROM dual) {}", "WITH x AS ({}) SELECT 1 FROM x",
    "WITH x AS MATERIALIZED ({}) SELECT 1 FROM x", "WITH x AS (({})) SELECT 1 FROM x", "BEGIN {}; END;",
    "WITH x AS (SELECT 1 FROM dual), y AS ({}) SELECT 1 FROM x", "EXPLAIN PLAN FOR {}", "AND a=1 {}", "DO {}",
    "PREPARE q AS {}", "FORALL i IN 1..3 {}", "LOCK {}", "<<l>> {}", f"UPDATE {T} SET a=:a; ({{}})",
]  # fmt: skip
NOT = [
    f"UPDATE {T} SET a={{}} WHERE b=:b {{}}", f"SELECT {{}} FROM {T}", "SELECT COUNT(*) FROM ({})", "{} WHERE a=1", "({})",
    f"INSERT INTO {T} (a) VALUES ({{}})", "UPDATE {}.t SET a=1", "LOCK TABLE {}.t IN EXCLUSIVE MODE", "TRUNCATE TABLE {}",
    "WITH x AS (SELECT {} FROM dual) SELECT {} FROM x", "WITH x AS (SELECT 1 FROM dual) SELECT 1 FROM x WHERE a IN ({})",
    f"UPDATE {T} SET a='; {{}}' WHERE b=1", f"SELECT a FROM {T} /* ; {{}} */ WHERE b=1", "TRUNCATE TABLE a.b", "", "SELECT 1", "ANALYZE {}.t", "ANALYZE a.{}",
    "WITH x AS (SELECT 1 FROM dual) SELECT a FROM (SELECT a FROM x) {}",
]  # fmt: skip


@pytest.mark.parametrize("text", BEGINS)
def test_a_statement_may_begin_at_a_hole(text: str) -> None:
    at = begins_at(text)
    assert at is not None and text[at : at + 2] == "{}"


@pytest.mark.parametrize("text", NOT)
def test_a_hole_that_is_a_value_a_name_or_a_query_s_part_begins_no_statement(text: str) -> None:
    assert begins_at(text) is None


#: A text, and of each hole behind a whole part: whether it may add to what is set, and to which rows.  Behind the comma
#: of a SET the reading of the columns says the first.
LOOSE = [
    (f"UPDATE {T} SET a=:a {{}}", [(True, True)]), (f"UPDATE {T} SET a=:a{{}}", [(True, True)]),
    (f"UPDATE {T} SET a=:a, {{}}", [(False, True)]), (f"UPDATE {T} SET a=:a {{}} WHERE b=:b", [(True, False)]),
    (f"UPDATE {T} SET a='x' {{}}", [(True, True)]), (f"UPDATE {T} SET a={{}}", []), (f"UPDATE {T} SET a={{}} WHERE b=1", []),
    (f"UPDATE {T} SET a=:a WHERE b=:b {{}}", []), (f"DELETE FROM {T} {{}}", [(False, True)]),
    (f"SELECT a FROM {T} {{}}", [(False, True)]), (f"SELECT a FROM {T} ORDER BY a {{}}", [(False, True)]),
    (f"SELECT a FROM {T} ORDER BY {{}}", []), (f"SELECT a FROM {T} WHERE b=1 ORDER BY a {{}}", [(False, True)]),
    (f"SELECT a FROM (SELECT a FROM {T} {{}}) x WHERE a=1", [(False, True)]),
    (f"WITH x AS (SELECT a FROM {T} {{}}) SELECT a FROM x", [(False, True)]),
    (f"SELECT a FROM {T} WHERE b=1 UNION SELECT a FROM {T} {{}}", [(False, True)]),
    (f"SELECT a FROM {T} {{}} UNION SELECT a FROM {T} WHERE b=1", [(False, True)]),
    (f"SELECT a FROM {T} WHERE b IN (SELECT b FROM {T} {{}})", []), ("SELECT a FROM {}.t", []), ("SELECT {} FROM a.t", []),
    (f"INSERT INTO {T} (a) VALUES ({{}})", []), ("SET LOCAL statement_timeout TO {}", []), ("SELECT a FROM t{} WHERE b=1", []),
    (f"SELECT a FROM {T} /* {{}} */", []), (f"SELECT a FROM {T} -- a{{}}", [(False, True)]),
    (f"UPDATE {T} SET a=:a {{}}; UPDATE {T} SET a=:a WHERE b=1", [(True, True)]), (f"UPDATE {T} SET a=f(b) {{}}", [(True, True)]),
    (f"UPDATE {T} SET a=:a WHERE b=1; UPDATE {T} SET a=:a {{}}", [(True, True)]), (f"SELECT a FROM {T} x WHERE x.update=1 {{}}", []),
    (f"SELECT a FROM {T} WHERE b=:b FOR UPDATE NOWAIT {{}}", []), (f"UPDATE {T} SET a=:a {{}} WHERE b=1 RETURNING c", [(True, False)]),
    (f"UPDATE {T} SET a=:a{{}} RETURNING b", [(False, True)]), (f"UPDATE {T} SET a=:a{{}} WHERE b=1 RETURNING c", []),
    ("DELETE FROM t{}", [(False, True)]), ("DELETE FROM t{} WHERE b=1", []), ("SELECT a FROM t{} x", []),
    ("SELECT a FROM t{} ORDER BY a", [(False, True)]), ("SELECT a FROM (SELECT a FROM t{}) x WHERE a=1", [(False, True)]),
    ("SELECT a FROM t{} UNION SELECT a FROM t WHERE b=1", [(False, True)]), ("DELETE FROM t{}; SELECT 1 FROM t", [(False, True)]),
    (f"INSERT INTO {T} (a) (SELECT a FROM u {{}})", [(False, True)]), (f"INSERT INTO {T} (a) SELECT a FROM u {{}}", [(False, True)]),
    (f"INSERT INTO {T} (a) (SELECT a FROM u WHERE b=1 {{}})", []),
    (f"DELETE FROM {T} \ue000{{}}\ue001", [(False, True)]), (f"UPDATE {T} SET a=b FROM x.y {{}}", [(False, True)]),
]  # fmt: skip


@pytest.mark.parametrize("text, said", LOOSE, ids=[one for one, _said in LOOSE])
def test_which_holes_go_on_with_a_statement(text: str, said: list[tuple[bool, bool]]) -> None:
    assert [(one.sets, one.rows) for one in loose(text)] == said


@pytest.mark.parametrize("text, rows, columns", [
    (f"UPDATE {T} SET status=:s WHERE id=:id", False, False), (f"UPDATE {T} SET status=:s", False, False),
    (f"UPDATE {T} SET status=:s {{}}", True, True), (f"UPDATE {T} SET status=:s, {{}}", True, True),
    (f"UPDATE {T} SET status=:s {{}} WHERE id=:id", False, True), (f"DELETE FROM {T} {{}}", True, False),
    (f"UPDATE {T} SET status={{}} WHERE id=:id", False, False), (f"SELECT a FROM (SELECT a FROM {T} {{}}) x", True, False),
    (f"UPDATE {T} SET status=:s FROM x.y {{}}", True, False),
])  # fmt: skip
def test_what_goes_on_is_said_to_be_left_out_of_the_rows_and_of_the_columns(text: str, rows: bool, columns: bool) -> None:
    assert (bool(_where_read(text, False)[1]), bool(unread_columns(text))) == (rows, columns)
