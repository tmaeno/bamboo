"""Which column says when a class's row was made (bamboo.codemap.panda.creation; M9 stage 4a)."""

from __future__ import annotations

import ast
from dataclasses import replace
from typing import Any, Optional

import pytest

import bamboo.codemap.panda  # noqa: F401  -- sets the SQL dialect, as the build does
from bamboo.codemap.core import expr as E
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.keys import AttributeKey, DefKey, SiteKey
from bamboo.codemap.panda import writes as W
from bamboo.codemap.panda.creation import created
from bamboo.codemap.sql.keys import ColumnKey, TableKey
from tests.test_panda_bindfills import NEW, RUN, M, _build

INSERT = "INSERT INTO t (a,x) VALUES (:a,:x)"
UPDATE = "UPDATE t SET x=:x WHERE a=:a"
SPEC = DefKey(M, "Row")
COLUMN = ColumnKey(TableKey("t"), "x")
NOW = "varMap[':x'] = naive_utcnow()\n"


def _created(writes: list[W.Write], fills: Any) -> dict[str, list[str]]:
    return created(writes, {"t": "Row"}, {"Row": ["X", "other"], "Gone": ["X"]}, fills)


def _sql(statement: Any, value: Optional[W.WriteValue] = None) -> W.Write:
    return W.Write(statement.key.site, DefKey(M, "P.f"), None, None, statement.op,
                   value or W.WriteValue("runtime", bind=":x"), columns=(COLUMN,), statement=statement.key)  # fmt: skip


def _by_bind(body: str, text: str = INSERT) -> bool:
    fills, asked, _ = _build(body, text=text)
    return bool(_created([_sql(asked[-1])], fills))


@pytest.mark.parametrize(("body", "is_it"), [
    (NEW + NOW + RUN, True), ("now = naive_utcnow()\n" + NEW + "varMap[':x'] = now\n" + RUN, True),
    (NEW + "varMap[':x'] = datetime.datetime.utcnow()\nif given:\n    " + NOW + RUN, True),
    (NEW + "varMap[':x'] = naive_utcnow() - datetime.timedelta(hours=1)\n" + RUN, False),
    (NEW + "varMap[':x'] = a\n" + RUN, False), (NEW + "varMap[':x'] = None\n" + RUN, False),
    (NEW + NOW + "if given:\n    varMap[':x'] = a\n" + RUN, False),
    (NEW + "varMap[':a'] = naive_utcnow()\n" + RUN, False),  # no store fills the bind: not read
])  # fmt: skip
def test_a_statement_that_makes_the_row_by_what_fills_its_bind(body: str, is_it: bool) -> None:
    assert _by_bind(body) is is_it


def test_a_statement_that_changes_the_row_puts_no_time_it_was_made() -> None:
    assert _by_bind(NEW + NOW + RUN, UPDATE) is False


CLOCK = W.WriteValue("runtime", clock="db")


@pytest.mark.parametrize(("values", "is_it"), [
    ([CLOCK], True), ([CLOCK, CLOCK], True),
    ([W.WriteValue("runtime", clock="db", offset=E.Constant(1, "int"))], False),
    ([W.WriteValue("literal", E.Constant("0", "str"))], False), ([CLOCK, W.WriteValue("literal", E.Constant("0", "str"))], False),
    # what the text does not show says nothing, for or against
    ([W.WriteValue("runtime")], False), ([CLOCK, W.WriteValue("runtime")], True),
])  # fmt: skip
def test_a_statement_s_own_value(values: list[W.WriteValue], is_it: bool) -> None:
    fills, asked, _ = _build(NEW + RUN, text=INSERT)
    assert _created([_sql(asked[-1], one) for one in values], fills) == ({"Row": ["Row.X"]} if is_it else {})


def test_an_update_whose_value_the_text_does_not_show_counts_against_and_one_by_an_unfilled_bind_does_not() -> None:
    makes, asked, _ = _build(NEW + NOW + RUN, text=INSERT)
    made = _sql(asked[-1])
    changed = W.Write(made.site, made.scope, None, None, "update", W.WriteValue("runtime"), columns=(COLUMN,),
                      statement=made.statement)  # fmt: skip
    assert _created([made, changed], makes) == {}
    assert _created([made, replace(changed, kind="copy")], makes) == {"Row": ["Row.X"]}  # INSERT .. SELECT: a row more
    fills, asked, _ = _build(NEW + RUN, text=UPDATE)
    assert _created([_sql(asked[-1], CLOCK)], fills) == {}
    held = _sql(asked[-1])  # valuesMap's: nothing puts the bind in
    assert _created([held, W.Write(held.site, held.scope, None, None, "insert", CLOCK, columns=(COLUMN,),
                                   statement=held.statement)], fills) == {"Row": ["Row.X"]}  # fmt: skip


def _store(body: str, text: str = INSERT, persisted: bool = True, **more: Any) -> tuple[W.Write, Any, Any]:
    """The store ``given.X = ..`` of *body*, written by the statement run after it."""
    fills, asked, _ = _build(body, text=text)
    (stmt,) = [one for one in ast.walk(fills.flow.node_of(DefKey(M, "P.f"))) if isinstance(one, ast.Assign)
               and isinstance(one.targets[0], ast.Attribute)]  # fmt: skip
    entries = (W.PersistedEntry(asked[-1].key),) if persisted else ()
    write = W.Write(span_of(M, stmt), DefKey(M, "P.f"), AttributeKey(more.pop("owner", SPEC), "X"), None, "assign",
                    more.pop("value", W.WriteValue("runtime")), persisted_by=entries, **more)  # fmt: skip
    return write, fills, asked[-1]


AFTER = NEW + RUN


def test_a_store_on_the_object_that_an_insert_writes() -> None:
    for body in ("given.X = naive_utcnow()\n", "now = naive_utcnow()\ngiven.X = now\n"):
        write, fills, statement = _store(body + AFTER)
        assert _created([write], fills) == {"Row": ["Row.X"]}
        assert _created([write, _sql(statement)], fills) == {"Row": ["Row.X"]}  # its bind has what the object held
    for body in ("given.X = a\n", "given.X = naive_utcnow() + a\n", "given.X = None\n"):
        write, fills, _ = _store(body + AFTER)
        assert _created([write], fills) == {}


def test_a_store_that_another_statement_writes_or_none() -> None:
    now = "given.X = naive_utcnow()\n" + AFTER
    changes, fills, _ = _store(now, text=UPDATE)
    assert _created([changes], fills) == {}
    unwritten, fills, statement = _store(now, persisted=False)
    assert _created([unwritten], fills) == {}
    assert _created([unwritten, _sql(statement, CLOCK)], fills) == {"Row": ["Row.X"]}
    other, fills, statement = _store("given.X = a\n" + AFTER, persisted=False)
    assert _created([other, _sql(statement, CLOCK)], fills) == {}


def test_a_store_by_setattr_is_not_read_as_the_time_now() -> None:
    _, fills, statement = _store("given.X = a\n" + "setattr(given, 'X', naive_utcnow())\n" + AFTER)
    (call,) = [one for one in ast.walk(fills.flow.node_of(DefKey(M, "P.f"))) if isinstance(one, ast.Call)
               and ast.unparse(one.func) == "setattr"]  # fmt: skip
    write = W.Write(SiteKey(span_of(M, call), "call"), DefKey(M, "P.f"), AttributeKey(SPEC, "X"), None, "setattr",
                    W.WriteValue("runtime"), persisted_by=(W.PersistedEntry(statement.key),))  # fmt: skip
    assert _created([write, _sql(statement, CLOCK)], fills) == {}


def test_the_clock_the_store_s_value_says_is_taken_with_no_offset() -> None:
    body = "given.X = a\n" + AFTER
    write, fills, _ = _store(body, value=W.WriteValue("runtime", clock="local-utc"))
    assert _created([write], fills) == {"Row": ["Row.X"]}
    write, fills, _ = _store(body, value=W.WriteValue("runtime", clock="local-utc", offset=E.Constant(1, "int")))
    assert _created([write], fills) == {}


def test_what_the_class_does_to_its_own_fields_and_another_classs_store_say_nothing() -> None:
    fills, asked, _ = _build(AFTER, text=INSERT)
    makes = _sql(asked[-1], CLOCK)
    for more in ({"role": "birth"}, {"owner": DefKey(M, "Gone")}):
        write, fills, _ = _store("given.X = None\n" + AFTER, **more)  # type: ignore[arg-type]
        assert _created([write, makes], fills) == {"Row": ["Row.X"]}
