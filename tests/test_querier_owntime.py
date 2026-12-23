"""The time a def takes for itself, stored twice on some ways and once on every one (bamboo.querier.owntime, design
3.15.142), over the map's flow view of small modules; the store records are faces made off the same source."""

from __future__ import annotations

import ast
import datetime
import textwrap
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core.corpus import read_modules, span_of
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import DefKey, Module, SiteKey
from bamboo.codemap.sql import keys as K
from bamboo.querier.owntime import OwnTime, OwnTimes, shown_at
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")
STORES = """\
now = clock()
if x:
    task.at = now - datetime.timedelta(hours=1)
else:
    task.at = now
if task.status != x:
    task.changed = now
self.cur.execute(S, task.binds())
"""
CLASS = """\
def __init__(self):
    self.put("changed", None)

def copy(self, other):
    self.put("changed", getattr(other, "changed"))

def take(self, other):
    value = getattr(other, "changed")
    self.put("changed", value)
"""


class Small:
    """A def ``f`` with *body*, whose one run flushes what is stored in ``task``; and a class's own stores by name."""

    def __init__(self, body: str = STORES, own: str = CLASS, complete: bool = True, elsewhere: str = "") -> None:
        source = "class P:\n    def f(self, task, x, datetime, clock):\n" + textwrap.indent(body, " " * 8)
        source += "\nclass Task:\n" + textwrap.indent(own, " " * 4) + "\ndef g(task, clock):\n" + textwrap.indent(
            elsewhere or "pass\n", " " * 4)  # fmt: skip
        index = read_modules([(M, source.encode())])
        self.flow, self.lines = FlowView(index), source.splitlines()
        nodes = list(ast.walk(index.trees[M]))
        calls = [one for one in nodes if isinstance(one, ast.Call)]
        self.run = next((SiteKey(span_of(M, one), "call") for one in calls if "execute" in ast.unparse(one.func)))
        flushed = (SimpleNamespace(statement=SimpleNamespace(site=self.run)),)
        writes: list[Any] = []
        for node in nodes:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute):
                span = span_of(M, node)
                scope = self.flow.function_of(self.flow.statement_of(span))
                writes.append(self._store(span, scope, "assign", node.targets[0].attr, node.value,
                                          flushed if scope == DefKey(M, "P.f") else ()))  # fmt: skip
            elif isinstance(node, ast.Call) and ast.unparse(node.func).endswith(".put"):
                site = SiteKey(span_of(M, node), "call")
                scope = self.flow.function_of(self.flow.statement_of(site.span))
                writes.append(self._store(site, scope, "setattr", ast.literal_eval(node.args[0]), node.args[1],
                                          flushed if scope == DefKey(M, "P.f") else ()))  # fmt: skip
        writers = lambda attribute: SimpleNamespace(  # noqa: E731
            writes=[one for one in writes if one.attribute == attribute], complete=complete, premises=("walked",),
            assumed=(("typed", "assumed"),))  # fmt: skip
        self.pin: Any = SimpleNamespace(
            flow=self.flow, writes=SimpleNamespace(writes=writes, writers_of=writers),
            columns_of=lambda attribute: (_column(attribute),))  # fmt: skip

    def _store(self, site: Any, scope: Any, kind: str, name: str, value: ast.expr, flushed: Any) -> Any:
        said = SimpleNamespace(value=self.flow.expr_of(span_of(M, value)))
        return SimpleNamespace(site=site, scope=scope, statement=None, kind=kind, attribute=name, value=said, persisted_by=flushed)

    def marks(self) -> list[tuple[str, str, str]]:
        return [(self.lines[one.mark.line - 1].strip(), one.column.column, one.beside.column)
                for one in OwnTimes(self.pin).of(self.run)]  # fmt: skip


def _column(name: str) -> K.ColumnKey:
    return K.ColumnKey(K.TableKey("tasks"), name)


def test_a_store_of_the_defs_own_time_beside_one_on_every_way_is_a_mark() -> None:
    """updateTask_JEDI: the time less an hour, on one way, is not the time."""
    small = Small()
    assert small.marks() == [("task.changed = now", "changed", "at")]
    (mark,) = OwnTimes(small.pin).of(small.run)
    assert mark.rests == (("walked", "holds"), ("typed", "assumed"))


ALWAYS = "    task.at = now - datetime.timedelta(hours=1)\nelse:\n    task.at = now\n"


@pytest.mark.parametrize(("old", "new"), [
    ("else:\n    task.at = now\n", ""),  # on some way the column keeps what the object came with
    (ALWAYS, "    task.at = now - datetime.timedelta(hours=1)\nelse:\n    task.at = now - datetime.timedelta(hours=2)\n"),
    ("now - datetime.timedelta(hours=1)", "now - datetime.timedelta(hours=0)"),
    ("now - datetime.timedelta(hours=1)", "now - datetime.timedelta(hours=1, minutes=-60)"),
    ("now - datetime.timedelta(hours=1)", "now - x"), ("now - datetime.timedelta(hours=1)", "x"),
    ("now - datetime.timedelta(hours=1)", "now * 2"), ("now - datetime.timedelta(hours=1)", "x - datetime.timedelta(hours=1)"),
    ("now = clock()\n", "now = x\n"), ("now = clock()\n", "now = clock(x)\n"), ("now = clock()\n", "now = 3\n"),
    ("now = clock()\n", "if x:\n    now = clock()\nelse:\n    now = clock()\n"),
    ("now = clock()\n", "now = task\nif x:\n    now = clock()\n"),
    ("    task.changed = now\n", "    now = clock()\n    task.changed = now\n"),  # another time than the one beside
    ("    task.changed = now\n", "    task.changed = now\nelse:\n    task.changed = now\n"),  # two stores: which ran?
    ("    task.changed = now\n", "    task.changed = x\n"),
    ("    task.changed = now\n", "    task.put(\"changed\", now)\n"),
    ("if task.status != x:\n", "task.put(\"at\", x)\nif task.status != x:\n"),  # what the column holds then is not known
    # stored on every way, the column is beside itself alone
    ("if x:\n    task.at = now - datetime.timedelta(hours=1)\nelse:\n    task.at = now\nif task.status != x:\n    task.changed",
     "task.changed"),
])  # fmt: skip
def test_what_does_not_say_that_the_two_are_one_time_of_the_run_is_no_mark(old: str, new: str) -> None:
    assert STORES.count(old) == 1
    assert Small(STORES.replace(old, new)).marks() == []


@pytest.mark.parametrize("own", [
    CLASS.replace("None", "clock()"), CLASS.replace('getattr(other, "changed"))', 'read(other, "changed"))'),
    CLASS.replace('value = getattr(other, "changed")', "value = other"),
    CLASS.replace('value = getattr(other, "changed")', 'value = other\n    if other:\n        value = getattr(other, "changed")'),
    CLASS.replace('value = getattr(other, "changed")', 'value = getattr(other, "changed")\n    if other:\n        value = other'),
    "def put_all(self, getattr):\n    self.put(\"changed\", getattr(self, 1))\n",
])  # fmt: skip
def test_a_store_by_name_that_may_give_a_time_of_its_own_leaves_no_mark(own: str) -> None:
    assert own != CLASS and Small(own=own).marks() == []


def test_another_plain_store_or_a_list_that_is_not_whole_leaves_no_mark() -> None:
    assert Small(elsewhere="task.changed = clock()\n").marks() == []
    assert Small(elsewhere="task.at = clock()\n").marks() != []  # the other column's is of no matter: the two are equal
    assert Small(complete=False).marks() == []


def test_a_store_that_the_write_does_not_flush_is_no_mark() -> None:
    small = Small()
    for one in small.pin.writes.writes:
        one.persisted_by = ()
    assert small.marks() == []


T = datetime.datetime(2026, 12, 2, 9, 0, 0, 123456)


@pytest.mark.parametrize(("changed", "at", "taken"), [
    (T, T, T), (T, T - datetime.timedelta(hours=1), None),  # setOldModTime: the way is not shown
    (T, T.replace(microsecond=123457), None), (T, None, None), (None, None, None), (None, T, None),
    (T.replace(microsecond=0), T.replace(microsecond=0), None),  # a time cut to the second may be equal by chance
    ("a text", "a text", None),
])  # fmt: skip
def test_a_line_shows_the_time_where_both_columns_give_the_same_to_the_microsecond(
        changed: Any, at: Any, taken: Optional[datetime.datetime]) -> None:  # fmt: skip
    mark: Any = OwnTime(None, _column("changed"), _column("at"), ())  # type: ignore[arg-type]
    written = {_column(name): value for name, value in (("changed", changed), ("at", at)) if value is not None}
    assert shown_at(mark, written) == taken
