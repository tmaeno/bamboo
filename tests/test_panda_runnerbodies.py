"""What the corpus's own statement runners do besides their statement (bamboo.codemap.panda.runnerbodies; R1937)."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.panda import closing, runnerbodies, sql
from bamboo.codemap.panda.plugin import _DatabaseLeaves
from tests.codemap_roots import fixture_roots

_M = """\
import json
import sqlite3
from typing import Any

_kept: list[Any] = []


class WrappedCursor:
    arraysize: int

    def execute(self, sql: str, varMap: Any) -> Any:
        _kept.append(sql)  # left unread on purpose: the rule's text names this class and assumes it

    def fetchall(self) -> list[Any]:
        return []


class WrappedOracleConn:
    def begin(self) -> None:
        pass

    def commit(self) -> None:
        pass


class Spec:
    status: Any

    def touch(self) -> None:
        self.status = 1

    def through(self) -> None:
        self.touch()


class Dumper:
    def __init__(self, cur: Any) -> None:
        self.cursor = cur
        self.rows: list[Any] = []
        self.rows.append(cur)


class BaseModule:
    conn: WrappedOracleConn
    cur: WrappedCursor
    proxies: list[Any]

    def _commit(self) -> bool:
        self.conn.commit()
        return True

    def connect(self) -> None:
        self.dumper = Dumper(self.conn)

    def held(self) -> list[Any]:
        return self.proxies

    def querySQLS(self, sql: str, varMap: dict[str, Any], spec: Spec, res: Any) -> Any:
        self.conn.begin()
        self.cur.arraysize = 10
        self.cur.execute(sql, varMap)
        rows = self.cur.fetchall()
{proxy}
        self.connect()
        self._commit()
        return rows


class Buffer:
    proxy: BaseModule
    cache: dict[str, Any]

    def held(self) -> dict[str, Any]:
        return self.cache

    def querySQL(self, sql: str, varMap: dict[str, Any], spec: Spec) -> Any:
        res = self.proxy.querySQLS(sql, varMap, spec, None)
{buffer}
        return res


def reads(buffer: Buffer, spec: Spec) -> None:
    buffer.querySQL("SELECT status FROM jobsActive4", {}, spec)
"""


def _check(root: Path, proxy: str = "", buffer: str = "") -> int:
    package = root / "pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    bodies = {"{proxy}": proxy, "{buffer}": buffer}
    source = _M
    for place, body in bodies.items():
        source = source.replace(place, textwrap.indent(textwrap.dedent(body) or "pass", " " * 8).rstrip())
    (package / "m.py").write_text(source)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": package}), {}))
    with sql.across_calls(calls):
        built = Builder(calls, calls.index, _DatabaseLeaves(calls), closing.database_rule).build()
        return runnerbodies.check(view.Sites(built, calls.index, unheld={}))


def _refused(root: Path, proxy: str = "", buffer: str = "") -> list[str]:
    with pytest.raises(runnerbodies.RunnerDoesMore) as refused:
        _check(root, proxy, buffer)
    return refused.value.found


def test_a_runner_that_runs_its_statement_and_holds_the_connection_passes(tmp_path: Path) -> None:
    # querySQL, querySQLS, connect, _commit, Dumper.__init__
    assert _check(tmp_path / "bare") == 5
    assert _check(tmp_path / "cursor", buffer="self.proxy.cur.arraysize = 5\n") == 5


def test_the_wrapped_cursor_s_own_execute_is_assumed_and_not_read(tmp_path: Path) -> None:
    """The rule speaks of it by name (panda.closing); the same change by any other runner stops the build."""
    assert "_kept.append(sql)" in _M and _check(tmp_path / "cursor") == 5
    assert "may change _kept" in _refused(tmp_path / "runner", proxy="_kept.append(sql)\n")[0]


@pytest.mark.parametrize("body", [
    # the rows, and what the def made of them
    "out = []\nfor row in rows:\n    out.append(row)\n",
    "held = {}\nheld['a'] = 1\nheld.update(b=2)\n",
    "for (one, data) in rows:\n    got = json.loads(data)\n    got['id'] = one\n",
    "other = rows\nother.append(sql)\nfor row in rows:\n    row['a'] = 1\n",
    "conn = sqlite3.connect(sql)\nconn.row_factory = None\n",
    "self.proxies.append(rows)\nself.proxies[0] = rows\nsetattr(self, sql, rows)\n",
])  # fmt: skip
def test_what_holds_the_connection_and_what_the_runner_made_may_change(tmp_path: Path, body: str) -> None:
    assert _check(tmp_path, proxy=body) == 5


@pytest.mark.parametrize(("body", "what"), [
    ("spec.status = 1\n", "changes spec"),
    ("del spec.status\n", "changes spec"),
    ("setattr(spec, sql, 1)\n", "may change spec"),
    ("varMap[':a'] = 1\n", "changes varMap"),
    ("varMap.update(a=1)\n", "may change varMap"),
    ("_kept.append(sql)\n", "may change _kept"),
    ("_kept[0] = sql\n", "changes _kept"),
    ("Spec.status = 1\n", "changes Spec"),
    ("other = varMap\nother['a'] = 1\n", "changes other"),
    ("other, more = varMap, 1\nother['a'] = 1\n", "changes other"),
    ("other = self.held()\nother.clear()\n", "may change other"),
    ("if varMap is None:\n    varMap = {}\nvarMap['a'] = 1\n", "changes varMap"),
    ("for one in varMap:\n    one['a'] = 1\n", "changes one"),
    ("for one in [varMap]:\n    one['a'] = 1\n", "changes one"),
    ("one = other\nother = one\nother.append(sql)\n", "may change other"),
    ("global _kept\n_kept = []\n", "binds _kept outside itself"),
])  # fmt: skip
def test_a_runner_that_changes_anything_else_stops_the_build(tmp_path: Path, body: str, what: str) -> None:
    line = next(n for n, one in enumerate(_M.splitlines(), 1) if "{proxy}" in one)
    [said] = _refused(tmp_path, proxy=body)
    path, rest = said.split(" ", 1)
    assert path.startswith("pkg/m.py:") and line <= int(path.rpartition(":")[2]) <= line + 3
    assert rest == f"BaseModule.querySQLS: {what}"


def test_an_object_that_holds_no_connection_keeps_its_attributes(tmp_path: Path) -> None:
    for n, body in enumerate(("self.cache = {}\n", "self.cache['a'] = 1\n", "self.cache.clear()\n",
                              "spec.status = 1\n", "other = self.cache\nother['a'] = 1\n")):  # fmt: skip
        [said] = _refused(tmp_path / str(n), buffer=body)
        assert "Buffer.querySQL: " in said and "change" in said


def test_a_statement_of_its_own_and_a_call_not_read_stop_it_and_name_the_runner(tmp_path: Path) -> None:
    [said] = _refused(tmp_path / "own", proxy="self.cur.execute('UPDATE jobsActive4 SET a=1', {})\n")
    # such a runner is followed where it is called (sql.Runner.own), but a runner that hands on to it was closed
    assert said.endswith("BaseModule.querySQLS, run by Buffer.querySQL: a statement of its own")
    [said] = _refused(tmp_path / "open", proxy="res.anything()()\n")
    assert "BaseModule.querySQLS: a call not read (" in said
    # below it, with the runner that reaches it
    [said] = _refused(tmp_path / "below", proxy="spec.through()\n")
    assert said.endswith("Spec.touch, run by BaseModule.querySQLS: changes self")
