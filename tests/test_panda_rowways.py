"""The ways of a value that end at a column of a row a run read (bamboo.codemap.panda.rowways; M9 stage 4a), and the
returns that a caller's tests leave out (fills)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Optional

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import pathcond
from bamboo.codemap.core.gitsource import blob_sha
from bamboo.codemap.core.models import SourceModule
from bamboo.codemap.panda import fills, sql
from bamboo.codemap.panda.recognizers import sqlwrite
from bamboo.codemap.panda.rowways import RowWays
from tests.codemap_roots import fixture_roots

FILE = "pkg/proxy.py"
SPEC = """\
class Spec:
    attributes = ("ID", "status")

    def pack(self, values):
        for i in range(len(self.attributes)):
            attr = self.attributes[i]
            val = values[i]
            object.__setattr__(self, attr, val)

    def looks(self):
        return self.status == "x"

    def sets(self):
        self.status = "x"
"""
PROXY = """\
from pkg.spec import Spec


def USE(value):
    return None


class Proxy:
    def read(self, key, given):
        skip = False
        spec = None
        self.cur.execute("SELECT ID,status FROM t WHERE ID=:ID", {":ID": key})
        res = self.cur.fetchone()
        if res is None:
            skip = True
            return skip, Spec()
        spec = Spec()
        if given:
            return True, spec
        spec.pack(res)
        if self.late:
            skip = True
        if skip:
            return skip, Spec()
        return skip, spec

    def run(self, key, given):
        skip, spec = self.read(key, given)
        if skip or spec is None:
            return
        self.take(spec)
        USE(spec.status)

    def take(self, spec):
        USE(spec.status)

    def named(self, key):
        self.cur.execute("SELECT ID,status FROM t WHERE ID=:ID", {":ID": key})
        held, status = self.cur.fetchone()
        USE(status)
"""
TEST = "        if skip or spec is None:\n            return\n"


def _asked(tmp_path: Path, function: str, read: str = "spec.status", spec: str = SPEC, proxy: str = PROXY,
           texts: Optional[list[str]] = None) -> tuple[fills.RowHeld, Any]:  # fmt: skip
    """The writes that reach *read* in ``USE(..)`` of *function*, and its ways."""
    root = tmp_path / "pkg"
    root.mkdir(parents=True, exist_ok=True)
    (root / "__init__.py").write_text("")
    modules = []
    for name, text in (("spec", spec), ("proxy", proxy)):
        (root / f"{name}.py").write_text(text)
        parsed = calls_mod.parsed(root / f"{name}.py")
        assert parsed is not None
        modules.append(SourceModule(package="pkg", rel_path=f"pkg/{name}.py", tree=parsed[1], source=text,
                                    blob_sha=blob_sha(text)))  # fmt: skip
    calls = sqlwrite.corpus_calls(modules, fixture_roots({"pkg": root}))
    assert calls is not None
    tree = modules[1].tree
    func = next(one for one in ast.walk(tree) if isinstance(one, ast.FunctionDef) and one.name == function)
    use = next(one for one in ast.walk(func) if isinstance(one, ast.Call) and ast.unparse(one.func) == "USE")
    expr = use.args[0]
    assert ast.unparse(expr) == read

    def runs(_file: str, call: ast.Call) -> list[str]:
        if texts is not None:
            return texts
        return [one.sql for one in sql.executions(pathcond.enclosing_function(call)) if one.call is call]  # type: ignore

    with sql.across_calls(calls):
        return (fills.row_fills(calls, FILE, func, expr, callers=False), RowWays(calls, runs).of(expr, FILE, func))


def _line(text: str, proxy: str = PROXY) -> int:
    return next(number for number, line in enumerate(proxy.splitlines(), 1) if text in line)


def test_a_field_of_an_object_a_callee_packed_and_returned_in_a_tuple(tmp_path: Path) -> None:
    held, ways = _asked(tmp_path, "run")
    assert held.others == () and [one.lineno for one in held.fills[0].returns] == [_line("return skip, spec")]
    (way,) = ways
    assert (way.kind, way.column) == ("rows", "t.status")
    assert way.name == f"rows:{FILE}::read@{_line('self.cur.execute')}"
    assert way.route == [f"{FILE}:{_line('= self.read(')}"]
    assert way.chosen == [f"{FILE}:{held.fills[0].returns[0].lineno}"]


@pytest.mark.parametrize(("test", "is_read"), [
    (TEST, True), ("        if skip:\n            return\n        if spec is None:\n            return\n", True),
    ("        if not (not skip and spec is not None):\n            return\n", True),
    ("", False),  # nothing leaves the other returns out
    ("        if spec is None:\n            return\n", False),
    ("        if skip and spec is None:\n            return\n", False),  # either may be so past it
    ("        if skip == 1 or spec is None:\n            return\n", False),  # no name's own truth
    ("        if not skip or spec is None:\n            return\n", False),
    ("        skip = self.other\n" + TEST, False),  # the name holds something else by the test
])  # fmt: skip
def test_the_returns_that_the_caller_s_tests_leave_out(test: str, is_read: bool, tmp_path: Path) -> None:
    held, ways = _asked(tmp_path, "run", proxy=PROXY.replace(TEST, test))
    assert (ways is not None) is is_read and (not held.others) is is_read


@pytest.mark.parametrize(("was", "now"), [
    ("            skip = True\n            return skip, Spec()\n        spec = Spec()",
     "            skip = self.other\n            return skip, Spec()\n        spec = Spec()"),  # not told what it is
    ("return True, spec", "return False, spec"), ("return True, spec", "return self.other, spec"),
    ("        if skip:\n            return skip, Spec()", "        if key:\n            return skip, Spec()"),
    ("        if skip:\n            return skip, Spec()", "        if skip:\n            skip = given\n            return skip, Spec()"),
])  # fmt: skip
def test_a_return_that_may_be_the_one_is_not_left_out(was: str, now: str, tmp_path: Path) -> None:
    assert PROXY.count(was) == 1
    held, ways = _asked(tmp_path, "run", proxy=PROXY.replace(was, now))
    assert ways is None and held.others


def test_what_the_def_is_handed_is_its_own_way_and_its_callers_are_not_read(tmp_path: Path) -> None:
    _held, ways = _asked(tmp_path, "take")
    assert [(one.kind, one.name, one.steps) for one in ways] == [("parameter", "spec", [".status"])]
    for line, said in (("spec.looks()", True), ("spec.sets()", False), ("spec.ID = 1", True), ("spec.status = 'x'", False),
                       ("self.other(spec)", False), ("spec = self.other", False)):  # fmt: skip
        changed = PROXY.replace("    def take(self, spec):\n", f"    def take(self, spec):\n        {line}\n")
        assert (_asked(tmp_path, "take", proxy=changed)[1] is not None) is said, line


def test_a_change_of_the_object_after_its_row_is_no_column(tmp_path: Path) -> None:
    for line, said in (("spec.looks()", True), ("spec.sets()", False), ("spec.ID = 1", True)):
        changed = PROXY.replace("        spec.pack(res)\n", f"        spec.pack(res)\n        {line}\n")
        assert (_asked(tmp_path, "run", proxy=changed)[1] is not None) is said, line


def test_a_name_takes_the_column_of_its_place(tmp_path: Path) -> None:
    _held, ways = _asked(tmp_path, "named", "status")
    assert [(one.column, one.route, one.chosen) for one in ways] == [("t.status", [], [])]
    computed = PROXY.replace('"SELECT ID,status FROM t WHERE ID=:ID", {":ID": key})\n        held',
                             '"SELECT ID,MAX(status) FROM t WHERE ID=:ID", {":ID": key})\n        held')  # fmt: skip
    assert computed != PROXY and _asked(tmp_path, "named", "status", proxy=computed)[1] is None


@pytest.mark.parametrize("texts", [
    [], ["SELECT status,ID FROM t"], ["SELECT ID FROM t"], ["SELECT ID,status,x FROM t"], ["SELECT ID,MAX(status) FROM t"],
    ["SELECT ID,status FROM t", "SELECT ID,oldStatus FROM t"], ["UPDATE t SET ID=1"],
])  # fmt: skip
def test_a_text_that_selects_anything_but_the_class_s_list_is_no_row_of_it(texts: list[str], tmp_path: Path) -> None:
    assert _asked(tmp_path, "run", texts=texts)[1] is None


def test_each_table_of_the_run_s_texts_is_a_way(tmp_path: Path) -> None:
    _held, ways = _asked(tmp_path, "run", texts=["SELECT ID,status FROM t", "SELECT ID,status FROM u"])
    assert [one.column for one in ways] == ["t.status", "u.status"]


@pytest.mark.parametrize(("was", "now"), [
    ("object.__setattr__(self, attr, val)", "setattr(self, attr, val)"),
    ("object.__setattr__(self, attr, val)", "object.__setattr__(self, attr, str(val))"),
    ("    def looks", "    def __getattribute__(self, name):\n        return object.__getattribute__(self, name)\n\n    def looks"),
    ("    def looks", "    @property\n    def status(self):\n        return 'x'\n\n    def looks"),
    ('("ID", "status")', '("ID", "state")'), ("class Spec:", "class Spec(Unknown):"),
])  # fmt: skip
def test_a_class_that_stores_or_reads_a_field_its_own_way_is_not_read(was: str, now: str, tmp_path: Path) -> None:
    assert _asked(tmp_path, "run", spec=SPEC.replace(was, now))[1] is None


def test_an_object_of_an_object_is_not_read(tmp_path: Path) -> None:
    changed = PROXY.replace("        self.take(spec)\n        USE(spec.status)", "        USE(spec.a.status)")
    assert _asked(tmp_path, "run", "spec.a.status", proxy=changed)[1] is None
    changed = PROXY.replace("    def take(self, spec):\n        USE(spec.status)", "    def take(self, spec):\n        USE(spec.a.status)")
    assert _asked(tmp_path, "take", "spec.a.status", proxy=changed)[1] is None


def test_a_call_whose_list_holds_the_object_leaves_no_return_told(tmp_path: Path) -> None:
    proxy = PROXY + '''
    def one(self, key):
        self.cur.execute("SELECT ID,status FROM t WHERE ID=:ID", {":ID": key})
        res = self.cur.fetchone()
        spec = Spec()
        spec.pack(res)
        return spec

    def many(self, keys):
        found = []
        for key in keys:
            found.append(self.one(key))
        return found

    def each(self, keys):
        for spec in self.many(keys):
            USE(spec.status)
'''
    held, ways = _asked(tmp_path, "each", proxy=proxy)
    (fill,) = held.fills
    assert held.others == () and len(fill.route) == 2 and len(fill.returns) == 1
    (way,) = ways
    assert len(way.route) == 2 and way.chosen == []
