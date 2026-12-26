"""Where each def begins and ends its transactions, by its key and the statements' (M9 stage 2)."""

import ast
import json
from types import SimpleNamespace
from typing import Any

import pytest

from bamboo.codemap.core import pathcond
from bamboo.codemap.core.corpus import read_modules
from bamboo.codemap.core.keys import Module
from bamboo.codemap.core.models import KEYS_SCHEMA, EndWay, ThroughEnd
from bamboo.codemap.panda import defends as D
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")
SOURCE = """class Module:
    def own(self):
        self.conn.begin(); self.cur.execute(sql)
        if not self._commit():
            raise RuntimeError
        self._rollback(); self.conn.rollback()

    def none(self):
        def inner():
            self._commit()
        return self.other()

    def twice(self):
        self._commit()

    def twice(self):
        return 1

    def below(self):
        with self.kept() as one: self.load(self.look())

    async def begins(self):
        self.conn.begin()

    def undoes(self):
        self._rollback()
"""


def _read(below: Any = lambda _def: ()) -> list[D.DefEnds]:
    return D.read(read_modules([(M, SOURCE.encode())]), below)


def _places(some: Any) -> list[tuple[int, int]]:
    return [(one.line, one.col) for one in some]


def test_each_def_has_the_statements_of_its_own_body():
    found = {one.def_.qualname: one for one in _read()}
    own = found["Module.own"]
    assert (_places(own.begins), _places(own.commits), _places(own.rollbacks)) == ([(3, 8)], [(4, 8)], [(6, 8), (6, 26)])
    assert own.commits[0].end_line == 5  # the statement's key, the whole ``if``
    assert "Module.none" not in found  # a def inside it commits, and has its own record
    assert [name for name in found if name.endswith("inner")]


def test_one_kind_alone_is_enough_for_a_record():
    found = {one.def_.qualname: (len(one.begins), len(one.commits), len(one.rollbacks)) for one in _read()}
    assert (found["Module.begins"], found["Module.undoes"], found["Module.twice"]) == ((1, 0, 0), (0, 0, 1), (0, 1, 0))
    assert "Module.below" not in found


def test_two_defs_of_one_name_are_told_apart():
    (one,) = [one for one in _read() if one.def_.qualname == "Module.twice"]
    index = read_modules([(M, SOURCE.encode())])
    same = [key for key in index.records if key.qualname == "Module.twice"]
    assert len(same) == 2 and one.def_ in same and _places(one.commits) == [(14, 8)]


def _below(*calls: tuple[str, bool, tuple[str, ...]]) -> list[D.DefEnds]:
    index = read_modules([(M, SOURCE.encode())])
    pathcond.attach_parents(index.trees[M])
    named = {one.func.attr: one for one in ast.walk(index.trees[M]) if isinstance(one, ast.Call)
             and isinstance(one.func, ast.Attribute) and one.lineno == 20}  # fmt: skip
    ends = [(named[name], ThroughEnd(line=20, leaves=leaves, ends=tuple(EndWay(kind=kind, way=("x",)) for kind in kinds)))
            for name, leaves, kinds in calls]  # fmt: skip
    return [one for one in D.read(index, lambda def_: ends if def_.qualname == "Module.below" else ()) if one.below]


def test_the_calls_of_one_statement_are_together_and_two_statements_of_one_line_apart():
    (one,) = _below(("load", False, ("rollback",)), ("look", False, ("commit",)), ("kept", True, ("rollback",)))
    assert [(_places([two.at])[0], two.kinds, two.leaves) for two in one.below or ()] == [
        ((20, 8), ("rollback",), True), ((20, 33), ("commit", "rollback"), False)]  # fmt: skip


def test_no_call_read_is_said_of_every_def():
    assert {one.below for one in _read(None)} == {None}
    said = {one.def_.qualname for one in _read(None)}
    assert "Module.none" in said and "Module" not in said  # a class runs nothing that a def of it does


def test_the_records_come_back_from_json_and_an_older_dump_is_refused():
    made = [*_read(), *_below(("load", False, ("commit",)), ("kept", True, ("rollback",))), D.DefEnds(_read()[0].def_, below=None)]
    for one in made:
        held = json.loads(json.dumps(D.def_ends_json(one)))
        assert D.def_ends_of(SimpleNamespace(keys_schema=KEYS_SCHEMA, defs=[{}], def_ends=[held])) == {one.def_: one}
    for version in ("0.45.52", "", None):
        with pytest.raises(D.DefEndsMissing):
            D.def_ends_of(SimpleNamespace(keys_schema=version, defs=[{}], def_ends=[]))


def test_a_build_that_read_no_def_does_not_say_that_none_ends_a_transaction():
    assert D.def_ends_of(SimpleNamespace(keys_schema=KEYS_SCHEMA, defs=[{}], def_ends=[])) == {}
    with pytest.raises(D.DefEndsMissing):
        D.def_ends_of(SimpleNamespace(keys_schema=KEYS_SCHEMA, defs=[], def_ends=[]))


@pytest.mark.parametrize("kinds", [(), ("rollback", "commit"), ("begin",)])
def test_an_end_below_is_of_a_known_kind(kinds: tuple[str, ...]):
    (at,) = next(one for one in _read() if one.def_.qualname == "Module.twice").commits
    with pytest.raises(ValueError):
        D.EndBelow(at, kinds)
