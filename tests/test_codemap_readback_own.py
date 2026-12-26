"""panda.readback._Judge._own: what a write-back rests on where its value is read off an object (R2053, R2163 3), each
word of the rule by itself.  The whole of it, on PanDA's three defs, is test_codemap_readback's."""

import ast
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core import closing, pathcond
from bamboo.codemap.core.census import ASSUMED, CALLERS_SEEN, HOLDS
from bamboo.codemap.core.corpus import read_modules, span_of
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import Module, SiteKey, Span
from bamboo.codemap.core.models import ReadBack
from bamboo.codemap.panda import readback
from bamboo.codemap.panda.bindfills import Fill
from bamboo.codemap.sql.keys import ColumnKey, StatementKey, TableKey, digest
from bamboo.codemap.sql.statement import read_statement
from bamboo.codemap.sql.text import REPEAT_CLOSE, REPEAT_OPEN
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")
SOURCE = """class Module:
    def arm(self, task):
        store(task.status)

    def run(self, rows):
        for row in rows:
            task = self.read(row)
            self.arm(task)

    def other(self):
        self.arm(self.held)
"""
RUN, OTHER = (M.path, 8), (M.path, 11)
SEEN = (CALLERS_SEEN, HOLDS)
KEYED = next(one for one in closing.rules() if closing.is_assumption(one.name) and one.key is not None)


def _own(value: str = "task.status", at: tuple[int, ...] = (8,),
         read_at: Optional[set[tuple[str, int]]] = None, complete: bool = True,
         closed_by: tuple[str, ...] = (), premises: tuple[str, ...] = (), launched: bool = False,
         made: bool = True, kept_by_none: bool = True) -> Optional[set[tuple[str, str]]]:  # fmt: skip
    """What the store in ``arm`` rests on.  *value*: what it stores; *at*: the lines of the calls into arm that the list holds; *read_at*: the calls at which the value was read, those
    of the list where not said."""
    index = read_modules([(M, SOURCE.encode())])
    flow = FlowView(index)
    nodes = list(ast.walk(index.trees[M]))
    (store,) = [one for one in nodes if isinstance(one, ast.Expr) and ast.unparse(one) == "store(task.status)"]
    calls = [one for one in nodes if isinstance(one, ast.Call) and one.lineno in at and "arm" in ast.unparse(one.func)]
    listed = [SimpleNamespace(launched=launched, via="instance", site=SimpleNamespace(
        site=SiteKey(span_of(M, one), "call"))) for one in calls]  # fmt: skip
    callers = SimpleNamespace(complete=complete, closed_by=closed_by, premises=premises, calls=listed)
    owned: Any = SimpleNamespace(flow=flow, sites=SimpleNamespace(callers_of=lambda _def: callers),
                                 made_and_kept=lambda _name, _at: made, kept_by_none=lambda _name, _at: kept_by_none)
    point = readback._Point(M.path, ast.parse("def arm(): pass").body[0], store)  # type: ignore[arg-type]
    seen = {(M.path, line) for line in at} if read_at is None else read_at
    return object.__new__(readback._Judge)._own(owned, point, ast.parse(value, mode="eval").body, seen)


def test_a_parameter_rests_on_the_callers_being_every_one():
    assert _own() == {SEEN}


def test_the_column_s_own_value_in_a_name_rests_on_nothing():
    """A string or a number of the row (``varMap[":frozenTime"] = frozenTime``): nobody changes it in place."""
    assert _own("status", read_at=set(), made=False, kept_by_none=False, complete=False) == set()


def test_a_name_whose_value_the_callers_read_rests_on_their_being_every_one():
    """No object is asked for; the calls are, as a field's."""
    assert _own("status", made=False, kept_by_none=False) == {SEEN}
    assert _own("status", closed_by=(KEYED.name,)) == {SEEN, (KEYED.key, ASSUMED)}


@pytest.mark.parametrize("how", [
    {"complete": False}, {"premises": ("callers-as-the-dump-has-them",)}, {"launched": True},
    {"at": (8, 11), "read_at": {RUN}}, {"read_at": {RUN, OTHER}},
])  # fmt: skip
def test_a_name_whose_callers_may_be_missed_leaves_the_run_unsaid(how: dict[str, Any]):
    assert _own("status", **how) is None


def test_an_object_of_the_arm_s_own_def_is_made_there_or_not_shown():
    assert _own(read_at=set(), complete=False) == set()
    assert _own(read_at=set(), made=False) is None


@pytest.mark.parametrize("how", [
    {"value": "self.task.status"}, {"value": "tasks[0].status"},  # an object of an object, an element's
    {"value": "row['status']"}, {"value": "values[0]"}, {"value": "f(task)"},  # an element: another may set it
    {"kept_by_none": False},  # the arm's def keeps it, or binds the name to something else
    {"complete": False},  # a caller may be missed
    {"made": False},  # a caller's own object it is not
    {"launched": True},  # another thread holds it at the same time
    {"at": (8, 11)},  # a caller hands what is no name
    {"at": (8,), "read_at": {RUN, OTHER}},  # the value was read at a call that the list does not hold
    {"at": (8, 11), "read_at": {RUN}},
    {"premises": ("callers-as-the-dump-has-them",)},  # the list rests on what no one reads here
])  # fmt: skip
def test_an_object_that_another_may_hold_leaves_the_run_unsaid(how: dict[str, Any]):
    assert _own(**how) is None


def test_the_assumptions_that_closed_the_callers_list_are_told_and_one_without_a_key_withholds():
    rules = [one for one in closing.rules() if closing.is_assumption(one.name)]
    keyed = next(one for one in rules if one.key is not None)
    assert _own(closed_by=(keyed.name,)) == {SEEN, (keyed.key, ASSUMED)}
    bare = next(one for one in rules if one.key is None)
    assert _own(closed_by=(keyed.name, bare.name)) is None
    python = next(one for one in closing.rules() if not closing.is_assumption(one.name))
    assert _own(closed_by=(python.name,)) == {SEEN}  # Python guarantees it: nothing to tell


def _given(*texts: str) -> list[tuple[str, str]]:
    """The columns that a run of any of *texts* gives one bind, with the bind."""
    site = SiteKey(Span(M, 1, 0, 1, 1), "call")
    stated = [read_statement(StatementKey(site, digest(one)), one, (), lambda _column: None) for one in texts]
    filling: Any = SimpleNamespace(statements_at=lambda _site: stated)
    return [(f"{column.table.name}.{column.column}", bind) for column, bind in readback._given(filling, site)]


SET = "UPDATE s.T SET status=:status WHERE ID=:ID"


def test_a_column_that_every_text_gives_the_one_bind_is_given_it():
    assert _given(SET, SET + " AND n=:n") == [("t.status", ":status")]
    assert _given(SET, "UPDATE s.T SET n=:n WHERE ID=:ID") == [("t.status", ":status"), ("t.n", ":n")]


@pytest.mark.parametrize("texts", [
    (SET, SET.replace("=:status", "=:other")),  # two binds
    (SET, SET.replace("=:status", "='done'")), (SET.replace("=:status", "=NULL"),),  # no bind
    ("INSERT INTO s.T (status) VALUES (:status)",),  # a row made, not one left as it was
    (SET, "INSERT INTO s.T (status) VALUES (:status)"),
    (f"UPDATE s.T SET n=:n{REPEAT_OPEN},status=:status{REPEAT_CLOSE} WHERE ID=:ID",),  # a part that some runs leave out
])
def test_a_column_given_anything_else_by_a_text_is_not_said(texts: tuple[str, ...]):
    assert "t.status" not in dict(_given(*texts))


RUN_SOURCE = """class Module:
    def run(self, task):
        varMap = {}
        varMap[":status"] = task.status
        self.cur.execute(sql, varMap)
"""
UPDATE = "UPDATE s.T SET status=:status WHERE ID=:ID"
BACK = ReadBack(reads=["r"], column="t.status", keys=["k"], locked=True, between=[])


def _write_back(monkeypatch: pytest.MonkeyPatch, value: str = "task.status", key: bool = False,
                back: Optional[ReadBack] = BACK) -> Optional[readback.WriteBack]:  # fmt: skip
    """What is said of the run in ``run``, whose one store hands *value*, *key* computed at run time or not, and whose
    value is read back as *back*."""
    source = RUN_SOURCE.replace("task.status", value)
    tree = read_modules([(M, source.encode())]).trees[M]
    pathcond.attach_parents(tree)
    nodes = list(ast.walk(tree))
    (call,) = [one for one in nodes if isinstance(one, ast.Call) and ast.unparse(one.func) == "self.cur.execute"]
    (store,) = [one for one in nodes if isinstance(one, ast.Assign) and isinstance(one.targets[0], ast.Subscript)]
    judge: Any = object.__new__(readback._Judge)
    judge.trees, judge._nodes = {M.path: tree}, {}
    site, at = SiteKey(span_of(M, call), "call"), span_of(M, store)
    fill = Fill(span_of(M, store.value), at, at if key else None)
    judge._stores = lambda _filling, _site, _bind: ([fill], ((CALLERS_SEEN, HOLDS),))
    judge._back = lambda *_given: (back, set()) if back is not None else None
    judge._own = lambda *_given: {("own", ASSUMED)}
    judge._read_site = lambda _name: site
    monkeypatch.setattr(readback.sql, "executions", lambda _func: [SimpleNamespace(call=call, sql=UPDATE)])
    column = ColumnKey(TableKey("t"), "status")
    return judge._write_back(None, None, site, column, ":status")


def test_a_run_whose_one_store_is_read_back_says_what_it_rests_on(monkeypatch: pytest.MonkeyPatch):
    found = _write_back(monkeypatch)
    assert found is not None and found.premises == tuple(sorted((SEEN, ("own", ASSUMED))))


@pytest.mark.parametrize("how", [
    {"key": True},  # what it is stored under is not known
    {"value": "str(task.status)"}, {"value": "task['status']"}, {"value": "'done'"},  # made of the value, or none
    {"back": None}, {"back": BACK.model_copy(update={"locked": False})},
    {"back": BACK.model_copy(update={"between": ["x"]})},
    {"back": BACK.model_copy(update={"column": "t.oldstatus"})},  # the column's own value is what leaves it as it was
    {"back": BACK.model_copy(update={"column": "u.status"})},
])  # fmt: skip
def test_a_store_that_hands_anything_else_leaves_the_run_unsaid(monkeypatch: pytest.MonkeyPatch, how: dict[str, Any]):
    assert _write_back(monkeypatch, **how) is None


def _called(complete: bool = True, launched: bool = False, known: bool = True) -> Optional[list[str]]:
    one = SimpleNamespace(launched=launched, site=SimpleNamespace(site=SiteKey(Span(M, 8, 0, 8, 1), "call")))
    owned: Any = SimpleNamespace(flow=None, sites=SimpleNamespace(
        callers_of=lambda _def: SimpleNamespace(complete=complete, calls=[one, one])))  # fmt: skip
    judge: Any = object.__new__(readback._Judge)
    judge._def_of = lambda _flow, _point: "def" if known else None
    return judge._calls_to(owned, None, "task")


def test_the_calls_that_hand_a_parameter_are_said_only_where_they_are_every_one():
    assert _called() == [f"{M.path}:8"]
    assert _called(complete=False) is None and _called(launched=True) is None and _called(known=False) is None
