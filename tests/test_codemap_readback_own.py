"""panda.readback._Judge._own: what a write-back rests on where its value is read off an object (R2053, R2163 3), each
word of the rule by itself.  The whole of it, on PanDA's three defs, is test_codemap_readback's."""

import ast
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core import closing
from bamboo.codemap.core.census import ASSUMED, CALLERS_SEEN, HOLDS
from bamboo.codemap.core.corpus import read_modules, span_of
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import Module, SiteKey
from bamboo.codemap.panda import readback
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


def _own(value: Optional[str] = "task.status", at: tuple[int, ...] = (8,),
         read_at: Optional[set[tuple[str, int]]] = None, complete: bool = True,
         closed_by: tuple[str, ...] = (), premises: tuple[str, ...] = (), launched: bool = False,
         made: bool = True, kept_by_none: bool = True) -> Optional[set[tuple[str, str]]]:  # fmt: skip
    """What the store in ``arm`` rests on.  *value*: what it stores, None where the reader kept nothing of it;
    *at*: the lines of the calls into arm that the list holds; *read_at*: the calls at which the value was read, those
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
    judge = object.__new__(readback._Judge)
    judge.values = {}
    if value is not None:
        point = readback._Point(M.path, ast.parse("def arm(): pass").body[0], store)  # type: ignore[arg-type]
        seen = {(M.path, line) for line in at} if read_at is None else read_at
        judge.values[store] = (point, ast.parse(value, mode="eval").body, seen)
    return judge._own(owned, store)


def test_a_parameter_rests_on_the_callers_being_every_one():
    assert _own() == {SEEN}


def test_the_column_s_own_value_in_a_name_rests_on_nothing():
    """A string or a number of the row (``varMap[":frozenTime"] = frozenTime``): nobody changes it in place."""
    assert _own("status", made=False, kept_by_none=False, complete=False) == set()


def test_a_store_that_the_reader_kept_nothing_of_is_not_shown():
    assert _own(None) is None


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
