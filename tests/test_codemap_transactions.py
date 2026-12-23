"""Where a function begins and ends its transactions, and the row locks its statements take (panda.transactions)."""

from __future__ import annotations

import ast
import json
from types import SimpleNamespace

from bamboo.codemap.core import pathcond
from bamboo.codemap.core.gitsource import blob_sha
from bamboo.codemap.core.models import (
    KEYS_SCHEMA,
    LOCK_NOWAIT,
    LOCK_SKIP_LOCKED,
    LOCK_WAIT,
    EndWay,
    FunctionTransactions,
    MapFragment,
    SourceModule,
    ThroughEnd,
)
from bamboo.codemap.panda import runs, transactions

PROXY = '''
class Proxy:
    def reactivate(self, vo):
        comment = " /* JediDBProxy.reactivatePendingTasks_JEDI */"
        sqlTL = "SELECT jediTaskID FROM ATLAS_PANDA.JEDI_Tasks WHERE status=:status "
        sqlTU = "UPDATE ATLAS_PANDA.JEDI_Tasks SET status=oldStatus WHERE jediTaskID=:jediTaskID AND status=:oldStatus "
        try:
            self.conn.begin()  # B
            self.cur.execute(sqlTL + comment, {":status": "pending"})  # S
            resList = self.cur.fetchall()
            for (jediTaskID,) in resList:
                self.cur.execute(sqlTU + comment, {":jediTaskID": jediTaskID, ":oldStatus": "pending"})  # U
            if not self._commit():  # C
                raise RuntimeError("Commit error")
            return True
        except Exception:
            self._rollback()  # R
            return False

    def lock(self, jediTaskID):
        sql = "SELECT status FROM ATLAS_PANDA.JEDI_Tasks WHERE jediTaskID=:jediTaskID FOR UPDATE NOWAIT "
        self.cur.execute(sql, {":jediTaskID": jediTaskID})  # N
        sql = "SELECT status FROM ATLAS_PANDA.JEDI_Tasks WHERE jediTaskID=:jediTaskID FOR UPDATE SKIP LOCKED"
        self.cur.execute(sql, {":jediTaskID": jediTaskID})  # K
        sql = "SELECT status FROM ATLAS_PANDA.JEDI_Tasks WHERE jediTaskID=:jediTaskID FOR UPDATE WAIT 10"
        self.cur.execute(sql, {":jediTaskID": jediTaskID})  # W

    def plain(self):
        self.cur.execute("SELECT 1 FROM dual", {})
'''


def _line(marker: str) -> int:
    return next(n for n, text in enumerate(PROXY.split("\n"), 1) if text.endswith(f"# {marker}"))


def test_a_statement_says_the_locks_it_takes_and_the_transaction_holding_them():
    """``reactivatePendingTasks_JEDI`` begins one transaction, runs its select's rows one by one -- each ``UPDATE``
    locking the task's row and waiting where another transaction holds it -- and commits after the last: each lock
    is held until the commit or the rollback.  A ``FOR UPDATE`` says how it waits; a function with neither a
    transaction nor a lock is not listed."""
    module = SourceModule(
        package="pkg", rel_path="pkg/proxy.py", tree=ast.parse(PROXY), source=PROXY, blob_sha=blob_sha(PROXY)
    )
    found = {one.owner: one for one in transactions.read([module])}
    assert sorted(found) == ["pkg/proxy.py::Proxy.lock", "pkg/proxy.py::Proxy.reactivate"]
    reactivate = found["pkg/proxy.py::Proxy.reactivate"]
    begin, commit, rollback = _line("B"), _line("C"), _line("R")
    assert (reactivate.begins, reactivate.commits, reactivate.rollbacks) == ([begin], [commit], [rollback])
    assert [(run.line, run.verb, run.tables, run.lock, run.begins, run.ends) for run in reactivate.runs] == [
        (_line("S"), "select", [], "", [begin], [commit, rollback]),
        (_line("U"), "update", ["JEDI_Tasks"], LOCK_WAIT, [begin], [commit, rollback]),
    ]
    locked = found["pkg/proxy.py::Proxy.lock"]
    assert (locked.begins, locked.commits, locked.rollbacks) == ([], [], [])
    assert [(run.line, run.lock, run.seconds, run.begins, run.ends) for run in locked.runs] == [
        (_line("N"), LOCK_NOWAIT, None, [], []),
        (_line("K"), LOCK_SKIP_LOCKED, None, [], []),
        (_line("W"), LOCK_WAIT, 10, [], []),
    ]


def test_transactions_of_reads_a_fragment_s_record_by_its_owner_and_none_where_the_build_wrote_none():
    """3.15.103 / R1599: panda.view.transactions_of, over a build's or a dump's fragment (MapFragment.transactions)."""
    from bamboo.codemap.panda import view

    owner = "pkg/proxy.py::Proxy.move"
    held = FunctionTransactions(owner=owner, begins=[3], commits=[9], rollbacks=[12])
    fragment = MapFragment(map_id="m", derived_from="v", transactions=[held])
    assert view.transactions_of(fragment, owner) == held
    assert view.transactions_of(fragment, "pkg/proxy.py::Proxy.other") is None
    again = MapFragment.model_validate(fragment.model_dump())  # a dump read back
    assert view.transactions_of(again, owner) == held


# --- the calls that may end a transaction below them (0.45.37; R1864 - R1867) ---------------------------------------


def _proxy(source: str) -> SourceModule:
    return SourceModule(package="pkg", rel_path="pkg/proxy.py", tree=ast.parse(source), source=source,
                        blob_sha=blob_sha(source))  # fmt: skip


def test_a_function_whose_call_may_end_its_transaction_has_a_record_and_a_build_with_no_calls_says_so():
    end = ThroughEnd(line=3, ends=(EndWay(kind="commit", way=("load:9", "_commit:12")),))
    found = {one.owner.rpartition(".")[2]: one for one in transactions.read(
        [_proxy(PROXY)],
        through_of=lambda func: [end] if getattr(func, "name", "") in ("plain", "lock") else [])}  # fmt: skip
    # plain has no end and no lock of its own
    assert (found["plain"].through, found["lock"].through, found["reactivate"].through) == ([end], [end], [])
    assert found["plain"].commits == [] and [run.ends for run in found["plain"].runs] == [[]]
    assert {one.through for one in transactions.read([_proxy(PROXY)])} == {None}


def test_through_of_tells_none_found_from_not_read():
    from bamboo.codemap.panda import view

    end = ThroughEnd(line=3, ends=(EndWay(kind="rollback", way=("load:9",)),), leaves=True)
    held = [FunctionTransactions(owner="p.py::P.a", through=[end]),
            FunctionTransactions(owner="p.py::P.b", commits=[4], through=[])]  # fmt: skip
    fragment = MapFragment(map_id="m", derived_from="v", keys_schema=KEYS_SCHEMA, transactions=held)
    again = MapFragment.model_validate(json.loads(fragment.model_dump_json()))  # a dump read back
    for one in (fragment, again):
        assert [view.through_of(one, f"p.py::P.{name}") for name in "abc"] == [(end,), (), ()]
    for stamp in ("0.45.36", "0.45.37", None):
        older = SimpleNamespace(keys_schema=stamp, transactions=held)
        assert [view.through_of(older, f"p.py::P.{name}") for name in "abc"] == [None, None, None]
    # a 0.45.37 dump, whose record names one kind, is read back too: what it holds beside is the same
    old = {"line": 3, "ends": "commit", "way": ["load:9"], "leaves": True}
    commit = EndWay(kind="commit", way=("load:9",))
    assert ThroughEnd.model_validate(old) == ThroughEnd(line=3, ends=(commit,), leaves=True)
    unread = SimpleNamespace(keys_schema=KEYS_SCHEMA,
                             transactions=[FunctionTransactions(owner="p.py::P.b", commits=[4])])  # fmt: skip
    assert [view.through_of(unread, f"p.py::P.{name}") for name in "abc"] == [None, None, None]


def test_a_recorder_may_end_a_transaction_by_a_call_too():
    end = ThroughEnd(line=3, ends=(EndWay(kind="commit", way=("load:9",)),))
    one = FunctionTransactions
    assert not transactions.may_end(None) and not transactions.may_end(one(owner="f", through=[]))
    assert all(transactions.may_end(held) for held in (
        one(owner="f", through=[end]), one(owner="f", commits=[3], through=[]), one(owner="f", begins=[3], through=[]),
        # ``except: self._rollback()`` in a function called within its caller's transaction
        one(owner="f", rollbacks=[3], through=[]), one(owner="f")))  # fmt: skip


_UNDONE = '''\
class Proxy:
    def f(self, job):
        try:
            self.cur.execute("UPDATE t SET a=1")
            self.kind_of(job)
            if job.done:
                raise RuntimeError("done")
        except Exception:
            self.clean()
            self._rollback()
'''


def _marked(source: str, **marks: object) -> ast.FunctionDef:
    tree = ast.parse(source)
    pathcond.attach_parents(tree)
    for call in ast.walk(tree):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr in marks:
            setattr(call, transactions.MAY_COMMIT, marks[call.func.attr])
    return next(one for one in ast.walk(tree) if isinstance(one, ast.FunctionDef))


def test_a_raise_is_undone_only_where_no_call_before_it_or_in_its_handler_may_commit():
    def undone(**marks: object) -> tuple[bool, bool]:
        """Whether the raise is one its handler rolls back, and one that leaves the UPDATE undone."""
        func = _marked(_UNDONE, **marks)
        assert isinstance(func.body[0], ast.Try)
        rolled = transactions.rolled_back_raises(func)
        return bool(rolled), bool(runs._undone_from(func, [func.body[0].body[0]], []))

    assert undone() == (True, True)
    assert undone(kind_of=True) == (True, False)  # committed before the raise
    assert undone(clean=True) == (False, False)  # committed by the handler, before its rollback
    assert undone(kind_of=transactions.WHERE_LEFT) == (False, False)
