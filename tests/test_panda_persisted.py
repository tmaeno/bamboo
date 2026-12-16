"""persisted_by (panda/persisted.py; M2 step 4, d4 3.2 (a)-(c), R784): from an attribute store to the flushes that
write the object's columns, over the real views."""

from __future__ import annotations

import ast
from types import SimpleNamespace

import pytest

from bamboo.codemap.core.keys import DefKey, Module, SiteKey
from bamboo.codemap.panda import persisted as P
from bamboo.codemap.sql import keys as K

_SOURCE = """\
class JobSpec:
    def valuesMap(self, useSeq=False, onlyChanged=False):
        return {}

    def save(self):
        Proxy().insertNewJob(self)

    def register(self, queue):
        queue.append(self)

    def get_id(self):
        return self.PandaID


class Proxy:
    def insertNewJob(self, job):
        job.VO = "atlas"  # parameter found
        varMap = job.valuesMap(useSeq=False)
        self.cur.execute(SQL_INSERT, varMap)

    def bulk(self, extracted_sqls):
        job = JobSpec()
        job.VO = "atlas"  # bulk
        extracted_sqls["job"] = {"sql": SQL_INSERT, "vars": [job.valuesMap(useSeq=False)]}

    def updateJobs(self, jobs):
        for job in jobs:
            varMap = job.valuesMap(onlyChanged=True)
            self.cur.execute(SQL_UPDATE, varMap)

    def late(self, job):
        varMap = job.valuesMap()
        self.cur.execute(SQL_UPDATE, varMap)
        job.VO = "late"  # parameter

    def snapshot_only(self, box):
        job = JobSpec()
        job.VO = "x"  # snapshot
        box.append(job.valuesMap())

    def updateTask(self):
        task = JobSpec()
        task.status = "done"  # copied
        varMap: dict = {}
        varMap[":id"] = 1
        for k, v in task.valuesMap(onlyChanged=True).items():
            varMap[k] = v
        self.cur.execute(SQL_UPDATE, varMap)

    def updateTaskByUpdate(self):
        task = JobSpec()
        task.status = "done"  # updated
        varMap = {}
        varMap.update(task.valuesMap(onlyChanged=True))
        self.cur.execute(SQL_UPDATE, varMap)

    def copiedElsewhere(self):
        task = JobSpec()
        task.status = "other"  # copied elsewhere
        varMap: dict = {}
        other = {}
        for k, v in task.valuesMap(onlyChanged=True).items():
            other[k] = v
        self.cur.execute(SQL_UPDATE, varMap)


class Flusher:
    def __init__(self, job):
        Proxy().insertNewJob(job)


class Wrapper:
    def __init__(self, job):
        self.job = job


class Holder:
    def set_me(self):
        self.status = "s"  # self


def takes_args(*jobs):
    return None


def make():
    job = JobSpec()
    job.status = "m"  # made, empty
    return None


def daemon():
    job = JobSpec()
    job.status = "x"  # call
    Proxy().insertNewJob(job)


def daemon_list():
    job = JobSpec()
    job.status = "y"  # display
    Proxy().updateJobs([job])


def daemon_append():
    job = JobSpec()
    jobs = []
    jobs.append(job)
    job.status = "z"  # appended
    Proxy().updateJobs(jobs)


def daemon_appended_to_a_parameter(jobs):
    job = JobSpec()
    jobs.append(job)
    job.status = "p"  # a parameter's list
    Proxy().updateJobs(jobs)


def daemon_before():
    job = JobSpec()
    jobs = [job]
    Proxy().updateJobs(jobs)
    job.status = "w"  # handed before


def daemon_returns():
    job = JobSpec()
    job.status = "r"  # returned
    return job


def daemon_keyword():
    job = JobSpec()
    job.status = "k"  # keyword
    Proxy().insertNewJob(job=job)


def daemon_spread():
    job = JobSpec()
    job.status = "q"  # spread
    Proxy().insertNewJob(**job)


def daemon_flusher():
    job = JobSpec()
    job.status = "f"  # constructed
    Flusher(job)


def daemon_wrapper():
    job = JobSpec()
    job.status = "g"  # wrapped
    Wrapper(job)


def daemon_star():
    job = JobSpec()
    job.status = "a"  # star
    takes_args(job)


def daemon_reads():
    job = JobSpec()
    job.status = "b"  # builtin reads
    isinstance(job, JobSpec)
    str(job)
    Proxy().insertNewJob(job)


def daemon_method():
    job = JobSpec()
    job.status = "h"  # method flush
    job.save()


def daemon_method_escape(queue):
    job = JobSpec()
    job.status = "e"  # method escape
    job.register(queue)


def daemon_shared(proxy):
    job = proxy.peek()
    job.status = "c"  # shared


def daemon_loop(n):
    job = JobSpec()
    for i in range(n):
        if i:
            Proxy().insertNewJob(job)
        job.status = "l"  # a later pass


def kill_consumers(job):
    varMap = {":PandaID": job.PandaID}
    Proxy().cur.execute(SQL_UPDATE, varMap)


def daemon_read_back():
    job = JobSpec()
    job.PandaID = 1  # read back by a callee
    kill_consumers(job)


def daemon_method_read_back():
    job = JobSpec()
    job.PandaID = 2  # read back by a method
    return_value = job.get_id()


def daemon_closed(other):
    job = JobSpec()
    job.status = "u"  # closed
    other.save_it(job)
"""


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    from bamboo.codemap.core import calls as calls_mod
    from bamboo.codemap.core import view
    from bamboo.codemap.core.callsites import Builder
    from bamboo.codemap.core.corpus import span_of
    from tests.codemap_roots import FIXTURE, fixture_roots

    root = tmp_path_factory.mktemp("persisted") / "pkg"
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(_SOURCE)
    module = Module(FIXTURE, "pkg/m.py")
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": root}), {}))
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    flow = view.FlowView(calls.index)
    tree = calls.index.trees[module]
    sql, stores = [], {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "execute":
            site = SiteKey(span_of(module, node), "call")
            sql.append(SimpleNamespace(statement=K.StatementKey(site, "1" * 32), site=site, kind="update"))
        if isinstance(node, ast.Dict) and any(getattr(one, "value", None) == "vars" for one in node.keys):
            site = SiteKey(span_of(module, node), "call")  # the deferred run stands at its put (DeferredCall)
            sql.append(SimpleNamespace(statement=K.StatementKey(site, "2" * 32), site=site, kind="insert"))
    lines = _SOURCE.splitlines()
    for func in ast.walk(tree):
        if not isinstance(func, ast.FunctionDef):
            continue
        for stmt in ast.walk(func):
            if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Attribute) and \
                    "  # " in lines[stmt.lineno - 1]:  # fmt: skip
                mark = lines[stmt.lineno - 1].rsplit("# ", 1)[-1]
                held = next((c.name for c in tree.body if isinstance(c, ast.ClassDef) and func in c.body), None)
                scope = DefKey(module, f"{held}.{func.name}" if held else func.name)
                stores[mark] = SimpleNamespace(site=span_of(module, stmt), scope=scope)
    return P.Persisted(flow, sites.calls_from, sql), stores


def test_a_store_is_persisted_by_the_flushes_its_object_reaches_after_it(built) -> None:  # type: ignore[no-untyped-def]
    persisted, stores = built
    said = {mark: persisted.of(write) for mark, write in stores.items()}
    outcome = {mark: (one[0], sorted(one[1].hops)) for mark, one in said.items()}
    assert outcome == {
        "parameter found": (P.FOUND_OPEN, ["in-function"]),  # its caller may flush it again (R789 2)
        "bulk": (P.FOUND, ["bulk-put"]),
        "parameter": (P.PER_CALLER, []),  # no flush here after it: its caller holds it (R789 2), never empty
        "snapshot": (P.OPEN, []),
        "copied": (P.FOUND, ["in-function"]),  # the items of valuesMap copied into the run's dict (R785 2)
        "updated": (P.FOUND, ["in-function"]),
        "copied elsewhere": (P.OPEN, []),  # into a dict no run hands
        "self": (P.SELF_STORE, []),
        "made, empty": (P.EMPTY, []),  # made here, never let out: the one empty
        "call": (P.FOUND, ["call", "in-function"]),
        "display": (P.FOUND, ["call", "in-function"]),
        "appended": (P.FOUND, ["call", "container", "in-function"]),  # appended before the store, handed after
        "a parameter's list": (P.FOUND_OPEN, ["call", "container", "in-function"]),  # its holder may flush it
        "handed before": (P.EMPTY, []),  # the list is handed before the store
        "returned": (P.OPEN, []),
        "keyword": (P.FOUND, ["call", "in-function"]),  # R785 1
        "spread": (P.OPEN, []),
        "constructed": (P.FOUND, ["call", "in-function"]),  # the class's __init__ (R785 3)
        "wrapped": (P.OPEN, []),  # __init__ keeps it in a field
        "star": (P.OPEN, []),
        "builtin reads": (P.FOUND, ["call", "in-function"]),  # isinstance / str only read it (R785 4)
        "method flush": (P.FOUND, ["call", "in-function"]),  # save() hands self on (R789 1)
        "method escape": (P.OPEN, []),  # register() puts self in a list held elsewhere
        "shared": (P.OPEN, []),  # from a call's result (R789 2)
        "a later pass": (P.FOUND, ["a later pass", "call", "in-function"]),  # the flush before it in its loop (R789 3)
        "closed": (P.OPEN, []),  # a method no class defines
        "read back by a callee": (P.OPEN, []),  # its value may reach a bind: never empty (the querier's near-miss)
        "read back by a method": (P.OPEN, []),
    }
    assert said["snapshot"][1].causes == {"a valuesMap snapshot not read as a run (deferred, step 5)"}
    assert said["returned"][1].causes == {"returned"}
    assert said["closed"][1].causes == {"a closed call (no_runtime_methods)"}
    assert said["copied elsewhere"][1].causes == {"a valuesMap snapshot not read as a run (deferred, step 5)"}
    assert said["spread"][1].causes == {"spread by **"}
    assert said["wrapped"][1].causes == {"used in Assign"}
    assert said["star"][1].causes == {"handed to *args / **kwargs"}
    assert said["parameter found"][1].causes == {P.PER_CALLER}
    assert said["shared"][1].causes == {P.SHARED}
    assert said["method escape"][1].causes == {"put in a list held elsewhere"}
    assert said["a parameter's list"][1].causes == {"put in a list held elsewhere"}
    assert said["read back by a callee"][1].causes == {P.READ_BACK}
    assert said["read back by a method"][1].causes == {P.READ_BACK}


def test_a_builtin_reads_only_where_the_module_does_not_bind_its_name(built) -> None:  # type: ignore[no-untyped-def]
    """R785 4's census: a name the module defines, imports, stores or takes as a parameter is no builtin there."""
    persisted, stores = built
    module = stores["call"].site.module
    assert persisted._builtin(module, "isinstance") and persisted._builtin(module, "str")
    tree = ast.parse("import json as len\ndef f(repr):\n    pass\nclass type:\n    pass\nid = 3\n")
    names = ("len", "repr", "type", "id", "hash")
    bound = [name for name in names if any(P._binds(one, name) for one in ast.walk(tree))]
    assert bound == ["len", "repr", "type", "id"]
