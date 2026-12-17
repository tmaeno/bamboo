"""persisted_by (panda/persisted.py; M2 step 4, d4 3.2 (a)-(c), R784): from an attribute store to the flushes that
write the object's columns, over the real views."""

from __future__ import annotations

import ast
from types import SimpleNamespace
from typing import Optional

import pytest

from bamboo.codemap.core.keys import DefKey, Module, SiteKey
from bamboo.codemap.panda import columnmethods as CM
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


def record_history(value):
    varMap = {":status": value}
    Proxy().cur.execute(SQL_HISTORY, varMap)


def daemon_bind_own():
    job = JobSpec()
    job.jobStatus = "b"  # bound to its own column
    varMap = {":jobStatus": job.jobStatus}
    Proxy().cur.execute(SQL_UPDATE, varMap)


def daemon_bind_other():
    job = JobSpec()
    job.status = "o"  # bound to another column
    varMap = {":errorDialog": job.status}
    Proxy().cur.execute(SQL_UPDATE, varMap)


def daemon_bind_no_run(other):
    job = JobSpec()
    job.status = "n"  # a dict no run takes
    d = {":jobStatus": job.status}
    other.keep(d)


def daemon_sql_text():
    job = JobSpec()
    job.jobStatus = "t"  # into the SQL text
    sql = f"UPDATE jobsActive4 SET jobStatus='{job.jobStatus}'"
    Proxy().cur.execute(sql)


def daemon_consumed():
    job = JobSpec()
    job.jobStatus = "v"  # consumed only
    if job.jobStatus == "x":
        tmp_log.debug(f"status {job.jobStatus}")
    previous = job.jobStatus
    return previous == "y"


def daemon_copy_same():
    job = JobSpec()
    job.jobStatus = "s2"  # copied under its own name
    archived = JobSpec()
    archived.jobStatus = job.jobStatus


def daemon_copy_other():
    job = JobSpec()
    job.modificationTime = 1  # copied under another name
    job.stateChangeTime = job.modificationTime


def daemon_recorded():
    job = JobSpec()
    job.status = "r2"  # recorded in a history table
    record_history(job.status)


def daemon_hole():
    job = JobSpec()
    job.jobStatus = "h2"  # into a column-hole run
    varMap = {":jobStatus": job.jobStatus}
    Proxy().cur.execute(SQL_HOLE, varMap)


def daemon_computed_key(k):
    job = JobSpec()
    job.jobStatus = "k2"  # under a computed key
    varMap = {}
    varMap[k] = job.jobStatus
    Proxy().cur.execute(SQL_UPDATE, varMap)


def daemon_dict_helper(other):
    job = JobSpec()
    job.status = "d2"  # the dict also handed to a helper
    varMap = {":errorDialog": job.status}
    other.inspect(varMap)
    Proxy().cur.execute(SQL_UPDATE, varMap)


def daemon_executemany():
    job = JobSpec()
    job.status = "e2"  # the dict appended to an executemany list
    varMaps = []
    varMap = {":errorDialog": job.status}
    varMaps.append(varMap)
    Proxy().cur.executemany(SQL_UPDATE, varMaps)


def daemon_where():
    job = JobSpec()
    job.jobStatus = "w2"  # into a select's WHERE
    varMap = {":jobStatus": job.jobStatus}
    Proxy().cur.execute(SQL_SELECT, varMap)


class Recorder:
    def info(self, value):
        varMap = {":jobStatus": value}
        Proxy().cur.execute(SQL_UPDATE, varMap)


def daemon_bind_expr():
    job = JobSpec()
    job.attemptNr = 2  # bound in an expression
    varMap = {":inc": job.attemptNr}
    Proxy().cur.execute(SQL_UPDATE, varMap)


def daemon_computed_then_get(k):
    job = JobSpec()
    job.status = "g2"  # a computed key read back by get
    varMap = {}
    varMap[k] = job.status
    Proxy().cur.execute(SQL_UPDATE, varMap)
    return varMap.get(":status")


def daemon_keys_only():
    job = JobSpec()
    job.status = "y2"  # the dict's keys only
    varMap = {":errorDialog": job.status}
    for key in varMap:
        tmp_log.debug(key)
    Proxy().cur.execute(SQL_UPDATE, varMap)


def daemon_keys_comprehension():
    job = JobSpec()
    job.status = "y3"  # the dict's keys in a comprehension
    varMap = {":errorDialog": job.status}
    Proxy().cur.execute(SQL_UPDATE, varMap)
    return [key for key in varMap]


def daemon_dict_in_lambda():
    job = JobSpec()
    job.status = "y4"  # the dict in a lambda
    varMap = {":errorDialog": job.status}
    Proxy().cur.execute(SQL_UPDATE, varMap)
    return lambda: len(varMap)


def daemon_dict_in_element():
    job = JobSpec()
    job.status = "y5"  # the dict in a comprehension's element
    varMap = {":errorDialog": job.status}
    Proxy().cur.execute(SQL_UPDATE, varMap)
    return {key: len(varMap) for key in varMap}


def daemon_dict_read_in_element():
    job = JobSpec()
    job.status = "y6"  # the dict read in a comprehension's element
    varMap = {":errorDialog": job.status}
    Proxy().cur.execute(SQL_UPDATE, varMap)
    return [varMap[key] for key in varMap]


def daemon_object_in_lambda():
    job = JobSpec()
    job.status = "z1"  # the object in a lambda
    return lambda: job.valuesMap()


def daemon_local_in_lambda():
    job = JobSpec()
    job.status = "z2"  # a read-back local in a lambda
    value = job.status
    return lambda: value


def readback_getattr_bound(name):
    job = JobSpec()
    job.errorDialog = "c1"  # a computed getattr into A's bind
    varMap = {":errorDialog": getattr(job, name)}
    Proxy().cur.execute(SQL_UPDATE, varMap)


def readback_getattr_other(name):
    job = JobSpec()
    job.status = "c2"  # a computed getattr into another column's bind
    varMap = {":errorDialog": getattr(job, name)}
    Proxy().cur.execute(SQL_UPDATE, varMap)


def flush_override():
    job = JobSpec()
    job.jobParameters = "p"  # 1b: an overridden attribute
    Proxy().cur.execute(SQL_INSERT, job.valuesMap())


def flush_override_side():
    job = JobSpec()
    job.jobParameters = "q"  # 1b: an overridden attribute with its side-table bind
    Proxy().cur.execute(SQL_INSERT, job.valuesMap())
    varMap = {":param": job.jobParameters}
    Proxy().cur.execute(SQL_PARAMS, varMap)


def flush_plain():
    job = JobSpec()
    job.jobStatus = "x"  # 1b: a plain attribute
    Proxy().cur.execute(SQL_INSERT, job.valuesMap())


def flush_zero():
    job = JobSpec()
    job.attemptNr = 1  # 1b: a zero attribute
    Proxy().cur.execute(SQL_INSERT, job.valuesMap())


def flush_limited():
    job = JobSpec()
    job.ddmErrorDiag = "long"  # 1b: a limited attribute
    Proxy().cur.execute(SQL_INSERT, job.valuesMap())


def flush_seq():
    job = JobSpec()
    job.PandaID = 5  # 1b: a seq key under useSeq
    Proxy().cur.execute(SQL_INSERT, job.valuesMap(useSeq=True))


def flush_seq_off():
    job = JobSpec()
    job.PandaID = 6  # 1b: a seq key without useSeq
    Proxy().cur.execute(SQL_INSERT, job.valuesMap(False))


def flush_seq_unread(flag):
    job = JobSpec()
    job.PandaID = 7  # 1b: a seq key under a useSeq not read
    Proxy().cur.execute(SQL_INSERT, job.valuesMap(useSeq=flag))


def flush_excluded():
    job = JobSpec()
    job.lockedby = "me"  # 1b: an excluded attribute under onlyChanged
    Proxy().cur.execute(SQL_UPDATE, job.valuesMap(onlyChanged=True))


def flush_changed():
    job = JobSpec()
    job.jobSubStatus = "y"  # 1b: a plain attribute under onlyChanged
    Proxy().cur.execute(SQL_UPDATE, job.valuesMap(onlyChanged=True))


def flush_computed_name(names):
    job = JobSpec()
    for name in names:
        setattr(job, name, None)  # 1b: a computed-name store
    Proxy().cur.execute(SQL_INSERT, job.valuesMap(useSeq=True))


def flush_not_a_column():
    job = JobSpec()
    job.Files2 = []  # 1b: not a column of the map
    Proxy().cur.execute(SQL_INSERT, job.valuesMap())


def daemon_no_colon():
    job = JobSpec()
    job.errorDialog = "n2"  # bound under a key with no colon
    varMap = {"errorDialog": job.errorDialog}
    Proxy().cur.execute(SQL_UPDATE, varMap)


def daemon_named_like_a_logger():
    job = JobSpec()
    job.jobStatus = "i2"  # a corpus method named info
    Recorder().info(job.jobStatus)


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
    #: the SQL Write a function's run makes with a bind: (bind, column, table)
    binds = {"kill_consumers": (":PandaID", "pandaid", "jobsactive4"),
             "daemon_bind_own": (":jobStatus", "jobstatus", "jobsactive4"),
             "daemon_bind_other": (":errorDialog", "errordialog", "jobsactive4"),
             "record_history": (":status", "status", "jobs_statuslog"),
             "daemon_computed_key": (":jobStatus", "jobstatus", "jobsactive4"),
             "daemon_dict_helper": (":errorDialog", "errordialog", "jobsactive4"),
             "daemon_computed_then_get": (":errorDialog", "errordialog", "jobsactive4"),
             "daemon_keys_only": (":errorDialog", "errordialog", "jobsactive4"),
             "daemon_keys_comprehension": (":errorDialog", "errordialog", "jobsactive4"),
             "daemon_dict_in_lambda": (":errorDialog", "errordialog", "jobsactive4"),
             "daemon_dict_in_element": (":errorDialog", "errordialog", "jobsactive4"),
             "daemon_dict_read_in_element": (":errorDialog", "errordialog", "jobsactive4"),
             "daemon_no_colon": (":errorDialog", "errordialog", "jobsactive4"),
             "flush_override_side": (":param", "jobparameters", "jobparamstable"),
             "readback_getattr_bound": (":errorDialog", "errordialog", "jobsactive4"),
             "readback_getattr_other": (":errorDialog", "errordialog", "jobsactive4"),
             "info": (":jobStatus", "jobstatus", "jobsactive4")}  # fmt: skip
    expressions = {"daemon_bind_expr": ("attemptnr", "jobsactive4", "attemptNr+:inc")}
    selects, holes, runs = {"daemon_where"}, {"daemon_hole"}, []
    for func in ast.walk(tree):
        if not isinstance(func, ast.FunctionDef):
            continue
        for node in ast.walk(func):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "execute":
                site = SiteKey(span_of(module, node), "call")
                runs.append(SimpleNamespace(site=site, complete=True))
                if func.name in selects:
                    continue  # a select: no Write
                bind, column, table = binds.get(func.name, (None, None, None))
                role, table = ("open", "jobsactive4") if func.name in holes else (None, table)
                value = SimpleNamespace(bind=bind)
                if func.name in expressions:  # a value holding a bind in an expression (R803 1)
                    column, table, text = expressions[func.name]
                    value = SimpleNamespace(bind=None, kind="runtime", value=SimpleNamespace(text=text), offset=None)
                sql.append(SimpleNamespace(statement=K.StatementKey(site, "1" * 32), site=site, kind="update",
                                           value=value, role=role,
                                           columns=(SimpleNamespace(column=column),) if column else (),
                                           table=SimpleNamespace(name=table) if table else None))  # fmt: skip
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
                attribute = SimpleNamespace(owner=DefKey(module, "JobSpec"), name=stmt.targets[0].attr)
                stores[mark] = SimpleNamespace(site=span_of(module, stmt), scope=scope, attribute=attribute)
    tables = {"JobSpec": ["jobsActive4"]}
    persisted = P.Persisted(flow, sites.calls_from, sql, tables_of=lambda owner, attr: tables.get(owner.qualname, []),
                            statement_runs=runs)  # fmt: skip
    # without the statement runs, no run reads as whole (R803 4)
    unwhole = P.Persisted(flow, sites.calls_from, sql, tables_of=lambda owner, attr: tables.get(owner.qualname, []))
    persisted.unwhole = unwhole  # type: ignore[attr-defined]
    fresh = P.Persisted(flow, sites.calls_from, sql, tables_of=lambda owner, attr: tables.get(owner.qualname, []),
                        statement_runs=runs)  # fmt: skip
    persisted.fresh = fresh  # type: ignore[attr-defined]

    def make(**given):  # type: ignore[no-untyped-def]
        return P.Persisted(flow, sites.calls_from, sql, statement_runs=runs, **given)

    persisted.make = make  # type: ignore[attr-defined]
    return persisted, stores


def test_a_store_is_persisted_by_the_flushes_its_object_reaches_after_it(built) -> None:  # type: ignore[no-untyped-def]
    persisted, stores = built
    said = {mark: persisted.of(write) for mark, write in stores.items() if not mark.startswith("1b:")}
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
        "read back by a callee": (P.FOUND, ["bind", "call"]),  # the callee binds A's own column: a bind flush (R801)
        "read back by a method": (P.OPEN, []),  # returned by the method: its value's end is not known
        "bound to its own column": (P.FOUND, ["bind"]),  # `UPDATE ... SET jobStatus=:jobStatus`, the value read back
        "bound to another column": (P.EMPTY, []),  # :errorDialog: another column's writer, not A's
        "a dict no run takes": (P.OPEN, []),
        "into the SQL text": (P.OPEN, []),  # an f-string run as the SQL text: never consumed (R801)
        "consumed only": (P.EMPTY, []),  # a test, a log line, a local compared
        "copied under its own name": (P.OPEN, []),  # archived.jobStatus = job.jobStatus
        "copied under another name": (P.EMPTY, []),  # job.stateChangeTime = job.modificationTime
        "recorded in a history table": (P.EMPTY, []),  # jobs_statuslog is no table of JobSpec's
        "into a column-hole run": (P.OPEN, []),  # `SET {key}=:{key}`: the key may name A's column (R802 1)
        "under a computed key": (P.OPEN, []),  # beside a Write on A's column (R802 2)
        "the dict also handed to a helper": (P.OPEN, []),  # another use of the dict (R802 3)
        "the dict appended to an executemany list": (P.OPEN, []),
        "into a select's WHERE": (P.EMPTY, []),  # a run with no Write, read whole: consumed
        "bound in an expression": (P.FOUND, ["bind"]),  # `SET attemptNr=attemptNr+:inc` (R803 1)
        "a computed key read back by get": (P.OPEN, []),  # every get followed after a computed key (R803 2)
        "the dict's keys only": (P.EMPTY, []),  # `for key in varMap` hands out keys (R803 3)
        "the dict's keys in a comprehension": (P.EMPTY, []),  # a first iter runs in the function: keys (R804 1)
        "the dict in a lambda": (P.OPEN, []),  # a nested scope's use is not read (R804 1)
        "the dict in a comprehension's element": (P.OPEN, []),  # the element is a nested scope (R804 1)
        "the dict read in a comprehension's element": (P.OPEN, []),  # `[varMap[k] for k in varMap]` (R804 1)
        "the object in a lambda": (P.OPEN, []),  # its read is not placed: open (R804 1)
        "a read-back local in a lambda": (P.OPEN, []),  # the local's read is not placed: unknown (R804 1)
        "bound under a key with no colon": (P.FOUND, ["bind"]),  # the runner binds `errorDialog` as `:errorDialog`
        "a corpus method named info": (P.FOUND, ["bind"]),  # calls_from before names; a value hand-off (R803 5)
        "a computed getattr into A's bind": (P.FOUND, ["bind"]),  # a name not read may be A's (R830 2)
        "a computed getattr into another column's bind": (P.EMPTY, []),  # followed, and consumed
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
    assert said["read back by a method"][1].causes == {P.READ_BACK}
    assert said["the object in a lambda"][1].causes == {"used in a nested scope"}
    assert said["a read-back local in a lambda"][1].causes == {P.READ_BACK}
    for held in ("a dict no run takes", "into the SQL text", "copied under its own name", "into a column-hole run",
                 "under a computed key", "the dict also handed to a helper",
                 "the dict appended to an executemany list"):  # fmt: skip
        assert said[held][1].causes == {P.READ_BACK}, held
    assert persisted.unwhole.of(stores["bound to its own column"])[0] == P.OPEN  # no run read as whole (R803 4)
    # a callee's summary depends on A's tables: one built for a class of no tables is not reused for JobSpec's store
    store = stores["read back by a callee"]
    other = SimpleNamespace(site=store.site, scope=store.scope,
                            attribute=SimpleNamespace(owner=SimpleNamespace(qualname="Other"), name="PandaID"))
    assert persisted.fresh.of(other)[0] == P.OPEN
    outcome, reached = persisted.fresh.of(store)
    assert (outcome, sorted(reached.hops)) == (P.FOUND, ["bind", "call"])
    lines = _SOURCE.splitlines()
    mark = next(n for n, line in enumerate(lines, 1) if line.endswith("# bound to its own column"))
    run = next(n for n, line in enumerate(lines, 1) if n > mark and "execute(SQL_UPDATE, varMap)" in line)
    assert [one.site.span.line for one in said["bound to its own column"][1].statements] == [run]


def test_a_builtin_reads_only_where_the_module_does_not_bind_its_name(built) -> None:  # type: ignore[no-untyped-def]
    """R785 4's census: a name the module defines, imports, stores or takes as a parameter is no builtin there."""
    persisted, stores = built
    module = stores["call"].site.module
    assert persisted._builtin(module, "isinstance") and persisted._builtin(module, "str")
    tree = ast.parse("import json as len\ndef f(repr):\n    pass\nclass type:\n    pass\nid = 3\n")
    names = ("len", "repr", "type", "id", "hash")
    bound = [name for name in names if any(P._binds(one, name) for one in ast.walk(tree))]
    assert bound == ["len", "repr", "type", "id"]


_EXCLUDED = frozenset({"jobParameters", "metadata", "lockedby"})


def _read(stores_given: bool = True, excluded: Optional[frozenset] = _EXCLUDED,
          gets_given: bool = True) -> CM.ValuesMapRead:  # fmt: skip
    """A ValuesMapRead as the census gives JobSpec's (made up, as the census test's are)."""
    return CM.ValuesMapRead(
        columns=frozenset({"PandaID", "jobStatus", "jobSubStatus", "attemptNr", "ddmErrorDiag", "jobParameters",
                           "metadata", "lockedby"}),
        seq=frozenset({"PandaID"}), skip_unchanged=True, overridden=frozenset({"jobParameters", "metadata"}),
        zero=frozenset({"attemptNr"}), limit=(("ddmErrorDiag", 500),), transforms=(CM.NULL_SENTINEL, CM.TRUNCATE),
        params=("useSeq", "onlyChanged"), defaults=(("useSeq", False), ("onlyChanged", False)),
        excluded=excluded,
        set_transforms=(), stores_given=stores_given, gets_given=gets_given)  # fmt: skip


def _tables(owner, attr):  # type: ignore[no-untyped-def]
    """rows_of's, plus the side table for an attribute JobSpec's valuesMap overrides (the caller's union, R814)."""
    return ["jobsActive4", "jobParamsTable"] if attr in ("jobParameters", "metadata") else ["jobsActive4"]


def test_a_flush_carries_what_the_classs_values_map_carries(built) -> None:  # type: ignore[no-untyped-def]
    """1b (R814 / R815 / R824 - R826): a valuesMap flush is A's only where the class's map carries A; one kept on doubt
    is ``may``; each kept statement carries A's value as stored, transformed (in body order) or unknown."""
    persisted, stores = built
    known = persisted.make(tables_of=_tables, values_map=lambda owner: _read())

    def said(mark, measure=known):  # type: ignore[no-untyped-def]
        outcome, reached = measure.of(stores["1b: " + mark])
        values = sorted(reached.values.values())
        return outcome, sorted(reached.hops), values, bool(reached.may)

    as_none = (P.TRANSFORMED, ("null-sentinel:none",))
    assert said("an overridden attribute") == (P.EMPTY, [], [], False)  # (iii): the flush writes None
    assert said("an overridden attribute with its side-table bind") == (P.FOUND, ["bind"], [(P.UNKNOWN, ())], True)
    assert list(known.of(stores["1b: an overridden attribute with its side-table bind"])[1].why.values()) == ["bind"]
    assert said("a plain attribute") == (P.FOUND, ["in-function"], [as_none], False)
    assert said("a zero attribute") == (P.FOUND, ["in-function"], [(P.TRANSFORMED, ("null-sentinel:zero",))], False)
    limited = (P.TRANSFORMED, ("null-sentinel:none", "truncate:500"))
    assert said("a limited attribute") == (P.FOUND, ["in-function"], [limited], False)
    assert said("a seq key under useSeq") == (P.EMPTY, [], [], False)  # (i): the sequence gives the value
    assert said("a seq key without useSeq") == (P.FOUND, ["in-function"], [as_none], False)
    assert said("a seq key under a useSeq not read") == (P.FOUND, ["in-function"], [as_none], True)
    assert said("an excluded attribute under onlyChanged") == (P.EMPTY, [], [], False)  # (ii): never changed
    assert said("a plain attribute under onlyChanged") == (P.FOUND, ["in-function"], [as_none], True)
    assert said("not a column of the map") == (P.EMPTY, [], [], False)  # (iv)
    # a computed-name setattr: A is the attribute the Write names, not the statement's text (none here)
    from bamboo.codemap.core.corpus import span_of

    line = next(n for n, text in enumerate(_SOURCE.splitlines(), 1) if text.endswith("# 1b: a computed-name store"))
    plain = stores["1b: a plain attribute"]
    module = plain.site.module
    tree = ast.parse(_SOURCE)
    stmt = next(n for n in ast.walk(tree) if isinstance(n, ast.Expr) and n.lineno == line)
    func = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "flush_computed_name")

    def computed(name: str) -> SimpleNamespace:
        return SimpleNamespace(site=span_of(module, stmt), scope=DefKey(module, func.name),
                               attribute=SimpleNamespace(owner=plain.attribute.owner, name=name))  # fmt: skip

    # (the setattr builtin the store is made by closes as builtin_runs_no_corpus_code: open either way)
    outcome, reached = known.of(computed("PandaID"))
    assert (outcome, reached.statements) == (P.OPEN, set())  # (i): a seq key under useSeq, named by the Write
    outcome, reached = known.of(computed("jobStatus"))
    assert (outcome, sorted(reached.values.values())) == (P.FOUND_OPEN, [as_none])
    # the census knows no body: every flush kept, on doubt, its value not known
    unknown = persisted.make(tables_of=_tables, values_map=lambda owner: None)
    assert said("a seq key under useSeq", unknown) == (P.FOUND, ["in-function"], [(P.UNKNOWN, ())], True)
    assert list(unknown.of(stores["1b: a seq key under useSeq"])[1].why.values()) == ["no values-map read"]
    # __setattr__'s body not known (the census gives excluded None): what it stores is not known, and nothing is kept
    # out of the changed set -- no (ii) drop, the flush kept on doubt; a plain flush surely carries A, value unknown
    unset = persisted.make(tables_of=_tables, values_map=lambda owner: _read(stores_given=False, excluded=None))
    assert said("a plain attribute", unset) == (P.FOUND, ["in-function"], [(P.UNKNOWN, ())], False)
    assert list(unset.of(stores["1b: a plain attribute"])[1].why.values()) == ["__setattr__ not known"]
    assert said("an excluded attribute under onlyChanged", unset) == (P.FOUND, ["in-function"], [(P.UNKNOWN, ())],
                                                                      True)  # fmt: skip
    # __getattribute__'s body not known: what valuesMap reads is not known (R835 1)
    unread = persisted.make(tables_of=_tables, values_map=lambda owner: _read(gets_given=False))
    assert said("a plain attribute", unread) == (P.FOUND, ["in-function"], [(P.UNKNOWN, ())], False)
    assert list(unread.of(stores["1b: a plain attribute"])[1].why.values()) == ["__getattribute__ not known"]
