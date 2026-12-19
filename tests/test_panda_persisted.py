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
import copy

from outside_pkg import OutsideBase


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


def part2_setattr():
    job = JobSpec()
    job.jobStatus = "p1"  # 2: an attribute store by setattr
    object.__setattr__(job, "VO", "atlas")
    setattr(job, "VO", "cern")
    Proxy().insertNewJob(job)


def part2_setattr_field(holder):
    job = JobSpec()
    job.jobStatus = "p2"  # 2: put in a field by setattr
    setattr(holder, "job", job)


def part2_getattribute():
    job = JobSpec()
    job.jobStatus = "p3"  # 2: read by object.__getattribute__
    tmp_log.debug(object.__getattribute__(job, "jobStatus"))


def part2_getattribute_other():
    job = JobSpec()
    job.jobStatus = "p4"  # 2: another attribute by object.__getattribute__
    tmp_log.debug(object.__getattribute__(job, "VO"))


def part2_enumerate():
    job = JobSpec()
    jobs = [job]
    job.jobStatus = "p5"  # 2: a loop by enumerate
    for i, one in enumerate(jobs):
        Proxy().insertNewJob(one)


def part2_zip(others):
    job = JobSpec()
    jobs = [job]
    job.jobStatus = "p6"  # 2: a loop by zip
    for other, one in zip(others, jobs):
        Proxy().insertNewJob(one)


def part2_enumerate_whole():
    job = JobSpec()
    jobs = [job]
    job.jobStatus = "p7"  # 2: a loop by enumerate, its items not unpacked
    for pair in enumerate(jobs):
        Proxy().insertNewJob(pair[1])


def part2_copied():
    job = JobSpec()
    job.jobStatus = "p8"  # 2: copied after the store
    other = copy.copy(job)
    Proxy().insertNewJob(other)


def part2_copied_holder():
    job = JobSpec()
    held = copy.copy([job])
    job.jobStatus = "p9"  # 2: a holder copied before the store
    Proxy().updateJobs(held)


class WSpec:
    _limitValue = {}

    def __setattr__(self, name, value):
        if name in self._limitValue:
            value = min(value, self._limitValue[name])
        object.__setattr__(self, name, value)
        self._changedAttrs[name] = value


class OutsideBased(OutsideBase):
    pass


class LeakySpec:
    def __setattr__(self, name, value):
        REGISTRY.append(self)
        object.__setattr__(self, name, value)


def part2_class_setattr(key, val):
    w = WSpec()
    w.harvesterID = 1  # 2: setattr through the class's own __setattr__
    setattr(w, key, val)
    Proxy().insertNewJob(w)


def part2_class_setattr_leaks(key, val):
    w = LeakySpec()
    w.harvesterID = 1  # 2: setattr through a __setattr__ that lets self out
    setattr(w, key, val)
    Proxy().insertNewJob(w)


class StrLeaky:
    def __str__(self):
        REGISTRY.append(self)
        return "x"


class QuietGetter:
    def __getattribute__(self, name):
        return object.__getattribute__(self, name)


def part2_str_leaky():
    s = StrLeaky()
    s.x = 1
    tmp_log.debug(str(s))
    Proxy().insertNewJob(s)


def part2_quiet_getter():
    q = QuietGetter()
    q.x = 1
    tmp_log.debug(getattr(q, "y"))
    Proxy().insertNewJob(q)


class HoldA:
    def hold(self):
        self.status = "a"  # 3: a method store, flushed by its caller


def p3_hold_a():
    h = HoldA()
    h.hold()
    Proxy().insertNewJob(h)


class HoldB:
    def hold(self):
        self.status = "b"  # 3: a method store, one caller flushing, one letting it out


def p3_hold_b_flush():
    h = HoldB()
    h.hold()
    Proxy().insertNewJob(h)


def p3_hold_b_return():
    h = HoldB()
    h.hold()
    return h


class Twice:
    def mark(self):
        self.status = "t"  # 3: two calls in one caller


def p3_twice():
    t = Twice()
    t.mark()
    Proxy().insertNewJob(t)
    t.mark()


class Watched:
    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)
        if name == "jobStatus":
            self.stateChangeTime = 1  # 3: a store in __setattr__


def p3_watched():
    w = Watched()
    w.jobStatus = "x"
    Proxy().insertNewJob(w)


class Built:
    def __init__(self):
        self.status = "new"  # 3: a store in __init__


def p3_built():
    b = Built()
    Proxy().insertNewJob(b)


def p3_built_handed():
    Proxy().insertNewJob(Built())


class Deep:
    def put(self):
        self.status = "d"  # 3: two levels up


def p3_level1(d: Deep):
    d.put()


def p3_level2():
    d = Deep()
    p3_level1(d)
    Proxy().insertNewJob(d)


class Cyc:
    def spin(self):
        self.status = "c"  # 3: a cycle


def p3_cycle(c: Cyc):
    c.spin()
    p3_cycle(c)


def p3_attr_receiver(box):
    box.job.touch_unknown()


class Looped:
    def hold_looped(self):
        self.status = "l"


def p3_looped(items):
    for one in items:
        one.hold_looped()
        Proxy().insertNewJob(one)


def part2_unknown_dunder(name, n):
    job = JobSpec()
    setattr(job, name, None)  # 2u: A unknown, read by object.__getattribute__
    return object.__getattribute__(job, n)


def part2_unknown_getattr(name):
    job = JobSpec()
    setattr(job, name, None)  # 2u: A unknown, read by getattr
    return getattr(job, "VO")


def part2_unknown_plain(name):
    job = JobSpec()
    setattr(job, name, None)  # 2u: A unknown, read as an attribute
    return job.VO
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
    said = {mark: persisted.of(write) for mark, write in stores.items() if not mark.startswith(("1b:", "2:", "3:"))}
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

    # (step 4 part 2: the setattr builtin the store is made by is an attribute store on the object, read as
    # `job.x = v` is -- before, it closed as builtin_runs_no_corpus_code and opened both)
    outcome, reached = known.of(computed("PandaID"))
    assert (outcome, reached.statements, reached.causes) == (P.EMPTY, set(), set())  # (i): the sequence's value
    outcome, reached = known.of(computed("jobStatus"))
    assert (outcome, sorted(reached.values.values()), reached.causes) == (P.FOUND, [as_none], set())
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


def test_part_2_reads_the_outside_calls_by_their_own_rules(built) -> None:  # type: ignore[no-untyped-def]
    """M2 step 4 part 2 (design_part2 d2, R909): object.__setattr__ / setattr on the object are attribute stores on it,
    setattr putting it in a field lets it out; object.__getattribute__ is getattr's read; enumerate / zip in a for's
    iter take the list's items to the target's element; a copy stays a closed call, open (R908); a name the module
    rebinds is not taken."""
    persisted, stores = built
    said = {mark[3:]: persisted.of(write) for mark, write in stores.items() if mark.startswith("2: ")}
    outcome = {mark: (one[0], sorted(one[1].hops)) for mark, one in said.items()}
    assert outcome == {
        "an attribute store by setattr": (P.FOUND, ["call", "in-function"]),
        "put in a field by setattr": (P.OPEN, []),
        "read by object.__getattribute__": (P.EMPTY, []),  # the value ends in a logger
        "another attribute by object.__getattribute__": (P.EMPTY, []),
        "a loop by enumerate": (P.FOUND, ["call", "container", "in-function"]),
        "a loop by zip": (P.FOUND, ["call", "container", "in-function"]),
        "a loop by enumerate, its items not unpacked": (P.OPEN, []),
        "copied after the store": (P.OPEN, []),  # rule 3 dropped (R908): a closed call
        "a holder copied before the store": (P.OPEN, []),  # a shallow copy shares the object
        # setattr(o, n, v) is o.__setattr__(n, v): the class's own, on self (arguments_at shifts o to `name` there)
        "setattr through the class's own __setattr__": (P.FOUND, ["call", "in-function"]),
        "setattr through a __setattr__ that lets self out": (P.FOUND_OPEN, ["call", "in-function"]),
    }
    assert said["setattr through a __setattr__ that lets self out"][1].causes == {"a list the view does not read"}
    assert said["put in a field by setattr"][1].causes == {"put in a field by setattr"}
    assert said["a loop by enumerate, its items not unpacked"][1].causes == {"a loop over the list unpacking its items"}
    assert any(cause.startswith("a closed call") for cause in said["copied after the store"][1].causes)
    # a name the module rebinds is not taken: a second module defining setattr and assigning object (R910 2)
    module = stores["2: an attribute store by setattr"].site.module
    call = ast.parse("setattr(job, 'VO', 1)").body[0].value  # type: ignore[attr-defined]
    dunder = ast.parse("object.__setattr__(job, 'VO', 1)").body[0].value  # type: ignore[attr-defined]
    looped = ast.parse("enumerate(jobs)").body[0].value  # type: ignore[attr-defined]
    assert persisted._rule_name(module, call) == "setattr"
    assert persisted._rule_name(module, dunder) == "object.__setattr__"
    rebound = Module(module.corpus, "pkg/rebound.py")
    trees = persisted.view.index.trees
    trees[rebound] = ast.parse("def setattr(o, n, v):\n    return None\n\n\nobject = None\n")
    try:
        assert persisted._rule_name(rebound, call) is None and persisted._rule_name(rebound, dunder) is None
        assert persisted._rule_name(rebound, looped) == "enumerate"  # a name it does not bind stays Python's own
    finally:
        del trees[rebound]
    # R913 1: a closed outcome passes as object's own __setattr__ only under builtin_runs_no_corpus_code, and only
    # while no class the object may be has an outside base; another closing stays open
    owner = stores["2: an attribute store by setattr"].attribute.owner
    persisted._owner = owner
    try:
        assert persisted._family(owner)[1] is False
        builtin = SimpleNamespace(open=None, closed=SimpleNamespace(name="builtin_runs_no_corpus_code"), targets=())
        other = SimpleNamespace(open=None, closed=SimpleNamespace(name="outside_calls_back_only_handed"), targets=())
        at = SimpleNamespace(span=stores["2: an attribute store by setattr"].site)  # the call a cause is at (v0.45.12)
        assert persisted._on_self(SimpleNamespace(outcomes=[builtin], site=at), True, 0,
                                  builtin_passes=True).causes == set()  # fmt: skip
        assert persisted._on_self(SimpleNamespace(outcomes=[other], site=at), True, 0, builtin_passes=True).causes == {
            "a closed method call (outside_calls_back_only_handed)"}
        outside = DefKey(module, "OutsideBased")
        assert persisted._family(outside) == (frozenset({outside}), True)
        persisted._owner = outside
        closed = persisted._on_self(SimpleNamespace(outcomes=[builtin], site=at), True, 0, builtin_passes=True)
        assert closed.causes == {"a closed method call (builtin_runs_no_corpus_code)"}
    finally:
        persisted._owner = None


def test_a_read_off_the_object_may_be_a_s_where_a_is_not_known(built) -> None:  # type: ignore[no-untyped-def]
    """R910 1: one rule for the three reads of a field (an attribute, getattr, object.__getattribute__) -- a read may
    be A's where A is not known (a Write naming no attribute, a store by a computed name), where its name is computed,
    or by A's own name; its value is then followed (here returned: open).  Before, with A unknown, each passed."""
    persisted, stores = built
    from bamboo.codemap.core.corpus import span_of

    tree = ast.parse(_SOURCE)
    module = stores["2: an attribute store by setattr"].site.module
    said = {}
    for func in (one for one in tree.body if isinstance(one, ast.FunctionDef) and one.name.startswith("part2_unknown")):
        stmt = next(n for n in ast.walk(func) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                    and getattr(n.value.func, "id", None) == "setattr")  # fmt: skip
        store = SimpleNamespace(site=span_of(module, stmt), scope=DefKey(module, func.name), attribute=None)
        outcome, reached = persisted.of(store)
        said[func.name] = (outcome, sorted(reached.causes))
    # (the owner is not known either: the store's own setattr cannot be read as object's __setattr__, R913 1)
    unread = "a closed method call (builtin_runs_no_corpus_code)"
    assert said == {
        "part2_unknown_dunder": (P.OPEN, sorted([unread, P.READ_BACK])),
        "part2_unknown_getattr": (P.OPEN, sorted([unread, P.READ_BACK])),
        "part2_unknown_plain": (P.OPEN, sorted([unread, P.READ_BACK])),
    }


def test_a_builtin_reader_reads_through_its_class_s_own_dunder(built) -> None:  # type: ignore[no-untyped-def]
    """R913 2: str / getattr ... run the object's class's dunders; a corpus class's dunder is read through as a method
    on the object -- __str__ putting self in a list opens the store -- but getattr's __getattribute__ hands back the
    named attribute's value, which getattr's own rule follows by name: its READ_BACK is not added."""
    persisted, stores = built
    from bamboo.codemap.core.corpus import span_of

    tree = ast.parse(_SOURCE)
    module = stores["2: an attribute store by setattr"].site.module
    said = {}
    for name, cls in (("part2_str_leaky", "StrLeaky"), ("part2_quiet_getter", "QuietGetter")):
        func = next(one for one in tree.body if isinstance(one, ast.FunctionDef) and one.name == name)
        stmt = next(n for n in ast.walk(func) if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Attribute))
        store = SimpleNamespace(site=span_of(module, stmt), scope=DefKey(module, name),
                                attribute=SimpleNamespace(owner=DefKey(module, cls), name="x"))  # fmt: skip
        outcome, reached = persisted.of(store)
        said[name] = (outcome, sorted(reached.hops), sorted(reached.causes))
    assert said == {
        "part2_str_leaky": (P.FOUND_OPEN, ["call", "in-function"], ["a list the view does not read"]),
        "part2_quiet_getter": (P.FOUND, ["call", "in-function"], []),
    }


def test_part_3_follows_a_store_on_self_into_each_caller(built) -> None:  # type: ignore[no-untyped-def]
    """M2 step 4 part 3 (design_part3 d1, R927): with Sites.callers_of handed in, a store on self is followed in each
    caller from the call on, hop "caller" -- the union; a callers list with stops adds "callers not all known" (an
    __init__'s dynamic lookup, a __setattr__'s implicit sites: "found, open" at best, R927 3); an attribute store
    running __setattr__ is a site:setattr stop, no caller, and not read as one (R932); a construction through the
    name it is assigned to; two levels up a parameter; a cycle; a caller's object made elsewhere "may be shared"."""
    from bamboo.codemap.core.corpus import span_of
    from bamboo.codemap.core.keys import SiteKey

    persisted, stores = built
    sites = persisted.calls_from.__self__
    tables = {"JobSpec": ["jobsActive4"]}
    p3 = persisted.make(tables_of=lambda owner, attr: tables.get(owner.qualname, []), callers_of=sites.callers_of)
    said = {mark[3:]: p3.of(write) for mark, write in stores.items() if mark.startswith("3: ")}
    outcome = {mark: (one[0], sorted(one[1].hops)) for mark, one in said.items()}
    causes = {mark: sorted(one[1].causes) for mark, one in said.items()}
    assert outcome["a method store, flushed by its caller"] == (P.FOUND, ["call", "caller", "in-function"])
    assert outcome["a method store, one caller flushing, one letting it out"] == (
        P.FOUND_OPEN, ["call", "caller", "in-function"])
    assert causes["a method store, one caller flushing, one letting it out"] == ["returned"]
    assert outcome["two levels up"] == (P.FOUND, ["call", "caller", "in-function"])
    assert outcome["a cycle"][0] == P.OPEN and "a cycle" in causes["a cycle"]
    # the stops callers_of always carries there: "found, open" at best
    assert outcome["a store in __init__"][0] == P.FOUND_OPEN
    assert any(one.startswith("callers not all known: implicit:__init__") for one in causes["a store in __init__"])
    assert "a constructed object not bound to a name" in causes["a store in __init__"]
    # w.jobStatus = "x" running Watched.__setattr__ is an attribute store: callers_of holds it as a site:setattr stop,
    # no caller (R932), so the store reads through the stops -- implicit:__setattr__ always -- and an implicit site
    # handed to _caller_object is not read (binding those sites is the carried R920 (B))
    assert any(one.startswith("callers not all known: implicit:__setattr__")
               for one in causes["a store in __setattr__"])  # fmt: skip
    module = stores["3: a store in __setattr__"].site.module
    tree = ast.parse(_SOURCE)
    func = next(one for one in tree.body if isinstance(one, ast.FunctionDef) and one.name == "p3_watched")
    target = next(n.targets[0] for n in ast.walk(func) if isinstance(n, ast.Assign) and
                  isinstance(n.targets[0], ast.Attribute))  # fmt: skip
    implicit = SiteKey(span_of(module, target), "setattr")
    watched = DefKey(module, "Watched.__setattr__")
    store = SimpleNamespace(site=SimpleNamespace(site=implicit, scope=DefKey(module, "p3_watched")), via="instance",
                            launched=False)  # fmt: skip
    assert p3._caller_object(store, watched, "self") == (None, "a caller's object not read")
    # R927 1: two calls in one caller are two keys -- one before the flush (found), one after it (nothing)
    twice = DefKey(module, "Twice.mark")
    calls = sites.callers_of(twice).calls
    p3._owner, p3._attr = DefKey(module, "JobSpec"), "status"
    p3._tables = frozenset({"jobsactive4"})
    try:
        each = sorted(bool(p3._in_caller(one, twice, "self", 0, frozenset()).statements) for one in calls)
    finally:
        p3._owner, p3._attr, p3._tables = None, None, frozenset()
    assert each == [False, True] and len([key for key in p3._caller_memo if key[1] == twice]) == 2
    # a caller's argument that is no bare name: not read
    attr_func = next(one for one in tree.body if isinstance(one, ast.FunctionDef) and one.name == "p3_attr_receiver")
    call = next(n for n in ast.walk(attr_func) if isinstance(n, ast.Call))
    caller = SimpleNamespace(site=SimpleNamespace(site=SiteKey(span_of(module, call), "call"),
                                                  scope=DefKey(module, "p3_attr_receiver")),
                             via="instance", launched=False)  # fmt: skip
    assert p3._caller_object(caller, DefKey(module, "HoldA.hold"), "self") == (None, "a caller's object not read")
    # a caller's object made elsewhere -- a loop's item (TaskBuffer.activateJobs' `for job in jobs`) -- may be held
    # elsewhere too: "may be shared", as of() reads a store's object; the flush after the call is still reached
    looped_func = next(one for one in tree.body if isinstance(one, ast.FunctionDef) and one.name == "p3_looped")
    hold_call = next(n for n in ast.walk(looped_func) if isinstance(n, ast.Call) and
                     isinstance(n.func, ast.Attribute) and n.func.attr == "hold_looped")  # fmt: skip
    caller = SimpleNamespace(site=SimpleNamespace(site=SiteKey(span_of(module, hold_call), "call"),
                                                  scope=DefKey(module, "p3_looped")),
                             via="instance", launched=False)  # fmt: skip
    p3._owner, p3._attr, p3._tables = DefKey(module, "JobSpec"), "status", frozenset({"jobsactive4"})
    try:
        looped = p3._in_caller(caller, DefKey(module, "Looped.hold_looped"), "self", 0, frozenset())
    finally:
        p3._owner, p3._attr, p3._tables = None, None, frozenset()
    assert looped.statements and P.SHARED in looped.causes

