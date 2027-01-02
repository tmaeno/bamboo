"""A small PanDA for the tests of "why this value": the source, and the records a map of it would hold."""

import ast
import json
import textwrap

SPEC = """
class {name}(object):
    _attributes = ({columns})
    _zeroAttrs = ("attemptNr",)
    _suppAttrs = ()
    _limitLength = {{"errorDiag": 12}}
{types}

    def __init__(self):
        for attr in self._attributes:
            object.__setattr__(self, attr, None)
"""
JOB = {
    "PandaID": "int",
    "jobStatus": "str",
    "jobName": "str",
    "processingType": "str",
    "attemptNr": "int",
    "maxAttempt": "int",
    "coreCount": "int",
    "errorDiag": "str",
    "specialHandling": "str",
}
TASK = {
    "jediTaskID": "int",
    "status": "str",
    "coreCount": "int",
    "ramCount": "int",
    "splitRule": "str",
}
MARK = """
    def setScout(self):
        self.addItem("sc=1")

    def addItem(self, item):
        if self.specialHandling:
            self.specialHandling += "," + item
        else:
            self.specialHandling = item
"""
WORK = """
import os
import socket

from pandaserver.config import panda_config
from pandaserver.taskbuffer import ErrorCode
from pandaserver.taskbuffer.JediTaskSpec import JediTaskSpec
from pandaserver.taskbuffer.JobSpec import JobSpec


class Maker:
    def generate(self, taskSpec: JediTaskSpec, taskParamMap, build):
        job = JobSpec()
        job.attemptNr = self.number()
        if build:
            job.processingType = "build"
            job.maxAttempt = 1
            job.coreCount = taskSpec.coreCount
        else:
            job.processingType = "run"
            job.maxAttempt = job.attemptNr + 2
            job.coreCount = taskParamMap["cores"]
        if taskSpec.ramCount > 10:
            job.jobName = "big"
        else:
            job.jobName = self.named(job)
        job.setScout()
        self.store(job)

    def named(self, job: JobSpec):
        return "n" + str(panda_config.width)

    def number(self):
        return 3

    def start(self, job: JobSpec, why):
        if job.coreCount == 1:
            job.errorDiag = "lost: " + why
            job.jobStatus = "failed"
        else:
            job.errorDiag = "expired after a while"
            job.jobStatus = "closed"
        self.update(job)

    def lost(self, job: JobSpec):
        self.start(job, "no heartbeat")

    def again(self, job: JobSpec):
        job.maxAttempt = ErrorCode.EC_Most
        job.maxAttempt = job.attemptNr + 5
        job.attemptNr = job.attemptNr + 1
        self.update(job)

    def store(self, job: JobSpec):
        sql = "INSERT INTO ATLAS_PANDA.jobsDefined4 ..."
        self.cur.execute(sql, job)

    def update(self, job: JobSpec):
        sql = "UPDATE ATLAS_PANDA.jobsActive4 ..."
        self.cur.execute(sql, job)

    def kill(self, pandaID, code):
        sql = "UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus=:newStatus,coreCount=coreCount+1 WHERE PandaID=:PandaID"
        varMap = {}
        varMap[":PandaID"] = pandaID
        varMap[":newStatus"] = "cancelled" if code else "closed"
        self.cur.execute(sql, varMap)

    def scouts(self, jediTaskID, found):
        values = {}
        values["ramCount"] = found * 2
        for name in values:
            sql = f"UPDATE ATLAS_PANDA.JEDI_Tasks SET {name}=:{name} WHERE jediTaskID=:jediTaskID"
            varMap = {f":{name}": values[name], ":jediTaskID": jediTaskID}
            self.cur.execute(sql, varMap)

    def share(self, job: JobSpec, taskSpec: JediTaskSpec, whole, given, other: JobSpec):
        if whole:
            job.coreCount = taskSpec.coreCount
        else:
            job.coreCount = self.number()
        if given:
            job.attemptNr = self.number()
        else:
            job.attemptNr = other.attemptNr
        job.attemptNr = job.attemptNr + 1
        self.update(job)


def fill(task: JediTaskSpec, given):
    for name in given:
        setattr(task, name, given[name])


def watch(maker, job, task, given):
    maker.share(job, task, given, given, job)
    maker.lost(job)
    maker.again(job)
"""
FILES = {
    "pandacommon/__init__.py": "",
    "pandaserver/__init__.py": "",
    "pandaserver/config/__init__.py": "",
    "pandaserver/config/panda_config.py": "width: int\n",
    "pandaserver/taskbuffer/__init__.py": "",
    "pandaserver/taskbuffer/ErrorCode.py": "EC_Most = 9\n",
    "pandajedi/__init__.py": "",
}
AT = "pandaserver/taskbuffer/work.py"
JOB_AT = "pandaserver/taskbuffer/JobSpec.py"


def spec(name, columns, more=""):
    return (
        SPEC.format(
            name=name,
            columns=", ".join(map(repr, columns)) + ",",
            types="\n".join(f"    {c}: {kind} | None" for c, kind in columns.items()),
        )
        + more
    )


def written(root, work=WORK):
    """The source, put under *root*."""
    texts = {
        **FILES,
        AT: textwrap.dedent(work).lstrip(),
        JOB_AT: spec("JobSpec", JOB, MARK),
        "pandaserver/taskbuffer/JediTaskSpec.py": spec("JediTaskSpec", TASK),
        "pandaserver/taskbuffer/SiteSpec.py": spec("SiteSpec", {"sitename": "str"}),
    }
    for path, text in texts.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    return texts


def line_of(text, piece, nth=0):
    """The line of *text* that holds *piece*."""
    return [n for n, line in enumerate(text.splitlines(), 1) if piece in line][nth]


def module(path):
    return {"corpus": {}, "path": path}


def records(texts):
    """What the map's dump says of it, in the parts that are read."""
    defs, sites, writes = [], [], []
    at = {}
    for path, text in texts.items():
        for c in ast.parse(text).body:
            if isinstance(c, ast.FunctionDef):
                at[(path, c.name)] = c
            for d in c.body if isinstance(c, ast.ClassDef) else ():
                if isinstance(d, ast.FunctionDef):
                    at[(path, f"{c.name}.{d.name}")] = d
    for (path, name), d in at.items():
        span = {"module": module(path), "line": d.lineno, "end_line": d.end_lineno}
        defs.append(
            {
                "key": {"module": module(path), "qualname": name},
                "kind": "function",
                "span": span,
            }
        )
        for n in ast.walk(d):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                to = [k for k in at if k[1].split(".")[-1] == n.func.attr]
                targets = [{"def": {"module": module(p), "qualname": q}} for p, q in to]
                sites.append(
                    {
                        "site": {"span": {"module": module(path), "line": n.lineno}},
                        "outcomes": [{"targets": targets}],
                    }
                )
            if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store):
                thing = ast.unparse(n.value)
                owner = {
                    "job": "JobSpec",
                    "taskSpec": "JediTaskSpec",
                    "self": name.split(".")[0],
                }.get(thing)
                site = {"module": module(path), "line": n.lineno}
                attribute = {"owner": {"qualname": owner}, "name": n.attr}
                writes.append({"site": site, "attribute": attribute, "kind": "assign"})
    work = texts[AT]
    store, update = (line_of(work, "self.cur.execute(sql, job)", n) for n in (0, 1))
    kill = line_of(work, "self.cur.execute(sql, varMap)")
    froms = [
        set_from(of, statement, table, column.lower(), "object", column)
        for of, statement, table in (
            ("store", store, "jobsdefined4"),
            ("update", update, "jobsactive4"),
        )
        for column in JOB
    ]
    froms.append(
        set_from("kill", kill, "jobsactive4", "jobstatus", "bind", ":newStatus")
    )
    froms.append(
        set_from("kill", kill, "jobsactive4", "corecount", "expression", "coreCount+1")
    )
    return {
        "defs": defs,
        "call_sites": sites,
        "writes": writes,
        "write_froms": [],
        "set_froms": froms,
    }


def set_from(of, statement, table, column, value, text):
    return {
        "owner": f"{AT}::{of}",
        "statement": statement,
        "table": table,
        "column": f"{table}.{column}",
        "value": value,
        "text": text,
    }


def dumped(texts, path):
    path.write_text(json.dumps({"fragment": records(texts)}))
    return path
