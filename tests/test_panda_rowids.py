"""Whether a recorder is handed the id of the row the status was written to (bamboo.codemap.panda.rowids)."""

from __future__ import annotations

import ast
import re
import textwrap
from types import SimpleNamespace
from typing import Any

import pytest

import bamboo.codemap.panda  # noqa: F401  -- sets the SQL dialect, as the build does
from bamboo.codemap.core import pathcond
from bamboo.codemap.core.callsites import CallSite, Closed, Outcome
from bamboo.codemap.core.corpus import read_modules, span_of
from bamboo.codemap.core.keys import DefKey, Module, SiteKey, to_json
from bamboo.codemap.core.models import TableRecord
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda import rowids
from bamboo.codemap.sql import keys as K
from bamboo.codemap.sql.statement import read_statement, statement_json
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")
_OWN = Outcome(closed=Closed("premise", "builtin_runs_no_corpus_code", "python:no-corpus-dunder"))
TABLES = [TableRecord(name="jobsactive4", rows_of="JobSpec", identity=["pandaid"], identity_attrs=["JobSpec.PandaID"]),
          TableRecord(name="jobsarchived", rows_of="JobSpec"),
          TableRecord(name="here", rows_of="Two", identity=["a"], identity_attrs=["Two.a"]),
          TableRecord(name="there", rows_of="Two", identity=["b"], identity_attrs=["Two.b"]),
          TableRecord(name="pairs", rows_of="Pair", identity=["a", "b"],
                      identity_attrs=["Pair.a", "Pair.b"])]  # fmt: skip
UPDATE = "UPDATE jobsActive4 SET jobStatus=:s WHERE PandaID=:PandaID"
INSERT = "INSERT INTO jobsActive4 (PandaID,jobStatus) VALUES (:PandaID,:s)"
SELECT = "SELECT * FROM jobsActive4 WHERE PandaID=:PandaID"


def _why(body: str, complete: bool = True, bind: str | None = ":PandaID") -> str:
    """Why ``self.record(..)`` of a method with *body* is not shown the row of its last run but the SELECTs, by the
    texts the runs spell; *bind*: what a text that sets the identity column gives it."""
    head = "class P:\n    def f(self, job, n, other, rows, given):\n"
    source = head + textwrap.indent(textwrap.dedent(body), " " * 8)
    news = {text: "".join(re.findall(r"SET PandaID=(:\w+)", text)) for text in re.findall(r"'([^']*)'", source)}
    index = read_modules([(M, source.encode())])
    pathcond.attach_parents(index.trees[M])
    sites, statements, runs, writes, written = [], [], [], [], None
    for node in ast.walk(index.trees[M]):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "self.cur.execute":
            key = SiteKey(span_of(M, node), "call")
            sites.append(CallSite(key, DefKey(M, "P.f"), (_OWN,), {"node": "Attribute", "attr": "execute"}))
            spelled = [one.value for one in ast.walk(node.args[0]) if isinstance(one, ast.Constant)]
            texts = [one for one in spelled if isinstance(one, str) and "obs" in one]
            held = [read_statement(K.StatementKey(key, K.digest(one)), one, (), lambda _column: None) for one in texts]
            statements += [statement_json(one) for one in held]
            runs.append({"site": to_json(key), "complete": complete or "SELECT" in texts[0],
                         "statements": [{"statement": statement_json(one)["key"]} for one in held]})  # fmt: skip
            if "SELECT" not in texts[0]:
                written = node
            writes += [
                {"statement": statement_json(one)["key"], "value": {"bind": news[one.text] or bind},
                 "columns": [{"column": "PandaID"}]} for one in held
                if news[one.text] or one.text.startswith("INSERT")]  # fmt: skip
    fragment = SimpleNamespace(statements=statements, statement_runs=runs, writes=writes, tables=TABLES)
    asked = rowids.of_build(fragment, Sites(sites, index, unheld={}))("JobSpec")
    func = next(one for one in ast.walk(index.trees[M]) if isinstance(one, ast.FunctionDef))
    record = next(one for one in ast.walk(func) if isinstance(one, ast.Call) and ast.unparse(one.func) == "self.record")
    assert asked is not None and written is not None
    return asked(func, written, record)


def _run(text: str, given: str = "varMap") -> str:
    return f"self.cur.execute('{text}', {given})\n"


BY = "varMap = {':PandaID': %s}\n"


@pytest.mark.parametrize(("body", "why"), [
    # one name, one object's identity
    (BY % "n" + _run(UPDATE) + "self.record(n)\n", ""),
    (BY % "job.PandaID" + _run(UPDATE) + "self.record(job.PandaID)\n", ""),
    (_run(INSERT, "job.valuesMap()") + "self.record(job.PandaID)\n", ""),
    ("varMap = job.valuesMap(useSeq=False)\n" + _run(INSERT) + "self.record(job.PandaID)\n", ""),
    ("varMap = job.valuesMap()\nvarMap[':PandaID'] = job.PandaID\n" + _run(UPDATE) + "self.record(job.PandaID)\n", ""),
    # stored on a part of the ways, so that the object's own id may stand; on every way
    ("varMap = job.valuesMap()\nif given:\n    varMap[':PandaID'] = n\n" + _run(UPDATE) + "self.record(n)\n",
     rowids.ANOTHER),
    ("varMap = job.valuesMap()\nif given:\n    varMap[':PandaID'] = n\n" + _run(UPDATE)
     + "self.record(job.PandaID)\n", rowids.ANOTHER),
    ("varMap = job.valuesMap()\nn = other\nvarMap[':PandaID'] = n\n" + _run(UPDATE) + "self.record(n)\n", ""),
    # the dict may hold what no store of the def shows: a call is handed it, another name holds it
    ("varMap = job.valuesMap()\nother(varMap)\n" + _run(UPDATE) + "self.record(job.PandaID)\n", rowids.VALUE_NOT_READ),
    ("varMap = job.valuesMap()\nother = varMap\n" + _run(UPDATE) + "self.record(job.PandaID)\n",
     rowids.VALUE_NOT_READ),
    # registerTaskInOneShot_JEDI: a parameter and the object; another object; another name
    (BY % "n" + _run(UPDATE) + "self.record(job.PandaID)\n", rowids.ANOTHER),
    (BY % "other.PandaID" + _run(UPDATE) + "self.record(job.PandaID)\n", rowids.ANOTHER),
    (BY % "other" + _run(UPDATE) + "self.record(n)\n", rowids.ANOTHER),
    ("varMap = job.valuesMap()\nvarMap[':PandaID'] = n\n" + _run(UPDATE)
     + "self.record(job.PandaID)\n", rowids.ANOTHER),
    (BY % "n" + _run(UPDATE) + "self.record(n + 1)\n", rowids.ANOTHER),
    (_run(INSERT, "job.valuesMap()") + "self.record(job.jobsetID)\n", rowids.ANOTHER),
    (_run(INSERT, "job.valuesMap()") + "self.record()\n", rowids.ANOTHER),
    (BY % "job" + _run(UPDATE) + "self.record(job.PandaID)\n", rowids.ANOTHER),
    # the id the statement gives the row is its id from there on
    ("varMap = {':PandaID': n, ':new': other}\n" + _run(UPDATE.replace("jobStatus=:s", "PandaID=:new"))
     + "self.record(n)\n", rowids.ANOTHER),
    ("varMap = {':PandaID': n, ':new': other}\n" + _run(UPDATE.replace("jobStatus=:s", "PandaID=:new"))
     + "self.record(other)\n", ""),
    # bound or stored again between
    (BY % "n" + _run(UPDATE) + "n = other\nself.record(n)\n", rowids.AGAIN),
    (BY % "n" + "n = other\n" + _run(UPDATE) + "self.record(n)\n", rowids.AGAIN),
    (_run(INSERT, "job.valuesMap()") + "job.PandaID = n\nself.record(job.PandaID)\n", rowids.AGAIN),
    (_run(INSERT, "job.valuesMap()") + "job = other\nself.record(job.PandaID)\n", rowids.AGAIN),
    (_run(INSERT, "job.valuesMap()") + "job.pack(n)\nself.record(job.PandaID)\n", rowids.AGAIN),
    *((_run(INSERT, "job.valuesMap()") + change + "self.record(job.PandaID)\n", rowids.AGAIN) for change in (
        "setattr(job, given, n)\n", "object.__setattr__(job, given, n)\n", "job.__setattr__(given, n)\n",
        "job.__dict__[given] = n\n", "vars(job).update(given)\n", "job.__setstate__(given)\n", "del job.PandaID\n")),
    (_run(INSERT, "job.valuesMap()") + "object.__setattr__(other, given, n)\nother.__dict__.clear()\n"
     + "self.record(job.PandaID)\n", ""),
    ("varMap = job.valuesMap()\njob.PandaID = n\n" + _run(INSERT) + "self.record(job.PandaID)\n", rowids.AGAIN),
    (_run(INSERT, "job.valuesMap()") + "job.jobStatus = n\nother.PandaID = n\nself.record(job.PandaID)\n", ""),
    (_run(INSERT, "job.valuesMap()") + "setattr(other, given, n)\nother.pack(job.PandaID)\n"
     + "self.record(job.PandaID)\n", ""),
    # a function the object is handed to may store it: not read, a limit
    (_run(INSERT, "job.valuesMap()") + "other(job)\nself.record(job.PandaID)\n", ""),
    # a dict filled in an earlier turn; in this one, whatever the turn
    ("for n in rows:\n    if given:\n        varMap = {':PandaID': n}\n    " + _run(UPDATE) + "    self.record(n)\n",
     rowids.AGAIN),
    ("for n in rows:\n    varMap = {':PandaID': n}\n    " + _run(UPDATE) + "    self.record(n)\n", ""),
    ("for n in rows:\n    varMap = {}\n    if given:\n        varMap[':PandaID'] = n\n    else:\n"
     "        varMap[':PandaID'] = n\n    " + _run(UPDATE) + "    self.record(n)\n", ""),
    # a call after the loop knows the last turn's row alone, but where every turn writes the one
    ("for n in rows:\n    varMap = {':PandaID': n}\n    " + _run(UPDATE) + "self.record(n)\n", rowids.AGAIN),
    ("for one in rows:\n    n = one\n    varMap = {':PandaID': n}\n    " + _run(UPDATE) + "self.record(n)\n",
     rowids.AGAIN),
    ("for n in rows:\n    varMap = {':PandaID': n}\n    for one in given:\n        " + _run(UPDATE)
     + "    self.record(n)\n", ""),
    # what stands under the bind is not read; the code fills the WHERE (updateTask_JEDI); no bind holds the id
    ("varMap = given\n" + _run(UPDATE) + "self.record(n)\n", rowids.VALUE_NOT_READ),
    (BY % "n + 1" + _run(UPDATE) + "self.record(n)\n", rowids.VALUE_NOT_READ),
    ("varMap = {':PandaID': n}\nif given:\n    varMap[':PandaID'] = n + 1\n" + _run(UPDATE) + "self.record(n)\n",
     rowids.VALUE_NOT_READ),
    ("varMap = job.valuesMap()\nif given:\n    varMap[':PandaID'] = n + 1\n" + _run(UPDATE)
     + "self.record(job.PandaID)\n", rowids.VALUE_NOT_READ),
    ("self.cur.execute('" + UPDATE + "')\nself.record(n)\n", rowids.VALUE_NOT_READ),
    (_run(UPDATE, "{':s': given}") + "self.record(n)\n", rowids.VALUE_NOT_READ),
    (_run(INSERT, "job.other()") + "self.record(job.PandaID)\n", rowids.VALUE_NOT_READ),
    ("varMap = other.valuesMap()\nvarMap = job.valuesMap()\n" + _run(INSERT) + "self.record(job.PandaID)\n", ""),
    # a key computed at run time may be the id's or not
    *(("varMap = job.valuesMap()\n" + change + _run(UPDATE) + "self.record(job.PandaID)\n", rowids.VALUE_NOT_READ)
      for change in ("varMap[given] = n\n", "del varMap[given]\n", "varMap.update(given)\n", "varMap |= given\n",
                     "for one in rows:\n    varMap[one] = n\n")),
    ("varMap = job.valuesMap()\nvarMap[':s'] = varMap[given]\nn = varMap.get(given)\n" + _run(UPDATE)
     + "self.record(job.PandaID)\n", ""),
    # another dict of the name, before and after
    ("varMap = {}\nvarMap[given] = n\nvarMap = job.valuesMap()\n" + _run(UPDATE)
     + "varMap = {}\nvarMap[given] = n\nself.record(job.PandaID)\n", ""),
    ("varMap = {':PandaID': n}\nvarMap[given] = n\n" + _run(UPDATE) + "self.record(n)\n", ""),
    ("varMap = {':PandaID': n}\nn = other\nvarMap[given] = n\n" + _run(UPDATE) + "self.record(n)\n", rowids.AGAIN),
    ("varMap = {':PandaID': n}\nvarMap.update(given)\n" + _run(UPDATE) + "self.record(n)\n", rowids.VALUE_NOT_READ),
    ("varMap = job.valuesMap()\nif given:\n    varMap = other.valuesMap()\n" + _run(INSERT)
     + "self.record(job.PandaID)\n", rowids.VALUE_NOT_READ),
    (BY % "n" + _run(UPDATE + " AND {}") + "self.record(n)\n", rowids.FILLED),
    (BY % "n" + _run(UPDATE.replace("PandaID=:PandaID", "jobsetID=:PandaID")) + "self.record(n)\n", rowids.NO_BIND),
    (BY % "n" + _run(UPDATE + " OR jobsetID=:PandaID") + "self.record(n)\n", rowids.NO_BIND),
    (BY % "n" + _run(UPDATE + " AND PandaID=:other") + "self.record(n)\n", rowids.NO_BIND),
    (BY % "n" + _run(UPDATE.replace(":PandaID", "1")) + "self.record(n)\n", rowids.NO_BIND),
    # every text the run may run
    (BY % "n" + f"self.cur.execute('{UPDATE}' if given else '{UPDATE} AND {{}}', varMap)\nself.record(n)\n",
     rowids.FILLED),
    ("varMap = {':PandaID': n, ':other': other}\nself.cur.execute('" + UPDATE + "' if given else '"
     + UPDATE.replace(":PandaID", ":other") + "', varMap)\nself.record(n)\n", rowids.ANOTHER),
    (BY % "n" + f"self.cur.execute('{UPDATE}' if given else '{UPDATE} AND jobStatus=:o', varMap)\nself.record(n)\n",
     ""),
    (BY % "n" + f"self.cur.execute('{UPDATE}' if given else '{UPDATE} OR jobsetID=:o', varMap)\nself.record(n)\n",
     rowids.NO_BIND),
    # each value that may stand there
    ("varMap = {}\nif given:\n    varMap[':PandaID'] = n\nelse:\n    varMap[':PandaID'] = other\n" + _run(UPDATE)
     + "self.record(n)\n", rowids.ANOTHER),
])  # fmt: skip
def test_the_id_handed_on_is_compared_with_the_one_the_statement_names_its_row_by(body: str, why: str) -> None:
    assert _why(body) == why


_FILL = BY % "n" + _run(SELECT) + "res = self.cur.fetchall()\njob = JobSpec()\njob.pack(res[0])\n"
_LATE = (BY % "n" + _run(UPDATE) + "job = None\nif given:\n" + textwrap.indent(_FILL, "    ")
         + "if job is not None:\n    self.record(job.PandaID)\n")  # fmt: skip
_TURNS = ("for one in rows:\n" + textwrap.indent(_FILL + _run(INSERT, "job.valuesMap()"), "    ")
          + "    break\nself.record(job.PandaID)\n")  # fmt: skip
_MOVED = _FILL + _run(INSERT, "job.valuesMap()") + "self.record(n)\n"


@pytest.mark.parametrize(("body", "why"), [
    # archiveJob's downstream job: read by the id, filled from the row, written by its own values
    (_MOVED, ""), (_MOVED.replace("fetchall", "fetchone").replace("res[0]", "res"), ""),
    # resetDefinedJob: written by the id, recorded by the object
    (_FILL + BY % "n" + _run(UPDATE) + "self.record(job.PandaID)\n", ""),
    # another id; the id bound again, the object's identity stored, the object filled twice
    (_MOVED.replace("self.record(n)", "self.record(other)"), rowids.ANOTHER),
    (_MOVED.replace("self.record(n)", "n = other\nself.record(n)"), rowids.AGAIN),
    (_MOVED.replace("self.record(n)", "self.record(n.PandaID)"), rowids.ANOTHER),
    (_FILL + BY % "n" + _run(UPDATE) + "self.record(job)\n", rowids.ANOTHER),
    (_FILL.replace("job.pack(", "n = other\njob.pack(") + _run(INSERT, "job.valuesMap()") + "self.record(n)\n",
     rowids.ANOTHER),
    (_FILL + "n = other\n" + _run(INSERT, "job.valuesMap()") + "self.record(n)\n", rowids.ANOTHER),
    (_FILL + "if given:\n    job = other\n" + _run(INSERT, "job.valuesMap()") + "self.record(n)\n", rowids.ANOTHER),
    # filled in an earlier turn, by that turn's id; in this one
    ("for n in rows:\n    if given:\n" + textwrap.indent(_FILL, " " * 8)
     + "    " + _run(INSERT, "job.valuesMap()") + "    self.record(n)\n", rowids.ANOTHER),
    ("for n in rows:\n" + textwrap.indent(_MOVED, "    "), ""),
    # resetDefinedJob: read after the write, None where the write changed no row; the id bound again before the read
    (_LATE, ""), (_LATE.replace("job = None", "job = other"), rowids.ANOTHER),
    (_LATE.replace("if given:\n", "n = other\nif given:\n"), rowids.ANOTHER),
    (_LATE.replace("job = None\n", "n = other\njob = None\n"), rowids.ANOTHER),
    # killJob: the loop round the write ends with it; one that goes on
    (_TURNS, ""), (_TURNS.replace("    break\n", ""), rowids.AGAIN),
    (_TURNS.replace("    break\n", "    if other:\n        break\n"), rowids.AGAIN),
    # one dict for both
    (_FILL + _run(UPDATE) + "self.record(job.PandaID)\n", ""),
    # another object filled, by another call; a row of one id or another
    (_MOVED.replace("job.pack(", "other.pack("), rowids.ANOTHER),
    (_MOVED.replace("job.pack(", "job.other("), rowids.ANOTHER),
    (_MOVED.replace(BY % "n", "varMap = {}\nif given:\n    varMap[':PandaID'] = n\nelse:\n"
                    "    varMap[':PandaID'] = other\n"), rowids.ANOTHER),
    # the object's id or the one it was read by, the second bound again
    (_FILL + "varMap = job.valuesMap()\nif given:\n    varMap[':PandaID'] = n\n" + _run(UPDATE)
     + "self.record(job.PandaID)\n", ""),
    (_FILL + "varMap = job.valuesMap()\nif given:\n    varMap[':PandaID'] = n\nn = other\n" + _run(UPDATE)
     + "self.record(job.PandaID)\n", rowids.AGAIN),
    # one of two rows, a part of a row, what is no fetch, no row at all
    (_MOVED.replace("job.pack(", "if given:\n    res = rows\njob.pack("), rowids.ANOTHER),
    (_MOVED.replace("res = ", "res, given = "), rowids.ANOTHER),
    (_MOVED.replace("fetchall", "other"), rowids.ANOTHER), (_MOVED.replace("res[0]", ""), rowids.ANOTHER),
    # another run's rows on some way, or by many binds
    (_MOVED.replace("res = ", "if given:\n    " + _run("SELECT * FROM jobsActive4 WHERE jobsetID=:x") + "res = "),
     rowids.ANOTHER),
    (_MOVED.replace("res = ", "self.cur.executemany('SELECT', rows)\nres = "), rowids.ANOTHER),
    (_FILL + "job.PandaID = other\n" + _run(INSERT, "job.valuesMap()") + "self.record(n)\n", rowids.ANOTHER),
    (_FILL + "if given:\n    job.pack(rows)\n" + _run(INSERT, "job.valuesMap()") + "self.record(n)\n", rowids.ANOTHER),
    # a fetch that may give another row: by an OR, a part the code fills, another column, another run's rows (R1935)
    (_MOVED.replace(SELECT, SELECT + " OR jobsetID=:o"), rowids.ANOTHER), (_MOVED.replace(SELECT, SELECT + " AND {}"),
                                                                           rowids.ANOTHER),
    (_MOVED.replace(SELECT, SELECT.replace("PandaID=", "jobsetID=")), rowids.ANOTHER),
    (_MOVED.replace("res = ", _run("SELECT * FROM jobsActive4 WHERE jobsetID=:x") + "res = "), rowids.ANOTHER),
    # another cursor's rows
    (_MOVED.replace("self.cur.fetchall()", "other.fetchall()"), rowids.ANOTHER),
    (_MOVED.replace("self.cur.fetchall()", "rows"), rowids.ANOTHER), (_MOVED.replace("pack(res[0])", "pack(rows)"),
                                                                      rowids.ANOTHER),
    (_MOVED.replace("job.pack(res[0])\n", ""), rowids.ANOTHER),
])  # fmt: skip
def test_an_object_filled_from_the_row_the_id_names_has_that_id(body: str, why: str) -> None:
    assert _why(body) == why


def test_what_the_database_gives_and_a_run_not_read_whole_are_not_shown() -> None:
    body = _run(INSERT, "job.valuesMap()") + "self.record(job.PandaID)\n"
    assert _why(body) == "" and _why(body, bind=None) == rowids.NO_BIND
    assert _why(body, complete=False) == rowids.VALUE_NOT_READ


def test_no_value_at_all_under_the_bind_is_not_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    """R1938: an empty list of ids says nothing, whatever way it came."""
    body = _run(INSERT, "job.valuesMap()") + "self.record(job.PandaID)\n"
    assert _why(body) == ""
    monkeypatch.setattr(rowids.RowIds, "_filled", lambda *_: ([], []))
    assert _why(body) == rowids.VALUE_NOT_READ


def test_a_class_with_no_one_column_that_names_its_rows_is_not_asked() -> None:
    index = read_modules([(M, b"")])
    fragment = SimpleNamespace(statements=[], statement_runs=[], writes=[], tables=TABLES)
    of_class: Any = rowids.of_build(fragment, Sites([], index, unheld={}))
    assert [of_class(cls) for cls in ("Pair", "Two", "Nobody")] == [None] * 3 and of_class("JobSpec") is not None
