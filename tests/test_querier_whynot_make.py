"""The book of a small pin, made from its map as a real one is, and what it answers."""

import json

import pytest

from bamboo.codemap.core import store
from bamboo.codemap.panda.plugin import PandaCodeMapPlugin
from bamboo.querier.pinviews import PinViews
from bamboo.querier.whynot.answer import Answerer, Question
from bamboo.querier.whynot.between import Between
from bamboo.querier.whynot.book import ANY, Book, BookMismatch
from bamboo.querier.whynot.entity import ENTITIES
from bamboo.querier.whynot.make import made, records_of
from bamboo.querier.whynot.starts import starts
from bamboo.querier.whynot.values import read
from bamboo.querier.whynot.walk import Code
from tests.codemap_roots import write_pin_pyproject

SPEC = """\
class JediTaskSpec:
    attributes = ("jediTaskID", "status", "oldStatus", "vo")
    _attributes = attributes

    def __init__(self):
        for attr in self.attributes:
            object.__setattr__(self, attr, None)
"""

PROXY = """\
class Proxy:
    def __init__(self, conn, cur):
        self.conn, self.cur = conn, cur

    def commit(self):
        self.conn.commit()

    def getReady(self, vo, simTasks=None):
        self.conn.begin()
        varMap = {":status": "ready"}
        sql = "SELECT jediTaskID,oldStatus FROM ATLAS_PANDA.JEDI_Tasks WHERE status=:status "
        if simTasks is None:
            varMap[":vo"] = vo
            sql += "AND vo=:vo "
        self.cur.execute(sql, varMap)
        res = self.cur.fetchall()
        self.commit()
        ret = []
        for jediTaskID, oldStatus in res:
            if oldStatus == "paused":
                continue
            ret.append(jediTaskID)
        return ret

    def setRunning(self, jediTaskID):
        self.conn.begin()
        varMap = {":newStatus": "running", ":jediTaskID": jediTaskID}
        self.cur.execute("UPDATE ATLAS_PANDA.JEDI_Tasks SET status=:newStatus WHERE jediTaskID=:jediTaskID", varMap)
        self.commit()

    def setStatus(self, jediTaskID, newStatus):
        self.conn.begin()
        varMap = {":status": newStatus, ":jediTaskID": jediTaskID}
        self.cur.execute("UPDATE ATLAS_PANDA.JEDI_Tasks SET status=:status WHERE jediTaskID=:jediTaskID", varMap)
        self.commit()

    def getTask(self, jediTaskID):
        self.conn.begin()
        self.cur.execute(
            "SELECT jediTaskID,status,oldStatus,vo FROM ATLAS_PANDA.JEDI_Tasks WHERE jediTaskID=:jediTaskID", {":jediTaskID": jediTaskID}
        )
        res = self.cur.fetchone()
        taskSpec = JediTaskSpec()
        taskSpec.pack(res)
        self.commit()
        return taskSpec

    def finish(self):
        self.conn.begin()
        varMap = {":old": "failed", ":new": "holding"}
        self.cur.execute("UPDATE ATLAS_PANDA.JEDI_Tasks SET status=:new WHERE status=:old", varMap)
        self.cur.execute("SELECT jediTaskID,vo FROM ATLAS_PANDA.JEDI_Tasks WHERE status=:held", {":held": "holding"})
        res = self.cur.fetchall()
        for jediTaskID, vo in res:
            varMap = {":closed": "closed", ":jediTaskID": jediTaskID}
            self.cur.execute("UPDATE ATLAS_PANDA.JEDI_Tasks SET status=:closed WHERE jediTaskID=:jediTaskID", varMap)
        self.commit()

    def reopen(self):
        self.conn.begin()
        self.cur.execute("SELECT jediTaskID,vo FROM ATLAS_PANDA.JEDI_Tasks WHERE vo=:mine", {":mine": "atlas"})
        res = self.cur.fetchall()
        for jediTaskID, vo in res:
            varMap = {":exhausted": "exhausted", ":jediTaskID": jediTaskID}
            self.cur.execute("UPDATE ATLAS_PANDA.JEDI_Tasks SET status=:exhausted WHERE jediTaskID=:jediTaskID", varMap)
        self.cur.execute("SELECT jediTaskID,oldStatus FROM ATLAS_PANDA.JEDI_Tasks WHERE status=:held", {":held": "exhausted"})
        res = self.cur.fetchall()
        for jediTaskID, oldStatus in res:
            varMap = {":opened": "opened", ":jediTaskID": jediTaskID}
            self.cur.execute("UPDATE ATLAS_PANDA.JEDI_Tasks SET status=:opened WHERE jediTaskID=:jediTaskID", varMap)
        self.commit()

    def order(self):
        self.conn.begin()
        self.cur.execute("SELECT jediTaskID,oldStatus FROM ATLAS_PANDA.JEDI_Tasks WHERE vo=:told", {":told": "told"})
        res = self.cur.fetchall()
        for jediTaskID, oldStatus in res:
            varMap = {":jediTaskID": jediTaskID}
            if oldStatus == "ready":
                varMap[":next"] = "toabort"
            else:
                varMap[":next"] = "toretry"
            self.cur.execute("UPDATE ATLAS_PANDA.JEDI_Tasks SET status=:next WHERE jediTaskID=:jediTaskID", varMap)
        self.commit()

    def part(self):
        self.conn.begin()
        self.cur.execute("SELECT jediTaskID,oldStatus FROM ATLAS_PANDA.JEDI_Tasks WHERE vo=:two", {":two": "two"})
        res = self.cur.fetchall()
        for jediTaskID, oldStatus in res:
            varMap = {":jediTaskID": jediTaskID}
            if oldStatus == "ready":
                self.cur.execute("UPDATE ATLAS_PANDA.JEDI_Tasks SET status='kept' WHERE jediTaskID=:jediTaskID", varMap)
            else:
                self.cur.execute("UPDATE ATLAS_PANDA.JEDI_Tasks SET status='left' WHERE jediTaskID=:jediTaskID", varMap)
        self.commit()

    def countAll(self):
        self.conn.begin()
        self.cur.execute("SELECT COUNT(*) FROM ATLAS_PANDA.JEDI_Tasks WHERE vo='x'", {})
        self.commit()
"""

DAEMON = """\
from pandaserver.proxy import Proxy


def main(conn, cur):
    proxy = Proxy(conn, cur)
    for task in proxy.getReady("atlas"):
        proxy.setRunning(task)


def pause(conn, cur, taskID):
    Proxy(conn, cur).setStatus(taskID, "paused")


def finish(conn, cur):
    Proxy(conn, cur).finish()


def reopen(conn, cur):
    Proxy(conn, cur).reopen()


def order(conn, cur):
    proxy = Proxy(conn, cur)
    proxy.order()
    proxy.part()
"""

SCHEMA = """\
CREATE TABLE "ATLAS_PANDA"."JEDI_TASKS"
(
    "JEDITASKID" NUMBER(11,0) NOT NULL,
    "STATUS" VARCHAR2(64),
    "OLDSTATUS" VARCHAR2(64),
    "VO" VARCHAR2(16)
);
"""


@pytest.fixture(scope="module")
def book(tmp_path_factory):
    root = tmp_path_factory.mktemp("pin")
    package = root / "pandaserver"
    package.mkdir()
    for name, text in (
        ("__init__", ""),
        ("JediTaskSpec", SPEC),
        ("proxy", PROXY),
        ("daemon", DAEMON),
    ):
        (package / f"{name}.py").write_text(text)
    (root / "schema").mkdir()
    (root / "schema" / "own.sql").write_text(SCHEMA)
    write_pin_pyproject(root)
    plugin = PandaCodeMapPlugin()
    plugin.prepare(root, root / "schema", older_records=True)
    fragment = plugin.run()
    records = records_of(json.loads(store.factored_json(fragment)))
    return made(records, PinViews(fragment, root), "a dump", "a commit")


def at(text):
    line = next(n for n, one in enumerate(PROXY.splitlines(), 1) if text in one)
    return f"pandaserver/proxy.py:{line}"


SELECT = at("self.cur.execute(sql, varMap)")


def test_the_starts_and_the_ways_come_from_the_map(book):
    ends = [(e["end"], e["why"], e["src"]) for e in book.ways["task"]["running"]]
    assert ("select", SELECT, "const") in ends
    handed = [e for e in book.ways["task"][ANY] if e["src"] == "handed"]
    assert handed and all(e["why"] != SELECT for e in handed)
    assert book.by_value["task"] == [at("SET status=:status")]
    assert book.ways["job"] == {ANY: []}


def test_a_caller_shuts_the_texts_its_values_do_not_make(book):
    (form,) = book.forms[SELECT]
    assert form.text.rstrip().endswith("AND vo=:vo")
    assert form.known == {"status": "ready", "vo": "atlas"}


def test_the_book_is_read_back_as_it_was_written(book):
    assert Book.from_json(json.loads(json.dumps(book.to_json()))) == book


@pytest.mark.parametrize(
    "row, says",
    [
        ({"status": "ready", "vo": "atlas"}, "picked"),
        ({"status": "ready", "vo": "lhcb"}, "not-picked"),
        ({"status": "paused", "vo": "atlas"}, "not-picked"),
    ],
)
def test_it_answers_from_the_row(book, row, says):
    rows = {"jedi_tasks": [{"jeditaskid": 7, "oldstatus": None, **row}]}
    asked = frozenset({("jedi_tasks", "task")})
    answer = Answerer(book).answer(Question("task", "running", rows, asked))
    way = next(w for w in answer["ways"] if w["at"] == SELECT)
    assert way["says"] == says


def test_what_else_the_write_after_a_pick_may_set_is_said(book):
    rows = {"jedi_tasks": [{"jeditaskid": 7, "oldstatus": "ready", "vo": "told"}]}
    rows["jedi_tasks"][0]["status"] = "ready"
    asked = frozenset({("jedi_tasks", "task")})
    told = at("WHERE vo=:told")
    for to, also in (("toabort", "toretry"), ("toretry", "toabort")):
        answer = Answerer(book).answer(Question("task", to, rows, asked))
        way = next(w for w in answer["ways"] if w["at"] == told)
        assert way["says"] == "picked"
        where = at("SET status=:next")
        assert way["leads_to"] == {"also": [also], "handed": False}
        assert way["may_set"] == {
            "at": where,
            "also": [also],
            "any": False,
            "only": True,
        }
    answer = Answerer(book).answer(Question("task", "running", rows, asked))
    assert all("may_set" not in way for way in answer["ways"])
    # two writes after one SELECT: each sets one status, and the code between decides
    two = at("WHERE vo=:two")
    for to, also in (("kept", ["left"]), ("left", ["kept"])):
        answer = Answerer(book).answer(Question("task", to, rows, asked))
        way = next(w for w in answer["ways"] if w["at"] == two)
        assert "may_set" not in way
        assert way["leads_to"] == {"also": also, "handed": False}


@pytest.mark.parametrize(
    "status, says",
    [
        ("failed", "depends"),  # the run itself makes it holding first
        ("holding", "picked"),
        ("ready", "not-picked"),  # its UPDATE does not take the row
    ],
)
def test_what_the_def_writes_before_its_select_counts(book, status, says):
    rows = {"jedi_tasks": [{"jeditaskid": 7, "status": status, "vo": "atlas"}]}
    asked = frozenset({("jedi_tasks", "task")})
    answer = Answerer(book).answer(Question("task", "closed", rows, asked))
    (way,) = [w for w in answer["ways"] if w["at"] == at("WHERE status=:held")]
    assert way["says"] == says
    assert way.get("written_first") == (
        ["jedi_tasks.status"] if says == "depends" else None
    )


@pytest.mark.parametrize("vo, says", [("atlas", "depends"), ("lhcb", "not-picked")])
def test_an_update_by_the_id_of_an_earlier_select_runs_only_for_its_rows(
    book, vo, says
):
    rows = {"jedi_tasks": [{"jeditaskid": 7, "status": "ready", "vo": vo}]}
    asked = frozenset({("jedi_tasks", "task")})
    answer = Answerer(book).answer(Question("task", "opened", rows, asked))
    line = next(
        n
        for n, one in enumerate(PROXY.splitlines(), 1)
        if '":held": "exhausted"' in one
    )
    (way,) = [w for w in answer["ways"] if w["at"] == f"pandaserver/proxy.py:{line}"]
    assert way["says"] == says
    (write,) = book.own_writes[way["at"]]
    assert write.by == ("task", (at("WHERE vo=:mine"),))


def test_a_status_no_place_spells_out_has_only_the_handed_ways(book):
    rows = {"jedi_tasks": [{"jeditaskid": 7, "status": "ready", "vo": "atlas"}]}
    answer = Answerer(book).answer(Question("task", "broken", rows, frozenset()))
    assert answer["ways"] and {w["src"] for w in answer["ways"]} == {"handed"}


def test_a_dump_without_the_older_records_is_refused():
    with pytest.raises(BookMismatch, match="made without key_froms"):
        records_of({"map_id": "m", "not_made": ["key_froms", "junctions"]})


def test_a_dump_is_read_as_it_is_written_to_a_file():
    source = {"kind": "field", "changes": [{"value_ref": "a"}]}
    records = {"map_id": "m", "key_froms": [{"sources": [source]}]}
    told = [{"kind": "constant", "name": "1"}]
    got = records_of({"dump_format": 2, "fragment": records, "puts": {"a": told}})
    assert got["key_froms"][0]["sources"][0]["changes"][0]["value"] == told
    with pytest.raises(BookMismatch, match="no dump"):
        records_of({"key_froms": []})


def _source(kind, name, *steps, column=""):
    return {"kind": kind, "name": name, "steps": list(steps), "column": column}


def _key(statement, *sources):
    return {"owner": "a.py::f", "statement": statement, "sources": list(sources)}


def _set(statement, *sources, value="bind"):
    return {
        "owner": "a.py::f",
        "statement": statement,
        "table": "JEDI_Tasks",
        "column": "jedi_tasks.status",
        "value": value,
        "text": ":s",
        "sources": list(sources),
        "stops": [],
    }


def test_a_status_copied_to_another_row_is_handed_and_one_read_from_it_is_written_back():
    own = {"attr": "JediTaskSpec.jediTaskID"}
    records = {
        "set_froms": [
            _set(1, _source("constant", "'ready'"), _source("parameter", "status")),
            _set(2, _source("parameter", "taskSpec", ".status")),
            _set(3, _source("parameter", "taskSpec", ".status")),
            _set(4, _source("rows", "a.py::f@9", column="jedi_tasks.status")),
            _set(5, value="object"),
            _set(6, _source("rows", "panda:a.py::f@9", column="jedi_tasks.status")),
            _set(7, _source("rows", "panda:a.py::f@9", column="jedi_tasks.status")),
        ],
        "key_froms": [
            _key(2, _source("parameter", "taskSpec") | own),
            _key(3, _source("parameter", "childSpec") | own),
            _key(4, _source("rows", "a.py::f@9") | own),
            _key(6, _source("parameter", "childID")),
            _key(7, _source("parameter", "taskID")),
            _key(9, _source("parameter", "taskID")),
        ],
        "writes": [],
        "write_froms": [],
    }
    found = starts(records, ENTITIES["task"])
    assert dict(found.said) == {"ready": {"a.py:1"}}
    assert found.handed == {"a.py:1", "a.py:3", "a.py:6"}
    assert found.by_value == {"a.py:2", "a.py:5"}
    assert found.written_back == {"a.py:4", "a.py:7"}


BETWEEN = """\
def f(self):
    self.cur.execute(sql)
    res = self.cur.fetchall()
    kept = {}
    for taskID, status in res:
        skip = False
        if status == "x":
            skip = True
        if skip:
            continue
        kept[taskID] = status
    out = []
    for taskID in kept:
        try:
            self.look(taskID)
        except Exception:
            continue
        out.append(taskID)
    return out
"""


def test_the_ifs_after_a_pick_are_listed_back_to_the_loop_over_its_rows(tmp_path):
    (tmp_path / "a.py").write_text(BETWEEN)
    said = Between(Code({"defs": []}, tmp_path), "a.py:2", {"a.py:18"}).to_json()
    assert said["whole"]
    assert said["lines"] == [[11, ["not (skip)"]], [18, []]]
    flags = dict(said["flags"])
    assert flags[8] == ["skip = True", "status == 'x'"]
    assert flags[17][0].startswith("an error at 14 to 17, then continue")


def test_a_list_is_taken_whole_only_where_the_def_makes_it():
    leaf = {
        "subject": "tab.status",
        "values": [
            {
                "kind": "bind",
                "text": ":s__in",
                "constant": value,
                "base": "",
                "needs": [],
                "said": "",
            }
            for value in ("ready", "running")
        ],
    }
    site = {
        "name": "panda:a.py::f@4",
        "owner": "a.py::f",
        "tables": ["T"],
        "condition_trees": [leaf],
        "unresolved": [],
        "call_readings": [
            {
                "not_run": "",
                "chain": ["b.py:1"],
                "condition_trees": [leaf],
                "as_statement": True,
                "constants": {},
                "tables": [],
            }
        ],
    }
    records = {"read_sites": [site], "parameter_froms": []}

    def held(one_list):
        return read(records, one_list)["a.py:4"].callers["b.py:1"].binds["s__in"].held

    assert held({}) == (["ready"], ["running"])
    assert held({"a.py:4": {"s__in"}}) == (["ready", "running"],)
