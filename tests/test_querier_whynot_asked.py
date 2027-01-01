"""A stuck question with a ``to``: its rows asked of a stand-in for PanDA's table reads, and what is said of them."""

import asyncio
import datetime
import json
import subprocess
import sys

import pytest

from bamboo.querier import contract as C
from bamboo.querier import intake as I
from bamboo.querier.whynot import answer as W
from bamboo.querier.whynot import reads as R
from bamboo.querier.whynot.__main__ import ReadsMismatch, ask, held
from bamboo.querier.whynot.book import Book
from bamboo.querier.whynot.entity import ENTITIES
from bamboo.querier.whynot.fit import Form
from bamboo.querier.whynot.others import unlinked

NOW = datetime.datetime(2026, 12, 31, 12)
READY, QUEUE, OUTSIDE = "p.py:10", "p.py:20", "p.py:30"
TASK_ID = 7


def book(**more):
    given = {
        "dump": "d",
        "pin": "p",
        "ways": {
            "task": {
                "running": [
                    {"end": "select", "why": at, "src": "const"}
                    for at in (READY, QUEUE)
                ]
                + [{"end": "API", "why": OUTSIDE, "src": "const"}]
            },
            "job": {"holding": [{"end": "select", "why": QUEUE, "src": "const"}]},
        },
        "forms": {
            READY: [
                Form(
                    "c",
                    "SELECT t.jediTaskID,t.errorDialog FROM {}.JEDI_Tasks t,{}.JEDI_Datasets d WHERE "
                    "t.jediTaskID=d.jediTaskID AND d.status=:d AND t.modificationTime<CURRENT_DATE-INTERVAL '60' MINUTE",
                    {"d": "ready"},
                )
            ],
            QUEUE: [
                Form(
                    "c",
                    "SELECT t.jediTaskID FROM {}.JEDI_Tasks t,{}.JEDI_Work_Queue q WHERE "
                    "t.workQueue_ID=q.queue_id AND q.queue_name=:n",
                    {"n": "prod"},
                )
            ],
        },
        "earlier": {},
        "between": {},
        "own_writes": {},
        "reads": {
            READY: {"tables": ["jedi_tasks", "jedi_datasets"], "whole": True},
            QUEUE: {"tables": ["jedi_tasks", "jedi_work_queue"], "whole": True},
        },
        "other_rows": {},
        "facts": {},
        "marks": {},
        "defs": {},
        "messages": {"sends": {}, "by": {}},
        "by_value": {},
        "dropped": {},
        "unlinked": {},
        "schema": {
            "jedi_tasks": [
                *("errordialog", "jeditaskid", "lockedby", "modificationtime"),
                *("status", "workqueue_id"),
            ],
            "jedi_datasets": ["datasetid", "jeditaskid", "status"],
            "jedi_work_queue": ["queue_id", "queue_name"],
            "jobsactive4": ["jeditaskid", "jobstatus", "modificationtime", "pandaid"],
        },
    }
    return Book(**{**given, **more})


class Panda:
    """Answers table reads from *rows*; *becomes*: request number -> what the rows are from then on."""

    def __init__(self, rows, becomes=None, **answers):
        self.rows, self.becomes, self.answers, self.asked = (
            rows,
            becomes or {},
            answers,
            [],
        )

    async def __call__(self, queries):
        self.asked.append(queries)
        self.rows = self.rows | self.becomes.get(len(self.asked), {})
        assert len(queries) <= R.MOST_QUERIES
        when = NOW + datetime.timedelta(minutes=len(self.asked))
        return {
            "success": True,
            "data": {
                "as_of": {"__datetime__": when.isoformat()},
                "answers": [self.one(q) for q in queries],
            },
        }

    def one(self, query):
        (table,), ((column, op, value),) = query["tables"], query["where"]
        if table in self.answers:
            return self.answers[table]
        values = value if op == "in" else [value]
        rows = [
            {c: row[c] for c in query["columns"]}
            for row in self.rows[table]
            if row[column] in values
        ]
        return done(table, rows)


def done(table, rows, cut=False):
    tables = [{"table": table.upper(), "rows": rows, "truncated": cut}]
    return {"status": "done", "truncated": cut, "tables": tables}


def rows(**task):
    own = {
        "jeditaskid": TASK_ID,
        "status": "ready",
        "lockedby": None,
        "workqueue_id": 3,
        "modificationtime": {
            "__datetime__": (NOW - datetime.timedelta(hours=2)).isoformat()
        },
    }
    return {
        "jedi_tasks": [own | task],
        "jedi_datasets": [{"datasetid": 1, "jeditaskid": TASK_ID, "status": "ready"}],
        "jedi_work_queue": [
            {"queue_id": 3, "queue_name": "test"},
            {"queue_id": 4, "queue_name": "prod"},
        ],
    }


def question(**more):
    given = {"kind": "stuck", "subject": "JediTaskSpec.status", "key": str(TASK_ID)}
    return {**given, "observed": "ready", "to": "running", **more}


def result_of(tmp_path, panda, made=None, **more):
    ended = asyncio.run(ask(question(**more), made or book(), panda, tmp_path))
    if ended != "answered":
        return ended
    return json.loads((tmp_path / "result.json").read_text())


def says(result):
    return {w["at"]: w["says"] for w in result["why_not"]["ways"] if "says" in w}


def test_the_rows_are_read_and_every_way_is_said(tmp_path):
    panda = Panda(rows())
    result = result_of(tmp_path, panda)
    assert says(result) == {READY: "picked", QUEUE: "not-picked"}
    why = result["why_not"]
    assert why["whole"] == {
        "kinds": {"call": 1, "select": 2},
        "says": {"not-picked": 1, "picked": 1},
        "not_traced": 0,
        "not_read": 0,
    }
    (way,) = [w for w in why["ways"] if w["at"] == QUEUE]
    assert way["fails"] == [
        {
            "text": "q.queue_name = :n",
            "now": {"jedi_work_queue.queue_name": ["test"]},
            "against": [{"n": "prod"}],
        }
    ]
    assert why["as_of"] == ["2026-12-31 12:01:00", "2026-12-31 12:02:00"]
    assert result["outcome"]["code"]["form"] == C.WHY_NOT_LAID
    first, second = panda.asked
    # the own row first, and its status and times again with the rest
    assert [q["tables"] for q in first] == [["jedi_tasks"]]
    assert second[0]["columns"] == [
        *("jeditaskid", "lockedby", "modificationtime", "status"),
    ]
    by = {q["tables"][0]: q["where"] for q in second[1:]}
    assert by == {
        "jedi_datasets": [["jeditaskid", "=", TASK_ID]],
        "jedi_work_queue": [["queue_id", "=", 3]],
    }
    # what only comes back from a SELECT is not asked for
    assert "errordialog" not in first[0]["columns"]
    out = (tmp_path / "out.txt").read_text().splitlines()
    assert out[:3] == [
        "question stuck JediTaskSpec.status 7 observed ready",
        "to running",
        "rows as of 2026-12-31 12:01:00, 2026-12-31 12:02:00",
    ]
    assert f"way select {QUEUE} not-picked; q.queue_name = :n" in out


@pytest.mark.parametrize(
    "answer, state, said",
    [
        (done("jedi_datasets", []), "whole", "no-row"),
        (done("jedi_datasets", [], cut=True), "cut", "cannot-say"),
        (
            {"status": "rejected", "rule": "unknown_table"},
            "not-allowed",
            "cannot-say",
        ),
        ({"status": "rejected", "rule": "no_index"}, "not-read", "cannot-say"),
        ({"status": "deadline"}, "not-read", "cannot-say"),
    ],
)
def test_a_table_not_read_whole_is_not_an_empty_one(tmp_path, answer, state, said):
    result = result_of(tmp_path, Panda(rows(), jedi_datasets=answer))
    assert says(result)[READY] == said
    tables = {t["name"]: t["state"] for t in result["why_not"]["tables"]}
    assert tables["jedi_datasets"] == state


@pytest.mark.parametrize("change", [{"status": "running"}, {"lockedby": "someone"}])
def test_nothing_is_said_of_a_row_that_changed_while_it_was_read(tmp_path, change):
    result = result_of(tmp_path, Panda(rows(), {2: rows(**change)}))
    assert result["why_not"]["rows_changed"] is True
    assert result["why_not"]["ways"] == []


@pytest.mark.parametrize(
    "more, form",
    [
        ({"subject": "JediTaskSpec.lockedBy"}, I.TO_NOT_A_STATUS),
        ({"to": "ready"}, I.TO_IS_HELD),
        ({"observed": "done"}, I.VALUE_NOT_HELD),
        ({"key": "8"}, I.ROW_MISSING),
    ],
)
def test_the_stops(tmp_path, more, form):
    assert result_of(tmp_path, Panda(rows()), **more) == f"stopped: {form}"
    assert json.loads((tmp_path / "stop.json").read_text())["form"] == form
    assert not (tmp_path / "result.json").exists()


def test_a_status_no_place_spells_is_answered_and_told(tmp_path):
    made = book()
    made.ways["task"][W.ANY] = []
    result = result_of(tmp_path, Panda(rows()), made, to="nowhere")
    assert result["why_not"]["to_known"] is False


def test_the_answers_held_serve_the_same_questions_alone(tmp_path):
    first = result_of(tmp_path / "a", Panda(rows()))
    kept = tmp_path / "a" / "reads.jsonl"
    assert result_of(tmp_path / "b", held(kept)) == first
    with pytest.raises(ReadsMismatch):
        result_of(tmp_path / "c", held(kept), key="9")


def test_people_are_never_read_and_each_query_is_by_one_thing():
    made = book()
    made.forms[READY].append(Form("c", "SELECT 1 FROM {}.users WHERE name=:n", {}))
    made.reads[READY]["tables"].append("users")
    made.schema["users"] = ["name"]
    reading = R.Reading(made, "task", TASK_ID, "running")
    panda = Panda(rows())
    for queries in reading.requests():
        reading.took(asyncio.run(panda(queries))["data"])
    said = {t.name: (t.state, t.why) for t in reading.laid().tables}
    assert said["users"] == ("not-read", "never read")
    assert all(q["tables"] != ["users"] for asked in panda.asked for q in asked)


def test_a_select_that_joins_a_table_by_something_else_says_nothing_of_it(tmp_path):
    made = book()
    assert unlinked(made.forms, made.reads) == {}
    text = (
        "SELECT 1 FROM {}.JEDI_Tasks t,{}.JEDI_Work_Queue q WHERE t.status=q.queue_name"
    )
    made.forms[QUEUE] = [Form("c", text, {})]
    made.unlinked = unlinked(made.forms, made.reads)
    assert made.unlinked == {QUEUE: ["jedi_work_queue"]}
    assert says(result_of(tmp_path, Panda(rows()), made))[QUEUE] == "cannot-say"


def test_the_words_of_the_contract_are_those_of_the_code():
    says = {W.PICKED, W.FITS_OTHERS_DECIDE, W.DEPENDS, W.NOT_PICKED, W.NO_ROW}
    assert set(C.WHY_NOT_SAYS) == says | {W.CANNOT_SAY}
    ties = {W.PICKS, W.PICKS_NONE, W.WAITS, W.OTHER_ROWS, W.UNSETTLED, W.NOT_FOUND}
    assert set(C.WHY_NOT_TIES) == ties
    assert set(C.WHY_NOT_TABLES) == {R.WHOLE, R.CUT, R.NOT_ALLOWED, R.NOT_READ}
    assert set(ENTITIES) == {"task", "job"}


LEADS = {"also": ["b"], "handed": False}
SETS = {"at": "p.py:9", "also": ["b"], "any": False, "only": True}


@pytest.mark.parametrize(
    "way, table, why",
    [
        ({"says": "not-picked"}, {}, "no reason"),
        ({"says": "depends", "open": []}, {}, "nothing open"),
        ({"says": "maybe"}, {}, "says"),
        ({"says": "no-row", "no_row": ["t"]}, {"state": "cut", "why": "c"}, "not read"),
        ({"tie": {"kind": "none"}}, {}, "tie"),
        ({}, {"state": "cut", "why": ""}, "no why"),
        ({"leads_to": None}, {}, "is not said"),
        ({"leads_to": {"also": ["a"], "handed": False}}, {}, "is not said"),
        ({"may_set": SETS | {"also": []}}, {}, "names none"),
        ({"may_set": SETS | {"also": ["c"]}}, {}, "does not lead to"),
        ({"may_set": SETS}, {}, None),
    ],
)
def test_the_checker_refuses_what_is_said_without_its_ground(way, table, why):
    good = {"kind": "select", "at": "p.py:1", "says": "picked", "leads_to": LEADS}
    said = {
        "to": "a",
        "tables": [{"name": "t", "state": "whole", "rows": 0, "why": ""} | table],
        "rows_changed": False,
        "ways": [good | way],
    }
    result = {"question": question(), "limits": dict.fromkeys(C.WHY_NOT_LIMITS)}
    if why is None:
        C.check_why_not(result | {"why_not": said})
        return
    with pytest.raises(C.WhyNotMismatch, match=why):
        C.check_why_not(result | {"why_not": said})


def test_asking_and_answering_do_not_load_what_makes_the_book():
    """Only making the book, once a pin, works on the map's inside."""
    code = (
        "import sys, bamboo.querier.whynot.__main__ as _;"
        "print(*(m for m in ('make', 'texts', 'walk')"
        " if 'bamboo.querier.whynot.' + m in sys.modules))"
    )
    ran = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert ran.stdout.strip() == ""
