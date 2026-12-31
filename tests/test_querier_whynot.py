"""Why a task or a job does not go on to a status: the conditions laid on the rows, and the tie to the earlier SELECT."""

import pytest

from bamboo.querier.whynot.answer import (
    OTHER_ROWS,
    PICKS,
    PICKS_NONE,
    Answerer,
    Question,
)
from bamboo.querier.whynot.before import MOST_STATES, Write, changed, states
from bamboo.querier.whynot.book import ANY, Book, BookMismatch
from bamboo.querier.whynot.conditions import Rows
from bamboo.querier.whynot.fit import (
    CANNOT_SAY,
    DEPENDS,
    NO_ROW,
    NOT_PICKED,
    PICKED,
    Form,
    fit,
)
from bamboo.querier.whynot.statement import Reader

SCHEMA = {
    "jedi_tasks": {"jeditaskid", "status", "vo", "modificationtime"},
    "jedi_datasets": {"jeditaskid", "datasetid", "type", "status", "site"},
}
TASK = {
    "jeditaskid": 1,
    "status": "ready",
    "vo": "atlas",
    "modificationtime": {"ago": 60},
}


def laid(text, rows, **known):
    forms = [Form("caller", text, known)]
    return fit("a.py:1", forms, Reader(SCHEMA), [Rows(rows)])


def dataset(number, kind, status):
    return {"jeditaskid": 1, "datasetid": number, "type": kind, "status": status}


JOINED = "SELECT t.jediTaskID FROM {}.JEDI_Tasks t,{}.JEDI_Datasets d WHERE t.jediTaskID=d.jediTaskID "


@pytest.mark.parametrize(
    "where, known, says",
    [
        ("status=:s", {"s": "ready"}, PICKED),
        ("status=:s", {"s": "done"}, NOT_PICKED),
        ("status=:s", {}, DEPENDS),
        (
            "status=:s AND vo=:vo",
            {"s": "done"},
            NOT_PICKED,
        ),  # one that fails settles it
        ("status IN (:a,:b)", {"a": "done", "b": "ready"}, PICKED),
        ("modificationTime<CURRENT_DATE-1", {}, NOT_PICKED),
        ("modificationTime<CURRENT_DATE-INTERVAL '30' MINUTE", {}, PICKED),
        (
            "{}=:{} AND status=:s",
            {"s": "ready"},
            DEPENDS,
        ),  # the column is the caller's: open alone
        ("{}=:{} AND status=:s", {"s": "done"}, NOT_PICKED),
        (
            "modificationTime<CURRENT_DATE-1/48",
            {},
            DEPENDS,
        ),  # a division is not read
        ("status LIKE :s", {"s": "read%"}, PICKED),
    ],
)
def test_one_row(where, known, says):
    assert (
        laid(
            f"SELECT jediTaskID FROM {{}}.JEDI_Tasks WHERE {where}",
            {"jedi_tasks": [TASK]},
            **known,
        ).says
        == says
    )


def test_two_conditions_met_on_different_rows_pick_nothing():
    text = JOINED + "AND d.type=:t AND d.status=:s"
    apart = [dataset(1, "input", "done"), dataset(2, "output", "ready")]
    got = laid(
        text, {"jedi_tasks": [TASK], "jedi_datasets": apart}, t="input", s="ready"
    )
    assert got.says == NOT_PICKED
    # neither condition fails on every row, and no row meets both
    assert [f.text for f in got.ways[0].fails] == [
        "no one row meets both (d.type = :t) AND (d.status = :s)"
    ]
    both = [*apart, dataset(3, "input", "ready")]
    assert (
        laid(
            text, {"jedi_tasks": [TASK], "jedi_datasets": both}, t="input", s="ready"
        ).says
        == PICKED
    )


def update(sets, takes=None, **known):
    if takes:
        takes = f"SELECT 1 FROM jedi_tasks WHERE {takes}"
    return Write("a.py:1", "jedi_tasks", sets, takes, known)


HELD = "SELECT jediTaskID FROM {}.JEDI_Tasks WHERE status=:s"
OLD = " AND modificationTime<CURRENT_DATE-INTERVAL '30' MINUTE"


@pytest.mark.parametrize(
    "text, writes, says",
    [
        # what the row holds now does not fit, and what the run makes of it does
        (HELD, [update({"status": ":new"}, new="done")], DEPENDS),
        (HELD, [update({"status": ":new"})], DEPENDS),
        (HELD, [update({"status": ":new"}, new="failed")], NOT_PICKED),
        (HELD, [update({"status": "NULL"})], NOT_PICKED),
        (HELD, [update({"status": "vo"})], NOT_PICKED),
        # its own WHERE keeps the write from this row
        (HELD, [update({"status": ":new"}, "vo=:vo", new="done", vo="x")], NOT_PICKED),
        (HELD, [update({"status": ":new"}, "vo=:vo", new="done")], DEPENDS),
        # one write brings the row to where the next one takes it
        (
            HELD,
            [
                update({"status": "'done'"}, "vo='x'"),
                update({"vo": "'x'"}),
            ],
            DEPENDS,
        ),
        # what is set together is seen together
        (
            HELD + OLD,
            [
                update(
                    {"status": ":new", "modificationtime": "CURRENT_DATE"}, new="done"
                )
            ],
            NOT_PICKED,
        ),
    ],
)
def test_a_select_leaves_a_row_out_only_if_it_does_so_after_the_runs_own_writes(
    text, writes, says
):
    held = states(Rows({"jedi_tasks": [TASK]}), writes, Reader(SCHEMA))
    forms = [Form("caller", text, {"s": "done"})]
    got = fit("a.py:1", forms, Reader(SCHEMA), held, ", ".join(changed(held)))
    assert got.says == says
    if says == DEPENDS:
        assert {o.kind for o in got.ways[0].open} == {"written"}


def test_a_row_that_fits_now_may_not_after_the_runs_own_write():
    held = states(
        Rows({"jedi_tasks": [TASK]}), [update({"status": "'x'"})], Reader(SCHEMA)
    )
    forms = [Form("caller", HELD, {"s": "ready"})]
    assert fit("a.py:1", forms, Reader(SCHEMA), held).says == DEPENDS


def test_a_write_may_take_one_of_two_rows():
    rows = {"jedi_tasks": [TASK]}
    rows["jedi_datasets"] = [dataset(1, "input", "a"), dataset(2, "input", "a")]
    has = "EXISTS (SELECT 1 FROM {}.JEDI_Datasets d WHERE d.jediTaskID=t.jediTaskID AND d.status='%s')"
    text = (
        f"SELECT t.jediTaskID FROM {{}}.JEDI_Tasks t WHERE {has % 'a'} AND {has % 'b'}"
    )
    for where, says in (("datasetID=:d", DEPENDS), ("jediTaskID=:id", NOT_PICKED)):
        takes = f"SELECT 1 FROM jedi_datasets WHERE {where}"
        write = Write("a.py:1", "jedi_datasets", {"status": "'b'"}, takes, {})
        held = states(Rows(rows), [write], Reader(SCHEMA))
        forms = [Form("caller", text, {})]
        assert fit("a.py:1", forms, Reader(SCHEMA), held).says == says


def test_past_a_number_of_states_the_columns_written_are_not_known():
    writes = [update({"vo": f"'{n}'"}) for n in range(MOST_STATES + 1)]
    held = states(Rows({"jedi_tasks": [TASK]}), writes, Reader(SCHEMA))
    assert len(held) == 2 and changed(held) == ["jedi_tasks.vo"]
    text = "SELECT jediTaskID FROM {}.JEDI_Tasks WHERE vo='z' AND status=:s"
    for status, says in (("ready", DEPENDS), ("done", NOT_PICKED)):
        forms = [Form("caller", text, {"s": status})]
        assert fit("a.py:1", forms, Reader(SCHEMA), held).says == says


def test_a_condition_is_worked_out_once_for_all_texts():
    rows = Rows({"jedi_tasks": [TASK], "jedi_datasets": [dataset(1, "input", "ready")]})
    texts = [JOINED + "AND d.type=:t " + "AND d.status=:s " * n for n in range(4)]
    fit(
        "a.py:1",
        [Form("c", t, {"t": "input", "s": "ready"}) for t in texts],
        Reader(SCHEMA),
        [rows],
    )
    assert len([k for k in rows.pairings if k[-1] != "count"]) == 3


def test_not_exists_is_one_condition():
    inner = "(SELECT 1 FROM {}.JEDI_Datasets d WHERE d.jediTaskID=t.jediTaskID AND d.status=:s)"
    text = f"SELECT jediTaskID FROM {{}}.JEDI_Tasks t WHERE NOT EXISTS {inner}"
    rows = {
        "jedi_tasks": [TASK],
        "jedi_datasets": [dataset(1, "input", "ready"), dataset(2, "input", "done")],
    }
    got = laid(text, rows, s="ready")
    assert got.says == NOT_PICKED and len(got.ways[0].fails) == 1
    assert laid(text, rows, s="failed").says == PICKED
    assert laid(text, rows).says == DEPENDS


def test_a_left_join_keeps_the_row():
    text = (
        "SELECT t.jediTaskID FROM {}.JEDI_Tasks t LEFT JOIN {}.JEDI_Datasets d ON t.jediTaskID=d.jediTaskID "
        "WHERE t.status=:s"
    )
    assert (
        laid(text, {"jedi_tasks": [TASK], "jedi_datasets": []}, s="ready").says
        == PICKED
    )


def test_what_was_not_read_is_said_open():
    rows = {"jedi_tasks": [{k: v for k, v in TASK.items() if k != "vo"}]}
    got = laid("SELECT jediTaskID FROM {}.JEDI_Tasks WHERE vo=:vo", rows, vo="atlas")
    assert got.says == DEPENDS and got.ways[0].open[0].kind == "row"
    assert (
        laid(JOINED + "AND d.type=:t", {"jedi_tasks": [TASK]}, t="input").says
        == CANNOT_SAY
    )
    rows = {"jedi_tasks": [TASK], "jedi_datasets": []}
    assert laid(JOINED + "AND d.type=:t", rows, t="input").says == NO_ROW
    whole = laid("SELECT jediTaskID FROM {}.JEDI_Tasks WHERE {}", rows)
    assert whole.says == DEPENDS and whole.ways[0].open[0].text.startswith(
        "(the whole text)"
    )


def test_too_many_pairings_are_not_worked_out(monkeypatch):
    monkeypatch.setattr("bamboo.querier.whynot.conditions.MOST_PAIRINGS", 1)
    rows = {
        "jedi_tasks": [TASK],
        "jedi_datasets": [dataset(1, "input", "ready"), dataset(2, "input", "ready")],
    }
    assert laid(JOINED, rows).says == DEPENDS


# ---------------------------------------------------------------------------------------------------- whole answers

WRITER, EARLIER = "w.py:10", "e.py:20"
WRITE = Write("w.py:9", "jedi_tasks", {"status": ":new"}, None, {})


def book(**more):
    source = {"select": [EARLIER], "cols": {EARLIER: ["jedi_tasks.jeditaskid"]}}
    source |= {k: [] for k in ("message", "API", "newrow", "stop", "missed")}
    given = {
        "dump": "d",
        "pin": "p",
        "ways": {
            "task": {"running": [{"end": "select", "why": WRITER, "src": "const"}]}
        },
        "forms": {
            WRITER: [
                Form(
                    "c",
                    "SELECT status FROM {}.JEDI_Tasks WHERE jediTaskID=:id AND status=:s",
                    {"s": "ready"},
                )
            ],
            EARLIER: [
                Form(
                    "c",
                    "SELECT jediTaskID FROM {}.JEDI_Tasks WHERE vo=:vo",
                    {"vo": "atlas"},
                )
            ],
        },
        "earlier": {WRITER: {"task": source}},
        "between": {},
        "own_writes": {},
        "reads": {
            end: {"tables": ["jedi_tasks"], "whole": True} for end in (WRITER, EARLIER)
        },
        "other_rows": {},
        "facts": {},
        "marks": {},
        "defs": {},
        "messages": {"sends": {}, "by": {}},
        "by_value": {},
        "dropped": {},
        "unlinked": {},
        "schema": {t: sorted(c) for t, c in SCHEMA.items()},
    }
    return Book(**{**given, **more})


def asked(made, task=TASK, whole=True):
    pairs = frozenset({("jedi_tasks", "task")} if whole else ())
    return Answerer(made).answer(
        Question("task", "running", {"jedi_tasks": [task]}, pairs)
    )


def test_an_open_id_is_tied_to_the_select_it_comes_from():
    way = asked(book())["ways"][0]
    assert (way["says"], way["tie"]["kind"], way["tie"]["earlier"]) == (
        DEPENDS,
        PICKS,
        {EARLIER: PICKED},
    )
    assert asked(book(), {**TASK, "vo": "cms"})["ways"][0]["tie"]["kind"] == PICKS_NONE


def test_a_write_whose_id_comes_from_a_select_that_leaves_the_row_out_does_not_run():
    write = Write(
        "w.py:9",
        "jedi_tasks",
        {"status": ":new"},
        None,
        {"new": "x"},
        ("task", (EARLIER,)),
    )
    first = Write("e.py:19", "jedi_tasks", {"vo": ":vo"}, None, {"vo": "atlas"})
    cms = {**TASK, "vo": "cms"}

    def says(made, task, **more):
        return asked(made, task, **more)["ways"][0].get("written_first")

    made = book(own_writes={WRITER: [write]})
    assert says(made, TASK) == ["jedi_tasks.status"]
    assert says(made, cms) is None
    assert says(made, cms, whole=False)  # another row of the task may be taken
    # the def may have made the row one that SELECT takes
    assert says(book(own_writes={WRITER: [write], EARLIER: [first]}), cms)
    # nor is anything said where a later line writes
    late = first._replace(at="e.py:21", by=("task", (EARLIER,)))
    assert says(book(own_writes={WRITER: [write], EARLIER: [late]}), cms)


def test_no_way_is_shut_by_rows_that_were_not_all_asked_for():
    tie = asked(book(), {**TASK, "vo": "cms"}, whole=False)["ways"][0]["tie"]
    assert tie["kind"] == OTHER_ROWS and tie["not_asked"] == ["jedi_tasks by task id"]


def test_the_maps_word_on_the_status_shuts_a_select():
    facts = {WRITER: {"restricts": {"JediTaskSpec.status": ["defined"]}, "refuses": {}}}
    way = asked(book(facts=facts))["ways"][0]
    assert way["says"] == NOT_PICKED and way["map_says"]["only"] == ["defined"]
    # not where the run writes the status itself first
    assert (
        asked(book(facts=facts, own_writes={WRITER: [WRITE]}))["ways"][0]["says"]
        == DEPENDS
    )


def test_the_whole_counts_only_ways_from_constants():
    ways = {
        "task": {
            "running": [
                {"end": "select", "why": WRITER, "src": "handed"},
                {"end": "API", "why": "set"},
            ]
        }
    }
    says = asked(book(ways=ways))["says"]
    assert says == {
        "status_from": "the code",
        "open": False,
        "selects": 0,
        "not_read": 0,
        "waits_for_calls": 1,
    }


def test_where_no_constant_writes_the_status_the_handed_ways_count():
    ways = {"task": {ANY: [{"end": "select", "why": WRITER, "src": "handed"}]}}
    got = asked(book(ways=ways))
    assert not got["to_known"]
    assert got["says"]["status_from"] == "the caller"
    assert got["says"]["open"] and got["says"]["selects"] == 1


def test_a_select_without_a_text_cannot_be_said():
    assert asked(book(forms={}))["ways"][0]["says"] == CANNOT_SAY


def test_a_book_of_another_dump_is_refused(tmp_path):
    import json

    path = tmp_path / "book.json"
    path.write_text(json.dumps(book().to_json()))
    assert Book.opened(path, "d").forms == book().forms
    with pytest.raises(BookMismatch):
        Book.opened(path, "another")


def test_a_not_exists_on_a_table_not_read_is_not_taken_as_met():
    inner = "(SELECT 1 FROM {}.JEDI_Datasets d WHERE d.jediTaskID=t.jediTaskID)"
    text = f"SELECT jediTaskID FROM {{}}.JEDI_Tasks t WHERE NOT EXISTS {inner}"
    assert laid(text, {"jedi_tasks": [TASK]}).says == DEPENDS
    assert laid(text, {"jedi_tasks": [TASK], "jedi_datasets": []}).says == PICKED


def test_a_left_join_of_a_table_not_read_is_not_taken_as_empty():
    text = (
        "SELECT t.jediTaskID FROM {}.JEDI_Tasks t LEFT JOIN {}.JEDI_Datasets d "
        "ON t.jediTaskID=d.jediTaskID WHERE d.datasetID IS NULL"
    )
    assert laid(text, {"jedi_tasks": [TASK]}).says != PICKED
    assert laid(text, {"jedi_tasks": [TASK], "jedi_datasets": []}).says == PICKED


T1 = {"jedi_tasks": [TASK]}


def one_dataset(**more):
    return T1 | {"jedi_datasets": [{"jeditaskid": TASK["jeditaskid"], **more}]}


@pytest.mark.parametrize(
    "text",
    [
        "SELECT t.jediTaskID FROM JEDI_Tasks t LEFT JOIN (SELECT jediTaskID FROM JEDI_Datasets WHERE type='zz') s "
        "ON s.jediTaskID=t.jediTaskID",
        "SELECT t.jediTaskID FROM JEDI_Tasks t,(SELECT COUNT(*) n FROM JEDI_Datasets WHERE type='zz') s",
        "SELECT t.jediTaskID FROM JEDI_Tasks t,JEDI_Datasets d WHERE t.jediTaskID=d.jediTaskID(+) AND d.type(+)='zz'",
        "WITH s AS (SELECT jediTaskID FROM JEDI_Datasets WHERE type='zz') SELECT t.jediTaskID FROM JEDI_Tasks t "
        "LEFT JOIN s ON s.jediTaskID=t.jediTaskID",
    ],
)
def test_what_takes_no_row_away_never_says_not_picked(text):
    assert laid(text, one_dataset(type="input")).says == DEPENDS


@pytest.mark.parametrize(
    "text",
    [
        "SELECT t.jediTaskID FROM JEDI_Tasks t JOIN JEDI_Datasets d USING(jediTaskID)",
        "SELECT t.jediTaskID FROM JEDI_Tasks t NATURAL JOIN JEDI_Datasets d",
        "SELECT t.jediTaskID FROM JEDI_Tasks t WHERE t.jediTaskID IN "
        "(SELECT jediTaskID FROM JEDI_Datasets WHERE type='zz' AND rownum<=1)",
    ],
)
def test_a_join_or_a_cut_that_is_not_read_never_says_picked(text):
    rows = T1 | {"jedi_datasets": [{"jeditaskid": -1, "type": "input"}]}
    assert laid(text, rows).says == DEPENDS


def test_a_use_of_rownum_not_read_leaves_the_other_conditions_read():
    text = "SELECT jediTaskID FROM JEDI_Tasks WHERE status='zz' AND (rownum<=1 OR jediTaskID=1)"
    assert laid(text, T1).says == NOT_PICKED


SITE = "SELECT t.jediTaskID FROM JEDI_Tasks t,JEDI_Datasets d WHERE t.jediTaskID=d.jediTaskID AND d.type='in' AND d.site='A'"


@pytest.mark.parametrize("site", ["A", None])
def test_a_column_the_run_writes_first_leaves_its_condition_open(site):
    rows = one_dataset(type="in", site=site)
    rows["jedi_datasets"] += one_dataset(type="log", site="A")["jedi_datasets"]
    write = Write("a.py:1", "jedi_datasets", {"site": ":site"}, None, {})
    held = states(Rows(rows), [write], Reader(SCHEMA))
    forms = [Form("caller", SITE, {})]
    got = fit("a.py:1", forms, Reader(SCHEMA), held)
    assert got.says == DEPENDS
    assert {o.kind for w in got.ways for o in w.open} == {"written"}


JOB = {"pandaid": 9, "jeditaskid": 1, "jobstatus": "defined"}
OF_A_JOB = "SELECT PandaID FROM {}.jobsDefined4 WHERE jediTaskID=:id"


def of_a_job(earlier, facts, **more):
    """A question on a job whose SELECT takes the task's id from an earlier one over the tasks."""
    made = book(
        ways={"job": {"closed": [{"end": "select", "why": WRITER, "src": "const"}]}},
        forms={
            WRITER: [Form("c", OF_A_JOB, {})],
            EARLIER: [Form("c", earlier, {})],
        },
        facts={EARLIER: facts},
        schema={
            **{t: sorted(c) for t, c in SCHEMA.items()},
            "jobsdefined4": sorted(JOB),
        },
        **more,
    )
    rows = {"jedi_tasks": [TASK], "jobsdefined4": [JOB]}
    pairs = frozenset({("jedi_tasks", "task"), ("jobsdefined4", "job")})
    return Answerer(made).answer(Question("job", "closed", rows, pairs))["ways"][0][
        "tie"
    ]


OF_A_STATUS = "SELECT jediTaskID FROM {}.JEDI_Tasks WHERE status=:doing"
SHUT = {"restricts": {"JediTaskSpec.status": ["aborting"]}, "refuses": {}}


def test_an_earlier_select_is_held_to_the_status_of_the_entity_it_hands_on():
    tie = of_a_job(OF_A_STATUS, SHUT)
    assert tie["kind"] == PICKS_NONE and tie["earlier"] == {EARLIER: NOT_PICKED}
    # the task's own status is one the SELECT may bring
    may = {"restricts": {"JediTaskSpec.status": ["ready"]}, "refuses": {}}
    assert of_a_job(OF_A_STATUS, may)["earlier"] == {EARLIER: DEPENDS}


@pytest.mark.parametrize(
    "text, more",
    [
        # which of the two rows the status is asked of, the map does not say
        (
            "SELECT a.jediTaskID FROM {}.JEDI_Tasks a, {}.JEDI_Tasks b "
            "WHERE b.jediTaskID=a.jediTaskID AND a.status=:doing",
            {},
        ),
        (OF_A_STATUS, {"own_writes": {EARLIER: [WRITE]}}),
    ],
)
def test_that_status_is_not_used_where_it_may_be_another_rows_or_another_times(
    text, more
):
    assert of_a_job(text, SHUT, **more)["earlier"] == {EARLIER: DEPENDS}
