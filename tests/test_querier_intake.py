"""INTAKE (bamboo.querier.intake; design B.1, draft 3.15.105) and ROWS' history rows (laidrows R2).

The rows files, the table records and the map's views are made here, in the shapes of the harness's rows.json and of the
map's records: no real row, no real name.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import pytest

from bamboo.codemap.core.keys import AttributeKey, Corpus, DefKey, Module
from bamboo.codemap.sql.keys import ColumnKey, TableKey
from bamboo.querier import intake as I
from bamboo.querier import laidrows as R

_CORPUS = Corpus("panda", "panda-server")
JOB = DefKey(Module(_CORPUS, "taskbuffer/JobSpec.py"), "JobSpec")
TASK = DefKey(Module(_CORPUS, "taskbuffer/JediTaskSpec.py"), "JediTaskSpec")
KEY = "status-log"  # any premise key: INTAKE reads only that there is one


@dataclass(frozen=True)
class Table:
    name: str
    rows_of: str
    identity: Sequence[str]
    identity_attrs: Sequence[str]
    partitioned_by_attrs: Sequence[str] = ()


TABLES = [
    Table("jobsactive4", "JobSpec", ["pandaid"], ["JobSpec.PandaID"]),
    Table("jobsarchived4", "JobSpec", ["pandaid"], ["JobSpec.PandaID"], ["JobSpec.modificationTime"]),
    Table("jedi_tasks", "JediTaskSpec", ["jeditaskid"], ["JediTaskSpec.jediTaskID"]),
]


@dataclass(frozen=True)
class History:
    attribute: AttributeKey
    followed: Optional[str]


@dataclass(frozen=True)
class Named:
    attribute: Optional[AttributeKey]
    candidates: Sequence[AttributeKey] = ()
    reason: str = ""


def _class(attribute: AttributeKey) -> str:
    assert isinstance(attribute.owner, DefKey)
    return attribute.owner.qualname


@dataclass
class Views:
    histories: list[History] = field(default_factory=lambda: [
        History(AttributeKey(TASK, "attemptNr"), None), History(AttributeKey(TASK, "status"), KEY),
        History(AttributeKey(JOB, "cloud"), None), History(AttributeKey(JOB, "jobStatus"), KEY)])  # fmt: skip
    named: dict[str, Named] = field(default_factory=dict)
    family: Optional[list[str]] = None
    holds: str = "assumed"

    def attribute_named(self, text: str) -> Named:
        cls, name = text.split(".")
        return self.named.get(text) or Named(AttributeKey({"JobSpec": JOB, "JediTaskSpec": TASK}[cls], name))

    def columns_of(self, attribute: AttributeKey) -> list[ColumnKey]:
        return [ColumnKey(TableKey(t.name), attribute.name.lower()) for t in TABLES
                if t.rows_of == _class(attribute)]  # fmt: skip

    def histories_of(self, spec_class: str) -> list[History]:
        return [h for h in self.histories if _class(h.attribute) == spec_class]

    def family_of(self, spec_class: str) -> list[str]:
        return [t.name for t in TABLES if t.rows_of == spec_class] if self.family is None else self.family

    def record_holds(self, history: History) -> str:
        assert history.followed
        return self.holds


class Archive:
    copy_days, drop_days = 1, 2

    def rule_of(self, spec_class: str) -> str:
        return R.TIME_RULE if spec_class == "JobSpec" else R.FREE


def _states(*pairs: tuple[str, str], **more: Any) -> list[dict[str, Any]]:
    return [{"status": s, "time": t[:19], "time_extended": t, **more} for s, t in pairs]


def _rows(states: Sequence[dict[str, Any]] = (), cls: str = "JediTaskSpec", **columns: Any) -> dict[str, Any]:
    ent = {"JediTaskSpec": "task", "JobSpec": "job"}[cls]
    laid = {c: {"value": v, "as_of": "2026-12-05 12:00:00", "clock": "client"} for c, v in columns.items()}
    return {"classes": {"about": "The class each row is.", ent: cls}, "rows": {ent: laid},
            "statuslog": {"states": list(states)}}


def _ask(rows: dict[str, Any], subject: str = "JediTaskSpec.status", observed: str = "pending", kind: str = "default",
         key: str = "7", views: Optional[Views] = None, **more: Any) -> Any:
    question = {"kind": kind, "subject": subject, "observed": observed, "key": key, **more}
    return I.intake(question, rows, views or Views(), TABLES, Archive(), 1, "rows.json")


#: ready, pending, running, pending: two stays of pending, the last one open
LOG = _states(("ready", "2026-12-01 10:00:00.100000"), ("pending", "2026-12-01 10:00:00.200000"),
              ("running", "2026-12-01 11:00:00.300000"), ("pending", "2026-12-02 09:00:00.400000"))


def test_a_late_question_reads_the_row_its_since_names_and_ends_at_a_move():
    got = _ask(_rows(LOG, jediTaskID=7, status="pending"), kind="late", since="2026-12-01 10:00:00.200000")
    assert (got.reading, got.window_end, got.value) == (I.NOT_OUT, I.MOVE, "pending")
    assert got.since == datetime.datetime(2026, 12, 1, 10, 0, 0, 200000) and got.since_shows_value
    assert got.token.at == "/statuslog/states/1/status" and got.held is None
    assert got.identity == ((AttributeKey(TASK, "jediTaskID"), 7),) and got.tables == (TableKey("jedi_tasks"),)


def test_a_stuck_question_ends_at_the_fetch_and_takes_no_since():
    got = _ask(_rows(LOG, jediTaskID=7, status="pending"), kind="stuck")
    assert (got.reading, got.window_end, got.value) == (I.NOT_OUT, I.FETCH, "pending")
    stop = _ask(_rows(LOG, jediTaskID=7, status="pending"), kind="stuck", since="2026-12-01 10:00:00.200000")
    assert stop.form == I.SINCE_ON_STUCK


def test_a_stuck_question_on_a_row_that_moved_on_before_the_fetch_stops():
    """The history holds a stay of the value, and it ended: a window to the fetch would say it was held until then."""
    rows = _rows(LOG[:3], jediTaskID=7, status="running")
    stop = _ask(rows, kind="stuck")
    assert (stop.form, stop.found) == (I.VALUE_NOT_HELD, "running")
    assert _ask(rows).window_end == I.MOVE  # a default question asks about the latest stay


def test_a_late_question_with_no_since_names_no_stay():
    # the row holds the value and the history holds a stay of it: neither says which stay is asked about (R1628 2)
    stop = _ask(_rows(LOG, jediTaskID=7, status="pending"), kind="late")
    assert (stop.form, stop.need) == (I.SINCE_NOT_FOUND, None) and "no since" in stop.why


def test_a_row_with_no_table_of_a_family_to_be_in_stops():
    stop = _ask(_rows(LOG, jediTaskID=7, status="pending"), views=Views(family=[]))
    assert (stop.form, stop.need) == (I.ROW_MISSING, None) and "family" in stop.why


@pytest.mark.parametrize("since, end", [("2026-12-01 10:00:00.200000", I.MOVE),
                                        ("2026-12-02 09:00:00.400000", I.FETCH)])  # fmt: skip
def test_an_into_window_ends_at_a_move_only_where_a_later_row_holds_another_value(since, end):
    assert _ask(_rows(LOG, jediTaskID=7, status="pending"), since=since).window_end == end


def test_a_since_row_with_another_value_stops_and_never_falls_through_to_the_row_or_the_history():
    # the row holds pending now and the history holds it twice: both would answer for a time not asked (R1623 5)
    stop = _ask(_rows(LOG, jediTaskID=7, status="pending"), since="2026-12-01 11:00:00.300000")
    assert (stop.form, stop.found, stop.found_at) == (I.VALUE_NOT_HELD, "running", "2026-12-01 11:00:00.300000")


def test_a_since_that_names_no_row_or_a_row_repeating_the_value_begins_no_stay():
    rows = _rows(LOG, jediTaskID=7, status="pending")
    stop = _ask(rows, kind="late", since="2026-12-01 10:00:00")  # the second alone is not the fine time
    assert (stop.form, stop.need) == (I.SINCE_NOT_FOUND, I.HISTORY)
    twice = LOG + _states(("pending", "2026-12-02 10:00:00.500000"))
    stop = _ask(_rows(twice, jediTaskID=7, status="pending"), kind="late", since="2026-12-02 10:00:00.500000")
    assert stop.form == I.SINCE_NOT_FOUND and "repeats" in stop.why


def test_with_no_since_the_laid_value_types_v_and_the_text_is_never_decoded():
    got = _ask(_rows(jediTaskID=7, coreCount=8), "JediTaskSpec.coreCount", "8")
    assert got.value == 8 and isinstance(got.value, int) and got.window_end == I.FETCH and got.held.laid.value == 8
    assert _ask(_rows(jediTaskID=7, oldStatus=None), "JediTaskSpec.oldStatus", "None").value is None
    stop = _ask(_rows(jediTaskID=7, splitRule="SS=5"), "JediTaskSpec.splitRule", "scoutSuccessRate=5")
    assert (stop.form, stop.found, stop.found_at) == (I.VALUE_NOT_HELD, "SS=5", "2026-12-05 12:00:00")


def test_a_followed_attribute_the_row_no_longer_holds_is_read_from_its_latest_stay():
    log = LOG + _states(("pending", "2026-12-02 10:00:00.500000"), ("done", "2026-12-03 10:00:00.600000"))
    got = _ask(_rows(log, jediTaskID=7, status="done"))
    assert (got.value, got.window_end, got.token.at) == ("pending", I.MOVE, "/statuslog/states/3/status")  # not 4
    assert _ask(_rows(log, jediTaskID=7, status="done"), observed="broken").form == I.VALUE_NOT_HELD


@pytest.mark.parametrize("holds", ["assumed", "broken"])
def test_a_question_read_off_a_history_row_rests_on_the_histories_premise(holds: str):
    """Contract v0.10.13 (6): V and the window's end may be of a write that was undone, or whose row came late."""
    views, late = Views(holds=holds), {"kind": "late", "since": "2026-12-01 10:00:00.200000"}
    row = _rows(LOG, jediTaskID=7, status="pending")
    for asked in (_ask(row, views=views, **late), _ask(row, observed="running", views=views)):
        assert asked.premises == ((KEY, holds),)
    # read off the row itself, by either kind; and a since on another attribute, which is a point in time there
    assert _ask(row, views=views).premises == () == _ask(row, kind="stuck", views=views).premises
    other = _rows(LOG, jediTaskID=7, status="pending", oldStatus="ready")
    since = "2026-12-01 11:00:00.300000"
    assert _ask(other, "JediTaskSpec.oldStatus", "ready", since=since, views=views).premises == ()


def test_an_attribute_only_written_into_the_log_is_not_read_from_it():
    log = _states(("ready", "2026-12-01 10:00:00.100000"), attemptnr=1)
    stop = _ask(_rows(log, jediTaskID=7, status="ready", attemptNr=2), "JediTaskSpec.attemptNr", "1")
    assert (stop.form, stop.found) == (I.VALUE_NOT_HELD, 2)


def test_a_since_on_an_unfollowed_attribute_is_a_point_whose_value_is_not_shown():
    rows = _rows(LOG, jediTaskID=7, status="pending", oldStatus="ready")
    got = _ask(rows, "JediTaskSpec.oldStatus", "ready", since="2026-12-01 11:00:00.300000")
    assert got.value == "ready" and not got.since_shows_value and got.token.at == "/rows/task/oldStatus/value"
    assert _ask(rows, "JediTaskSpec.oldStatus", "ready", since="2026-12-01 11:00:01").form == I.SINCE_NOT_FOUND
    assert _ask(rows, "JediTaskSpec.oldStatus", "x", since="2026-12-01 11:00:00.300000").form == I.VALUE_NOT_HELD
    twice = LOG + _states(("pending", "2026-12-02 10:00:00.500000"))
    stop = _ask(_rows(twice, jediTaskID=7, oldStatus="ready"), "JediTaskSpec.oldStatus", "ready",
                since="2026-12-02 10:00:00.500000")
    assert stop.form == I.SINCE_NOT_FOUND and "repeats" in stop.why
    bare = Views(histories=[History(AttributeKey(TASK, "attemptNr"), None)])
    stop = _ask(rows, "JediTaskSpec.oldStatus", "ready", since="2026-12-01 11:00:00.300000", views=bare)
    assert stop.form == I.SINCE_NOT_FOUND and "no followed history" in stop.why


def test_a_job_is_named_by_its_identity_and_every_table_of_the_family():
    rows = _rows(cls="JobSpec", PandaID=7, jobStatus="running", modificationTime="2026-12-05 08:00:00")
    got = _ask(rows, "JobSpec.jobStatus", "running")
    assert got.tables == (TableKey("jobsactive4"), TableKey("jobsarchived4"))
    assert got.identity == ((AttributeKey(JOB, "PandaID"), 7),)
    assert got.held.laid.value == "running" and got.held.premises
    # sorted after lower-casing and each once, whatever the map's order: they go into step ids
    mixed = _ask(rows, "JobSpec.jobStatus", "running", views=Views(family=["jobs_b", "Jobs4", "jobsZ", "JOBS4"]))
    assert mixed.tables == (TableKey("jobs4"), TableKey("jobs_b"), TableKey("jobsz"))


def test_a_row_that_may_be_a_stale_copy_types_v_and_withholds_that_the_row_holds_it():
    rows = _rows(cls="JobSpec", PandaID=7, jobStatus="finished", modificationTime="2026-11-20 08:00:00")
    got = _ask(rows, "JobSpec.jobStatus", "finished")
    assert got.value == "finished" and got.held.laid is None and got.held.why == R.MAY_BE_ARCH_ONLY


def test_a_subject_with_no_one_attribute_stops_with_its_candidates():
    two = (AttributeKey(TASK, "status"), AttributeKey(JOB, "status"))
    views = Views(named={"JediTaskSpec.status": Named(None, two, "two definitions"),
                         "JediTaskSpec.Status": Named(None, two[:1], "case")})
    stop = _ask(_rows(jediTaskID=7), views=views)
    assert (stop.form, stop.candidates) == (I.SUBJECT_AMBIGUOUS, two)
    stop = _ask(_rows(jediTaskID=7), "JediTaskSpec.Status", views=views)
    assert (stop.form, stop.candidates, stop.why) == (I.SUBJECT_UNKNOWN, two[:1], "case")


def test_a_row_not_laid_another_keys_row_and_a_column_not_laid_ask_for_the_row():
    for rows, key in ((_rows(cls="JobSpec", PandaID=7), "7"), (_rows(jediTaskID=8, status="pending"), "7"),
                      (_rows(jediTaskID=7), "7"), (_rows(status="pending"), "7")):  # fmt: skip
        stop = _ask(rows, key=key)
        assert (stop.form, stop.need) == (I.ROW_MISSING, I.ROW)


def test_the_history_rows_are_put_in_time_order_and_an_order_they_do_not_hold_is_refused():
    status = History(AttributeKey(TASK, "status"), KEY)
    got = R.history_rows(_rows(LOG[::-1]), "JediTaskSpec", status, 1, "f")
    assert [one.value for one in got.rows] == ["ready", "pending", "running", "pending"]
    # a whole second beside a fine time in it, and two equal times: no order; the same value either way: no harm
    for second, value, fine in (("2026-12-01 10:00:00.000000", "b", False), ("2026-12-01 10:00:00.100000", "b", False),
                                ("2026-12-01 10:00:00.000000", "a", True)):
        log = _states(("a", "2026-12-01 10:00:00.100000"), (value, second))
        got = R.history_rows(_rows(log), "JediTaskSpec", status, 1, "f")
        assert (got.why is None) is fine and bool(got.rows) is fine
    assert "no order" in _ask(_rows(log[:1] + _states(("b", "2026-12-01 10:00:00.000000")), jediTaskID=7, status="a"),
                              kind="late", since="2026-12-01 10:00:00.100000").why


def test_history_rows_name_what_the_file_does_not_lay():
    status, cloud = History(AttributeKey(TASK, "status"), KEY), History(AttributeKey(TASK, "cloud"), None)
    assert R.history_rows(_rows(), "JediTaskSpec", status, 1, "f").why == R.NO_HISTORY_LAID
    assert R.history_rows(_rows(LOG), "JobSpec", status, 1, "f").why == R.NO_HISTORY_LAID
    assert R.history_rows(_rows(LOG), "JediTaskSpec", cloud, 1, "f").why == f"{R.NO_SUCH_STATE}: cloud"
    bare = _rows([{"status": "a", "time_extended": None}])
    assert R.history_rows(bare, "JediTaskSpec", status, 1, "f").why == R.NO_ROW_TIME
