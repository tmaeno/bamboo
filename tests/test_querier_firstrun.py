"""D1 over held records (design 3.15.133, (e)), over the small pin of test_querier_stayed: its dump, written and read as
a real one is, with the tables and the history a question needs."""

from __future__ import annotations

import datetime
import json
import signal
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, cast

import pytest

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import AttributeKey, SiteKey, Span
from bamboo.codemap.core.models import TableRecord
from bamboo.codemap.core.view import FlowView
from bamboo.codemap.panda import histories as MH
from bamboo.codemap.panda import speccolumns
from bamboo.codemap.panda import writes as MW
from bamboo.codemap.sql import keys as SK
from bamboo.querier import aside, byhistory, pinviews, positive, stays
from bamboo.querier import driver as D
from bamboo.querier import firstrun as F
from bamboo.querier import ran as R
from bamboo.querier.aims import ELSEWHERE, Aim, NoAim, Telling
from bamboo.querier.bringer import Brought
from bamboo.querier.ran import MAY_BE_THIS_ROW, THIS_ROW
from bamboo.querier.writtenline import Unnamed
from tests.test_querier_stayed import DECLARED, LOG, STATUS, M, Pin

AT = datetime.datetime(2026, 12, 1, 12)
ID = SK.ColumnKey(LOG, "id")
TABLES = [TableRecord(name="tasks", key=["id"], identity=["id"], identity_attrs=["Spec.id"], rows_of="Spec",
                      schema_names=["S"]), *DECLARED[1:]]  # fmt: skip


def _history(followed: Optional[str] = "status-log-records-commits") -> dict[str, Any]:
    clock = MH.Clock(SK.ColumnKey(LOG, "at"), "TIMESTAMP", False, "db")
    return MH.history_json(MH.HistoryOf(STATUS, LOG, SK.ColumnKey(LOG, "status"), (MH.Derivation(MH.COPIED),), clock,
                                        None, (ID,), followed))  # fmt: skip


def _literal(text: str) -> MW.WriteValue:
    return MW.WriteValue("literal", E.Constant(text, "str"))


@pytest.fixture(scope="module")
def pin(tmp_path_factory: pytest.TempPathFactory) -> Pin:
    return Pin(tmp_path_factory.mktemp("firstrun"))


def _run(pin: Pin, seconds: float = 60, followed: Optional[str] = "status-log-records-commits",
         **more: Any) -> F.FirstRun:  # fmt: skip
    def opened() -> pinviews.PinViews:
        return pin.views(tables=TABLES, histories=[_history(followed)], **more)

    return F.FirstRun(opened, stands_from=AT - datetime.timedelta(days=9), skew=datetime.timedelta(seconds=1),
                      seconds=seconds)  # fmt: skip


def _rows(value: str = "done", **laid: Any) -> dict[str, Any]:
    status = {"value": value, "as_of": "2026-12-01T13:00:00", **laid}
    states = [{"status": "running", "time_extended": "2026-12-01T11:00:00", "host": "host"},
              {"status": "done", "time_extended": AT.isoformat(), "host": "host"}]
    return {"classes": {"one": "Spec"}, "rows": {"one": {"id": {"value": 7}, "status": status}},
            "statuslog": {"states": states, "as_of": "2026-12-01T13:00:00", "retained_from": "2026-01-01T00:00:00"}}


def _asked(kind: str = "default", key: str = "7", rows: Any = None, records: Optional[Path] = None,
           observed: str = "done") -> F.Asked:  # fmt: skip
    question = {"subject": "Spec.status", "kind": kind, "observed": observed, "key": key}
    return F.Asked("a case", question, _rows() if rows is None else rows, "rows.json", records)


# --- how a question ends ----------------------------------------------------------------------------------------------


def test_a_kind_d1_does_not_answer_is_told_and_not_tried(pin: Pin) -> None:
    run = _run(pin)
    for kind in ("late", "stuck"):
        assert run.of(_asked(kind, rows={})) == F.Found("a case", kind, F.ANOTHER_KIND)
    question = _asked().question
    assert run.of(F.Asked("a case", question, None, "rows.json", None)) == F.Found("a case", "default", F.NO_ROWS)


def test_a_question_stops_where_intake_does_or_no_read_time_is_laid(pin: Pin) -> None:
    run = _run(pin)
    assert run.of(_asked(key="8")).ended == "INTAKE stops: row-missing"
    assert run.of(_asked(observed="lost")).ended == "INTAKE stops: value-not-held"
    assert run.of(_asked(rows=_rows(as_of=None))).ended == F.NO_READ_TIME


def test_a_question_whose_tables_want_more_than_the_rows_lay_ends_and_not_the_run(pin: Pin) -> None:
    """R1853: INTAKE takes the row by the one attribute it finds; a table may name its row by a column more."""
    whole = TABLES[0]
    short = whole.model_copy(update={"identity": ["id", "part"], "key": ["id", "part"]})
    run = _run(pin)
    run.pin.tables = [short]
    assert run.of(_asked()).ended == F.NO_IDENTITY
    run.pin.tables = [short, whole]  # one table whose identity is whole is enough
    assert run.of(_asked()).ended == D.POSSIBILITIES


def test_each_candidate_left_says_what_is_known_of_it_and_what_holds_it_back(pin: Pin) -> None:
    """No records are held.  11 statements write the status; four stand in a def with a print before them."""
    got = _run(pin, runs_at="BORN").of(_asked())
    assert (got.ended, got.left, got.aside) == (D.POSSIBILITIES, 11, 0)
    assert got.candidate == {F.VALUE_OPEN: 11, ELSEWHERE: 1, D.NOT_LOOKED: 1, F.NO_BEFORE: 6, R.NO_BEFORE_PRINT: 6,
                             F.NO_LINE: 10, F.FILES_UNKNOWN: 4, R.NOT_TELLING: 4}  # fmt: skip
    assert got.question == (F.NO_RECORDS, F.NO_LOWER_END)
    # this history's record of its writes was not made, so nothing read off its rows stands
    assert got.stay == (F.BEGINS, f"{F.PREMISE}: status-log-records-commits", F.NONE_SEEN, stays.NO_MATCH)
    # what the statement's own values say is its value's, and no reason D1 adds
    assert (got.asks, got.unsaid, got.untold, got.lines, got.unnamed) == (0, 0, 0, 0, 0)


def test_a_candidate_whose_missing_line_would_tell_is_told_as_not_asked_for(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """3.15.139: no ask is held, so what is missing is the ask; of the others nothing would be known by one."""
    def aim(views: Any, candidate: Any, identity: Any) -> Any:
        got = real(views, candidate, identity)
        assert identity == {SK.ColumnKey(SK.TableKey("tasks"), "id")}
        if not isinstance(got, Aim) or candidate.site != pin.runs["STRAIGHT"][0].site:
            return got
        file, holds = SimpleNamespace(file="a.log", landing=()), SimpleNamespace()
        tells: Any = Telling({got.before[0]: {"a": (file,)}}, holds, ())  # type: ignore[arg-type]
        return replace(got, telling=(tells,))

    real = F.aim
    monkeypatch.setattr(F, "aim", aim)
    got = _run(pin, runs_at="BORN").of(_asked())
    assert got.candidate[R.NOT_ASKED] == 1 and got.candidate[R.NOT_TELLING] == 3


WORDS = ("STRAIGHT", "MAYBE", "OUTER", "COUNTED", "FIRST", "SECOND", "ENDED", "NESTED", "AFTER", "BORN")


def test_the_value_alone_sets_a_candidate_aside(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    others = {word: _literal("running") for word in WORDS if word != "MAYBE"}
    one = _run(pin, values={**others, "MAYBE": _literal("done")}).of(_asked())
    assert (one.ended, one.left, one.aside) == (D.SETTLED, 1, 10)
    assert one.candidate == {F.VALUE_FITS: 1, F.NO_LINE: 1, F.FILES_UNKNOWN: 1, R.NOT_TELLING: 1}
    # a list the map does not have whole settles nothing, and its cause is told
    opened = _run(pin, values={**others, "MAYBE": _literal("done"), "BORN": _literal("running")},
                  born="UPDATE tasks SET status=:s WHERE id=:id").of(_asked())  # fmt: skip
    assert opened.ended == D.WRITERS_OPEN and f"{F.LIST_OPEN}: written-outside" in opened.question
    # a key that does not stand withholds the settled one, and is named; it is told of one not settled too
    monkeypatch.setattr(positive, "stand", lambda premises, facts, status: SimpleNamespace(
        stands=False, withheld=((premises[0][0], "not listed"),)))  # fmt: skip
    for values, ended in (({**others, "MAYBE": _literal("done")}, F.WITHHELD), ({}, D.POSSIBILITIES)):
        kept = _run(pin, values=values).of(_asked())
        assert kept.ended == ended and any(why.startswith(f"{F.PREMISE}: ") for why in kept.question)


def test_a_claim_is_judged_by_the_status_the_build_gave_each_premise(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """The dump holds them as a list of a key and a status each, and a claim on a stated fact stands on "held"."""
    said, real = {"mcp-dated": "held", "log-dir-no-links": "pin changed: a file"}, positive.stand
    given: list[dict[str, str]] = []

    def stand(premises: Any, facts: Any, status: Any) -> positive.Standing:
        given.append(dict(status))
        return real(premises, facts, status)

    monkeypatch.setattr(positive, "stand", stand)
    assert _run(pin, status=said).of(_asked()).ended == D.POSSIBILITIES
    assert given == [said]
    # and with the verdicts that the pin's views give them
    handed: list[Any] = []
    monkeypatch.setattr(pinviews.PinViews, "judged", lambda self, premises: (("a key", "judged"),))

    def stands(premises: Any, facts: Any, status: Any) -> positive.Standing:
        handed.append(premises)
        return real((), facts, status)

    monkeypatch.setattr(positive, "stand", stands)
    _run(pin).of(_asked())
    assert handed == [(("a key", "judged"),)]


def test_a_flush_or_a_copy_is_not_set_aside_by_the_value_read_of_it(pin: Pin) -> None:
    """D1's step 2: a statement some store reaches its row by writes what the object holds."""
    others = {word: _literal("running") for word in WORDS if word != "MAYBE"}
    copy = "INSERT INTO tasks (id,status) SELECT id,status FROM olds WHERE id=:id"
    run = _run(pin, values={**others, "MAYBE": _literal("done")}, born=copy)
    views: Any = run.pin
    straight = next(one for one in views.writes.writes if one.site == pin.runs["STRAIGHT"][0].site)
    entry = MW.PersistedEntry(straight.statement, kind="as-stored")
    views.writes.writes = [replace(one, persisted_by=(entry,)) if one.site == pin.runs["OUTER"][0].site else one
                           for one in views.writes.writes]  # fmt: skip
    got = run.of(_asked())
    assert (got.left, got.aside) == (3, 8)
    assert {name: got.candidate.get(name) for name in (F.VALUE_FITS, F.VALUE_OPEN, F.A_COPY)} == {
        F.VALUE_FITS: 1, F.VALUE_OPEN: 1, F.A_COPY: 1}  # fmt: skip


def test_the_asks_are_those_of_the_prints_before_each_candidate_left(pin: Pin) -> None:
    """They are made and counted, by the prints' files and texts; none is made for a candidate set aside."""
    others = {word: _literal("running") for word in WORDS if word not in ("STRAIGHT", "MAYBE")}
    for values, asks in (({}, 4), (others, 2)):
        run = _run(pin, values=values)
        views: Any = run.pin
        views.files_of = lambda site: SimpleNamespace(files=[SimpleNamespace(file="a.log", how="followed")],
                                                      premises=(), reasons=(), surely_in=None)  # fmt: skip
        text = SimpleNamespace(template=E.Template("fstring", (E.Literal("a line"),)))
        at = {pin.line(f'"{word}"') for word in ("S1", "M1", "C1", "E1", "R1", "S2")}
        views.logs = SimpleNamespace(records={one.site: [text] for one in pin.built if one.site.span.line in at})
        run._lines = lambda *_: _Lines(pin)  # type: ignore[assignment, method-assign, return-value]
        run._stay = lambda *_: ((), {})  # type: ignore[method-assign]
        got = run.of(_asked())
        assert got.asks == asks and F.FILES_UNKNOWN not in got.candidate


def test_a_question_past_its_deadline_is_told_and_the_views_are_opened_again(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    run = _run(pin, seconds=0.2)
    first = run.pin

    def hangs(self: F.FirstRun, *_args: Any) -> None:
        until = time.monotonic() + 5  # the test fails then, and does not hang
        while time.monotonic() < until:
            try:
                time.sleep(0.01)
            except Exception:  # noqa: BLE001 -- a reader that takes every exception does not take this one
                pass

    with monkeypatch.context() as held:
        held.setattr(F.FirstRun, "_lines", hangs)
        assert run.of(_asked()) == F.Found("a case", "default", F.DEADLINE)
    assert run.pin is not first
    # no alarm is left behind
    assert run.of(_asked(key="8")).ended == "INTAKE stops: row-missing"
    time.sleep(0.3)


@pytest.mark.parametrize("nth", [1, 5, 25])
def test_a_deadline_inside_a_readers_call_leaves_the_next_answer_as_a_fresh_runs(
        pin: Pin, monkeypatch: pytest.MonkeyPatch, nth: int) -> None:  # fmt: skip
    """R1838: the map's readers keep what they have read, and one stopped halfway may have kept half of it.  *nth*: at
    the first statement asked of the flow view, and deeper in the question."""
    run, real, calls = _run(pin, seconds=30), FlowView.statement_of, 0

    def slow(self: FlowView, *args: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == nth:
            signal.setitimer(signal.ITIMER_REAL, 0.001)
            time.sleep(5)
        return real(self, *args)

    with monkeypatch.context() as held:
        held.setattr(FlowView, "statement_of", slow)
        assert run.of(_asked()).ended == F.DEADLINE and calls == nth
    assert run.of(_asked()) == _run(pin).of(_asked())


def test_the_records_are_read_from_their_directory(pin: Pin, tmp_path: Path) -> None:
    run = _run(pin)
    assert F.NO_RECORDS in run.of(_asked(records=tmp_path / "gone")).question
    held = tmp_path / "held"
    held.mkdir()
    assert run.of(_asked(records=held)).question[0] in (F.NO_LOWER_END, F.RECORDS_UNREAD)
    (held / "records-r1.jsonl").write_text(json.dumps({"no": "ask"}) + "\n")
    assert run.of(_asked(records=held)).question[0] == F.RECORDS_UNREAD


# --- the stay ---------------------------------------------------------------------------------------------------------


def test_the_history_that_is_followed_is_read_beside_one_that_is_not(pin: Pin) -> None:
    run = F.FirstRun(lambda: pin.views(tables=TABLES, histories=[_history(None), _history()]),
                     stands_from=AT - datetime.timedelta(days=9), skew=datetime.timedelta(seconds=1), seconds=60)
    assert run.of(_asked()).stay[0] == F.BEGINS


@pytest.mark.parametrize("holds", ["assumed", "broken"])
def test_a_history_not_taken_at_its_word_is_told_with_the_stay_and_the_question(
        pin: Pin, monkeypatch: pytest.MonkeyPatch, holds: str) -> None:  # fmt: skip
    """3.15.136: the premise's verdict is the views', for the row that begins the stay and for a V read off a row."""
    monkeypatch.setattr(pinviews.PinViews, "record_holds", lambda self, history: holds)
    asked: list[Any] = []
    real = positive.stand

    def stand(premises: Any, *more: Any) -> positive.Standing:
        asked.append(premises)
        return real(premises, *more)

    monkeypatch.setattr(positive, "stand", stand)
    key, told = "status-log-records-commits", f"{F.PREMISE}: status-log-records-commits"
    assert (told in _run(pin).of(_asked()).stay) == (holds == "broken") and (key, holds) not in asked[-1]
    # the row holds another value by now, so the question's is one of its history
    _run(pin).of(_asked(rows=_rows("running"), observed="done"))
    assert (key, holds) in asked[-1]


def test_the_stay_is_told_by_its_reason_without_what_it_was_said_of(pin: Pin) -> None:
    assert _run(pin, followed=None).of(_asked()).stay == (stays.NOT_FOLLOWED,)
    rows = _rows()
    rows["statuslog"]["states"][0]["time_extended"] = rows["statuslog"]["states"][1]["time_extended"]
    assert _run(pin).of(_asked(rows=rows)).stay == ("two rows of one second have no order",)


def test_what_the_code_and_a_line_say_of_the_calls_is_counted(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    """3.15.141: T-3 is told the runs whose value is ruled out, each with what that rests on; and the report counts the
    calls gone by it, the passes gone by their own line, and a question whose row's maker is shown."""
    told: list[Any] = []
    gaps = ["as the run says"]

    def of_row(self: Any, *asked: Any, ruled_out: Any, missing: Any) -> Any:
        told.append(ruled_out)
        kept = stays.Recorded((CALL,), True, _made(), tuple(missing((), None)) if gaps else ())
        return SimpleNamespace(recorded=kept, by_value=("a", "b"), by_line=3)

    monkeypatch.setattr(F.Recorders, "of_row", of_row)
    others = {word: _literal("running") for word in WORDS if word != "MAYBE"}
    found = _run(pin, values={**others, "MAYBE": _literal("done")}).of(_asked())
    assert Counter(why for why in found.stay if not why.startswith(F.PREMISE)) == {
        F.BEGINS: 1, F.NO_ASK: 1, F.MADE_IF_HELD: 1, F.BY_VALUE: 2, F.BY_LINE: 3}  # fmt: skip
    # a maker is told as shown only where no line may be missing (R2054)
    gaps.clear()
    whole = _run(pin, values=others).of(_asked()).stay
    assert F.MADE in whole and F.NAMED in whole and F.MADE_IF_HELD not in whole and F.NO_ASK not in whole
    kept = {one.site for one in pin.runs["MAYBE"]}
    assert set(told[0]) == {one.site for word in WORDS for one in pin.runs[word]} - kept
    real, on = F.D.statements, (("a key", "assumed"),)
    monkeypatch.setattr(F.D, "statements", lambda *args: [replace(one, premises=on) for one in real(*args)])
    _run(pin, values=others).of(_asked())
    assert set(told[-1].values()) == {on}


def test_each_excepted_write_is_told_as_away_or_by_why_it_is_not(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    """3.15.142, C: with no ask and no maker shown, only the code and the value set one aside."""
    asked: list[Any] = []

    class Faces:
        def __init__(self, views: Any, attribute: Any, recorders: Any, aim_of: Any) -> None:
            self.aim_of = aim_of

        def of(self, stretch: Any, row: Any, never: Any) -> aside.Answer:
            asked.append((stretch, row, never, self.aim_of("no candidate")))
            away: Any = {"a": (), "b": ()}
            left: Any = {"c": ("not asked: x.log", "not asked: y.log"), "d": ("not asked: x.log",), "e": ("another",)}
            return aside.Answer(away, left)

    monkeypatch.setattr(F, "Asides", Faces)
    got = _run(pin).of(_asked())
    assert got.excepted == {F.AWAY: 2, "not asked": 2, "another": 1}
    ((stretch, row, never, none),) = asked
    first, last = (one.time for one in row.begins.rows)
    assert (stretch.lo, stretch.free, stretch.born) == (first, None, first) and stretch.hi > last
    assert row.covered == {} and none == NoAim("no candidate", F.NOT_LISTED) and isinstance(never, dict)
    assert F.counts([got])["excepted: not asked"] == 2
    # nothing is told where the stay's row is not had
    assert _run(pin, followed=None).of(_asked()).excepted == {} and len(asked) == 1


CALL = stays.Call("site", ("s",), (stays.Pass("def", AT, None),))


def _made(**parts: Any) -> stays.Made:
    return stays.Made(**{"site": "site", "by": CALL.passes[0], "statements": ("s",), "alone": (), "matched": "by a rule",
                         "row": (), **parts})  # fmt: skip


@pytest.mark.parametrize(("made", "listed", "why"), [
    (_made(), True, (F.NAMED,)), (_made(), False, (F.NOT_LISTED,)),
    (_made(statements=()), True, (F.NO_STATEMENT,)), (_made(statements=("s", "t")), True, (F.SEVERAL,)),
    (_made(alone=None), True, (F.NOT_ALONE,)), (_made(matched=None), True, (F.NOT_MATCHED,)),
    (_made(row=None, matched=None), True, (F.NOT_MATCHED, F.NOT_THE_ROW)),
    (stays.NOT_RUN, True, (stays.NOT_RUN,)), (stays.NO_MATCH, False, (stays.NO_MATCH, F.NOT_LISTED)),
])  # fmt: skip
def test_what_the_one_statement_lacks_is_every_condition_not_met(made: Any, listed: bool, why: Any) -> None:
    recorded = stays.Recorded((CALL,), listed, made, ())
    assert F.lacks(recorded) == why and (recorded.one is not None) == (why == (F.NAMED,))
    if isinstance(made, str):
        assert F.lacks(replace(recorded, calls=(replace(CALL, passes=()),))) == (F.NONE_SEEN, *why)
    # and why a line may be missing, with the rest
    assert F.lacks(replace(recorded, gaps=("a", "b"))) == (*(one for one in why if one != F.NAMED), "a", "b")


# --- a run of a candidate ---------------------------------------------------------------------------------------------

BEFORE, REACHED, DONE, ELSE = (SiteKey(Span(M, n, 0, n, 1), "call") for n in (1, 2, 3, 4))
AIM = Aim("site", "statement", "def", (BEFORE,), (REACHED, DONE), (DONE,))  # type: ignore[arg-type]


def _line(second: int, *sites: SiteKey, row: str = THIS_ROW, file: str = "f", machine: str = "m",
          offset: Optional[int] = None) -> Any:  # fmt: skip
    record = SimpleNamespace(machine=machine, file=file, offset=second if offset is None else offset, token=second,
                             time=AT + datetime.timedelta(seconds=second))  # fmt: skip
    return SimpleNamespace(sites=frozenset(sites), record=record, row=row)


def _runs(*lines: Any) -> list[tuple[Optional[int], int, bool]]:
    whose: Callable[[Any], Any] = lambda one: (one.row, None)  # noqa: E731
    return [(None if one.after == F.NO_ROW_BEFORE else (one.after - AT).seconds, (one.by - AT).seconds, one.persisted)
            for one in F.runs_of(AIM, lines, whose)]  # fmt: skip


def test_a_run_wrote_between_its_last_print_before_and_the_first_that_shows_it_ran() -> None:
    assert _runs(_line(1, BEFORE), _line(3, REACHED)) == [(1, 3, False)]
    assert _runs(_line(1, BEFORE), _line(3, REACHED), _line(4, DONE)) == [(1, 3, True)]
    assert _runs(_line(1, BEFORE), _line(4, DONE)) == [(1, 4, True)]  # the first held is the one after the commit
    assert _runs(_line(1, BEFORE)) == [] == _runs(_line(1, BEFORE), _line(3, ELSE))
    # handed out of the file's order
    assert _runs(_line(4, DONE), _line(3, REACHED), _line(1, BEFORE)) == [(1, 3, True)]
    # two runs, one after the other: the second one's commit is not shown
    assert _runs(_line(1, BEFORE), _line(2, DONE), _line(3, BEFORE), _line(5, REACHED)) == [(1, 2, True), (3, 5, False)]


def test_a_run_shown_to_have_committed_carries_what_that_rests_on() -> None:
    aim, rests = replace(AIM, committed_rests=(("a rule", None),)), (("a rule", None), *stays.IN_ORDER)
    whose: Callable[[Any], Any] = lambda one: (one.row, None)  # noqa: E731
    lines = [_line(1, BEFORE), _line(2, DONE), _line(3, BEFORE), _line(5, REACHED)]
    assert [(one.persisted, one.rests) for one in F.runs_of(aim, lines, whose)] == [(True, rests), (False, ())]


def test_a_line_of_a_run_not_told_from_another_gives_no_beginning_and_no_commit() -> None:
    mixed = (_line(1, BEFORE), _line(2, BEFORE), _line(3, REACHED), _line(4, DONE))
    assert _runs(*mixed) == [(None, 3, False), (None, 4, False)]
    # nor does any later one in the file: the run still open may print it
    assert _runs(*mixed, _line(5, BEFORE), _line(6, DONE)) == [(None, 3, False), (None, 4, False), (None, 6, False)]
    # one before them is as it was, and so is another file's or another machine's
    first = (_line(-9, BEFORE, offset=-9), _line(-8, DONE, offset=-8))
    assert _runs(*first, *mixed)[0][2] is True
    for file, machine in (("g", "m"), ("f", "n")):
        late = (_line(5, BEFORE, file=file, machine=machine), _line(6, DONE, file=file, machine=machine))
        assert (5, 6, True) in _runs(*mixed, *late)
    # a print that shows it ran with none before it held
    assert _runs(_line(3, REACHED), _line(4, DONE)) == [(None, 3, False), (None, 4, False)]


def test_a_line_that_may_be_another_prints_or_another_rows_makes_no_run() -> None:
    for lost in (_line(3, REACHED, ELSE), _line(3, REACHED, row=MAY_BE_THIS_ROW), _line(3, REACHED, row="no")):
        assert _runs(_line(1, BEFORE), lost) == []


# --- what the lines say of a candidate --------------------------------------------------------------------------------


class _Lines:
    """HeldLines' face over lines at the prints of a def, each a word of the pin's source."""

    def __init__(self, pin: Pin, *lines: tuple[int, str, str], unnamed: int = 0) -> None:
        self.placed = tuple(self._made(pin, *one) for one in lines)
        for one in self.placed[:1]:
            one.unnamed = unnamed

    @staticmethod
    def _made(pin: Pin, second: int, words: str, row: str) -> Any:
        at = [pin.line(f'"{word}"') for word in words.split("+")]
        sites = [one.site for one in pin.built if one.site.span.line in at]
        made = _line(second, *sites, row=row)
        made.unnamed = 0
        return made

    def at(self, sites: Any) -> list[Any]:
        self.wanted = sites
        return [one for one in self.placed if one.sites & set(sites)]

    def by_class(self, keys: Any) -> Any:
        self.keys = keys
        return lambda one: (one.row, None)


@pytest.mark.parametrize(("lines", "holds"), [
    ([(-2, "S1", THIS_ROW)], (D.CAME_ONLY,)),
    ([(-1, "S2", THIS_ROW)], (D.ACROSS,)),  # with no print before it held, when that run began is not known
    ([(-2, "S1", THIS_ROW), (-1, "S2", THIS_ROW)], (D.NOT_COMMITTED,)),
    ([(-2, "S1+S2", THIS_ROW)], (F.ANOTHER_PRINTS, R.NOT_TELLING)),
    ([(-2, "S1", "a refusal")], (F.NAMES_NO_ROW, "a refusal")),  # the tie's own words, by RAN and D1
    ([(-2, "S1", R.NO_ID_HOLE), (-1, "S1+M1", THIS_ROW)], (F.NAMES_NO_ROW, F.ANOTHER_PRINTS, D.NAMES_NO_ROW)),
])  # fmt: skip
def test_what_holds_a_candidate_back_is_told_by_the_lines_at_its_prints(
        pin: Pin, monkeypatch: pytest.MonkeyPatch, lines: Any, holds: tuple[str, ...]) -> None:  # fmt: skip
    others = {word: _literal("running") for word in WORDS if word != "STRAIGHT"}
    run, held = _run(pin, values={**others, "STRAIGHT": _literal("done")}), _Lines(pin, *lines)
    monkeypatch.setattr(run, "_lines", lambda *_: held)
    monkeypatch.setattr(run, "_stay", lambda *_: ((), {}))
    got = run.of(_asked())
    assert got.ended == D.SETTLED and got.lines == len(lines) and (got.unsaid, got.untold) == (0, 0)
    assert got.candidate == dict.fromkeys((F.VALUE_FITS, F.FILES_UNKNOWN, *holds), 1)
    assert {site.span.line for site in held.wanted} == {pin.line('"S1"'), pin.line('"S2"')}
    assert [key for key, _ in held.keys] == ["schema-is-stamped-ddl"]


def test_a_line_is_told_of_the_candidate_whose_print_it_stands_at_alone(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    others = {word: _literal("running") for word in WORDS if word not in ("STRAIGHT", "MAYBE")}
    run = _run(pin, values=others)
    monkeypatch.setattr(run, "_lines", lambda *_: _Lines(pin, (-2, "S1", "a refusal"), (-1, "S1", THIS_ROW), unnamed=3))
    monkeypatch.setattr(run, "_stay", lambda *_: ((), {}))
    got = run.of(_asked())
    assert got.candidate == {F.VALUE_OPEN: 2, F.FILES_UNKNOWN: 2, F.NAMES_NO_ROW: 1, F.NO_LINE: 1, D.CAME_ONLY: 1,
                             R.NOT_TELLING: 1}  # fmt: skip
    assert (got.lines, got.unnamed) == (2, 1)  # a line counts once, however many prints were dropped for it


def test_a_run_past_its_commit_is_seen(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    others = {word: _literal("running") for word in WORDS if word != "ENDED"}
    run = _run(pin, values={**others, "ENDED": _literal("done")})
    monkeypatch.setattr(run, "_lines", lambda *_: _Lines(pin, (-2, "E1", THIS_ROW), (-1, "E2", THIS_ROW)))
    monkeypatch.setattr(run, "_stay", lambda *_: ((), {}))
    assert run.of(_asked()).candidate == dict.fromkeys((F.VALUE_FITS, F.FILES_UNKNOWN, F.RUN_SEEN), 1)


def test_a_candidate_with_no_reason_told_is_counted(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    """R1868: a control over the report itself.  A settled question's one is not held back, and is not counted."""
    others = {word: _literal("running") for word in WORDS if word not in ("STRAIGHT", "MAYBE")}
    settled = {**others, "STRAIGHT": _literal("done"), "MAYBE": _literal("running")}
    monkeypatch.setattr(F.FirstRun, "_holds", staticmethod(lambda one, looked: (F.VALUE_OPEN,)))
    for values, want in ((others, (D.POSSIBILITIES, 2, 2, 2)), (settled, (D.SETTLED, 1, 0, 1))):
        got = _run(pin, values=values).of(_asked())
        assert (got.ended, got.left, got.unsaid, got.untold) == want  # nor is D1's own reason told of any


SPAN = (AT - datetime.timedelta(hours=1), AT + datetime.timedelta(hours=1))
LATE = datetime.timedelta(hours=9)


def _answer(kind: str, *reasons: str) -> R.SpanAnswer:
    return R.SpanAnswer(SPAN, kind, None, reasons=reasons)


@pytest.mark.parametrize(("looked", "state", "said"), [
    (None, D.UNTOLD, (D.NOT_LOOKED,)),
    (D.Looked(_answer(R.REACHED), (D.Run(AT, AT, True),)), D.RAN, (F.RUN_SEEN,)),
    (D.Looked(_answer(R.REACHED), (D.Run(AT, AT, False),)), D.MAY, (D.NOT_COMMITTED,)),
    (D.Looked(_answer(R.REACHED), (D.Run(AT - LATE, AT, True), D.Run(AT, AT, False))), D.MAY,
     (D.NOT_COMMITTED, D.ACROSS)),
    (D.Looked(_answer(R.REACHED), (D.Run(AT - 2 * LATE, AT - LATE, True),)), D.UNTOLD, (D.ELSEWHERE,)),
    (D.Looked(_answer(R.CAME)), D.MAY, (D.CAME_ONLY,)),
    (D.Looked(_answer(R.UNKNOWN, R.NO_ID_HOLE)), D.MAY, (D.NAMES_NO_ROW,)),
    (D.Looked(_answer(R.UNKNOWN, R.RUN_BEFORE_SPAN)), D.MAY, (R.RUN_BEFORE_SPAN,)),
    (D.Looked(_answer(R.UNKNOWN, "a refusal", "not asked: a file", "f.log: m1: a gap")), D.UNTOLD,
     ("a refusal", "not asked", "f.log")),
])  # fmt: skip
def test_every_reason_d1_adds_is_told_by_its_words(looked: Any, state: str, said: tuple[str, ...]) -> None:
    """R1869: one candidate for each way told() leaves a candidate, with no list between.  What a reason was said of, a
    machine among it, is not told."""
    statement = D.Statement("site", (), D.OPEN, ("the statement's own",))
    told = D.told(statement, SPAN, looked, born=SPAN[0], skew=datetime.timedelta(0), clocks=(), verdicts={})
    assert told.state == state and F.FirstRun._holds(told, ("a line's",)) == (F.VALUE_OPEN, "a line's", *said)


def test_every_end_the_run_can_give_has_a_name_and_another_is_counted(pin: Pin) -> None:
    ends = [F.Found("a case", "default", end) for end in (*F.ENDS, f"{F.INTAKE_STOPS}: row-missing")]
    assert F.counts(ends)[F.NO_END] == 0
    assert F.counts([*ends, F.Found("a case", "default", "something else"), F.Found("a case", "default", "")])[
        F.NO_END] == 2  # fmt: skip
    outcomes = {D.SETTLED, D.POSSIBILITIES, D.WRITERS_OPEN, D.NONE_LEFT, D.CARRIER}
    assert outcomes < F.ENDS and _run(pin).of(_asked()).ended in F.ENDS


# --- the report -------------------------------------------------------------------------------------------------------


def test_the_report_sets_each_count_beside_the_number_expected_the_kinds_not_tried_first() -> None:
    found = [F.Found("case-a", "late", F.ANOTHER_KIND), F.Found("case-b", "stuck", F.ANOTHER_KIND),
             F.Found("case-c", "default", D.POSSIBILITIES, 3, 2, {F.NO_LINE: 2, F.VALUE_OPEN: 3}, (F.NO_LOWER_END,),
                     (F.BEGINS, F.NONE_SEEN), 4, 0, 1, 9, 1),
             F.Found("case-d", "default", D.POSSIBILITIES, 1, 0, {F.VALUE_OPEN: 1}, (F.NO_LOWER_END,),
                     (stays.NOT_FOLLOWED,), 1, 1, 1, 2, 0),
             F.Found("case-e", "default", F.DEADLINE),
             F.Found("case-f", "default", "INTAKE stops: row-missing")]  # fmt: skip
    got = F.counts(found)
    assert list(got.items()) == [
        ("questions", 6), (F.ANOTHER_KIND, 2), (f"{F.ANOTHER_KIND}: late", 1), (f"{F.ANOTHER_KIND}: stuck", 1),
        ("INTO questions", 4), ("they end: possibilities", 2), ("they end: INTAKE stops: row-missing", 1),
        ("they end: the deadline passed", 1), ("candidates left", 4), ("candidates set aside", 2),
        (f"left: {F.VALUE_OPEN}", 4), (f"left: {F.NO_LINE}", 2), (f"question: {F.NO_LOWER_END}", 2),
        (f"stay: {F.BEGINS}", 1), (f"stay: {F.NONE_SEEN}", 1), (f"stay: {stays.NOT_FOLLOWED}", 1), (F.UNSAID, 1),
        (F.UNTOLD, 2), (F.NO_END, 0), ("asks", 5),
        ("held lines read", 11), (F.DROPPED_BY_NAME, 1)]  # fmt: skip
    said = F.report(found, {"questions": 6, "candidates left": 5, "they end: settled": 0})
    assert said[0] == "questions: 6 (expected 6)" and "candidates left: 4 (expected 5)" in said
    assert f"left: {F.NO_LINE}: 2 (not predicted)" in said
    # one expected and not counted is told, and only a question past its deadline is named
    assert said[-2:] == ["they end: settled: 0 (expected 0)", "past the deadline: case-e"]
    assert len(said) == len(got) + 2 and not any("case-" in line for line in said[:-1])


# --- by the history (design 3.15.143) ---------------------------------------------------------------------------------


class _Way:
    """ByHistory's face: what it was made of and asked, and the answer it gives."""

    made: list[Any] = []
    answer: Any = "a reason: of its own"

    def __init__(self, *parts: Any) -> None:
        self.made.append(parts)

    def asks(self, row: Any, never: Any) -> Any:
        return "asks", row

    def of(self, row: Any, read: Any, never: Any) -> Any:
        self.handed = row, read, never(row.question.value)
        return self.answer


def _by_history(pin: Pin, monkeypatch: pytest.MonkeyPatch, answer: Any = "a reason: of its own", **more: Any) -> F.FirstRun:
    monkeypatch.setattr(F, "ByHistory", type("Way", (_Way,), {"made": [], "answer": answer}))
    run = _run(pin, **more)
    run.by_history = True
    return run


def _named(statement: Any = None, rests: Any = (), opened: Any = None, one: bool = True) -> Any:
    made: Any = _made() if one else stays.NO_MATCH
    recorded = stays.Recorded((CALL,), True, made, ("a gap: x.log",))
    named: Any = byhistory.Named
    away: Any = {"a": ()}
    return named(SimpleNamespace(recorded=recorded), aside.Answer(away, opened or {}), SimpleNamespace(asks={1: {}, 2: {}}), 5,
                 statement, rests, AT)  # fmt: skip


def test_a_question_is_asked_by_the_history_alone_where_the_run_is_told_so(
        pin: Pin, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # fmt: skip
    run = _by_history(pin, monkeypatch)
    run._into = None  # type: ignore[assignment, method-assign]
    assert run.of(_asked()) == F.Found("a case", "default", F.NOT_NAMED, question=(F.NO_RECORDS,), stay=("a reason",))
    ((views, history, recorders, asides, bringers, skew, stands_from),) = F.ByHistory.made  # type: ignore[attr-defined]
    assert (bringers.recorders, bringers.asides) == (recorders, asides)
    assert views is run.pin and history.followed and (skew, stands_from) == (run.skew, run.stands_from)
    assert recorders.history == history and asides.recorders is recorders and asides.excepted is None
    way: Any = run._ways[STATUS]
    row, read, never = way.handed
    tasks = SK.TableKey("tasks")
    assert (row.question.value, row.laid.laid.value, row.identity, read, never) == ("done", "done", [SK.ColumnKey(tasks, "id")],
                                                                                    {}, {})
    assert [one.value for one in row.history.rows] == ["running", "done"] and row.fetched == AT + datetime.timedelta(hours=1)
    assert row.keys and row.values.value(row.identity[0]).value == 7
    # per value, what can write none of it
    opened: Any = run._opened(_asked(), _rows(), "default")
    assert opened.alone == F.alone_of(run.pin, "Spec", [SK.ColumnKey(tasks, "id")]) == {SK.ColumnKey(tasks, "id")}
    with monkeypatch.context() as patched:
        patched.setattr(F, "alone_of", lambda *given: given[1:])
        assert cast(Any, run._opened(_asked(), _rows(), "default")).alone == ("Spec", [SK.ColumnKey(tasks, "id")])
    assert opened.nevers("done") == opened.never and opened.nevers("done") is opened.nevers("done")
    assert opened.nevers("no such") is not opened.nevers("done")
    # the row's own times, by the column; one way for all the questions on it
    timed = _rows()
    timed["rows"]["one"]["born"] = {"value": "2026-12-01T10:00:00"}
    (tmp_path / "records-r1.jsonl").write_text(json.dumps({"ask": {"name": "a.log"}, "round": 1}) + "\n")
    run.of(_asked(rows=timed, records=tmp_path))
    row, read, never = way.handed
    assert row.time(SK.ColumnKey(tasks, "born")) == AT - datetime.timedelta(hours=2) and len(read) == 1
    assert row.time(SK.ColumnKey(tasks, "status")) is None and row.time(SK.ColumnKey(tasks, "none")) is None
    assert len(F.ByHistory.made) == 1  # type: ignore[attr-defined]
    # what stops a question before stops it here
    assert run.of(_asked(key="8")).ended == "INTAKE stops: row-missing" and run.of(_asked("late")).ended == F.ANOTHER_KIND


def test_a_table_with_no_key_keeps_the_id_where_the_map_says_it_does() -> None:
    """The archive of a class's rows has no identity of its own: its column of the same attribute takes one's place."""
    def table(name: str, identity: list[str], rows_of: str = "Spec") -> TableRecord:
        return TableRecord(name=name, key=identity, identity=identity, identity_attrs=[f"Spec.{one}" for one in identity],
                           rows_of=rows_of, schema_names=["S"])  # fmt: skip

    def column(of: str, name: str) -> SK.ColumnKey:
        return SK.ColumnKey(SK.TableKey(of), name)

    def held(name: str, column: SK.ColumnKey, role: str = "row") -> speccolumns.SpecColumn:
        return speccolumns.SpecColumn(AttributeKey(STATUS.owner, name), column, role)

    def of(tables: list[TableRecord], identity: list[SK.ColumnKey]) -> frozenset[SK.ColumnKey]:
        records = [held("id", column("tasks", "id")), held("id", column("old", "taskid")), held("id", column("log", "id"), "key"),
                   held("id", column("others", "id")), held("status", column("old", "status"))]  # fmt: skip
        columns = speccolumns.SpecColumns(records)
        return F.alone_of(cast(Any, SimpleNamespace(tables=tables, columns=columns, columns_of=columns.columns_of)), "Spec",
                          identity)  # fmt: skip

    live, archive, others = table("Tasks", ["id"]), table("OLD", []), table("others", [], "Other")
    one = column("tasks", "id")
    assert of([live, archive, others, table("log", [], "")], [one]) == {one, column("old", "taskid")}
    # one with an identity of its own is named by that alone; no record of the attribute, nothing beside
    assert of([live, table("old", ["id", "part"])], [one]) == {one}
    assert of([live, archive], [column("tasks", "none")]) == {column("tasks", "none")}
    assert of([live, archive], []) == frozenset()


def test_the_asks_are_made_from_the_rows_alone(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _by_history(pin, monkeypatch)
    got: Any = run.asks(_asked())
    said, row = got
    assert said == "asks" and row.question.value == "done"
    assert run.asks(_asked("late")) == F.ANOTHER_KIND and run.asks(_asked(key="8")) == "INTAKE stops: row-missing"
    assert run.asks(replace(_asked(), rows=None)) == F.NO_ROWS
    assert _by_history(pin, monkeypatch, followed=None).asks(_asked()) == stays.NOT_FOLLOWED
    run.stands_from, run._ways = None, {}
    assert run.asks(_asked()) == stays.NO_CODE_TIME


STATEMENT = Span(M, 12, 0, 12, 9)


@pytest.mark.parametrize(("statement", "rests", "ended"), [
    (STATEMENT, (("host-clocks-in-step", "assumed"),), F.NAMED_BY), (STATEMENT, (("log-lines-not-lost", "assumed"),),
                                                                     F.NAMED_WITHHELD),
    (None, (("host-clocks-in-step", "assumed"),), F.NOT_NAMED), (None, (("log-lines-not-lost", "assumed"),), F.NOT_NAMED)])  # fmt: skip
def test_what_is_named_stands_by_the_listed_premises(
        pin: Pin, monkeypatch: pytest.MonkeyPatch, statement: Any, rests: Any, ended: str) -> None:  # fmt: skip
    opened = {"b": ("not asked: x.log", "not asked: y.log", "a line: z"), "c": ("a line: w",)}
    got = _by_history(pin, monkeypatch, _named(statement, rests, opened)).of(_asked())
    assert got.ended == ended and ended in F.ENDS
    assert got.question == (F.NO_RECORDS, *([f"{F.PREMISE}: log-lines-not-lost"] if "log" in rests[0][0] else []))
    assert (got.asks, got.lines, got.excepted) == (2, 5, {F.SET_ASIDE: 1, "not asked": 1, "a line": 2})
    assert got.stay == (F.BEGINS, "a gap") and got.statement == ("pkg/m.py:12" if statement else None)
    named = {row: n for row, n in F.counts([got]).items() if row.startswith("named: ")}
    assert named == ({"named: pkg/m.py:12": 1} if statement else {})


LEFT: Any = {"b": ("not asked: x.log", "not asked: y.log"), "c": ("a line: w",)}
ONE_LEFT: Any = {"b": ("a line: w",)}


def test_the_statements_that_delete_a_row_are_looked_for_as_those_that_write_it(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """An INSERT is asked about by them (bringer)."""
    gone = SiteKey(Span(M, 40, 0, 40, 9), "call")
    monkeypatch.setattr(F, "deletes_of", lambda pin, columns: {gone: ("a delete",)})
    run = _by_history(pin, monkeypatch)
    monkeypatch.setattr(run, "_aim", lambda statement, identity: (statement.site, statement.writes))
    run.of(_asked())
    ((_views, _history, _recorders, asides, *_rest),) = F.ByHistory.made  # type: ignore[attr-defined]
    assert asides.aim_of(gone) == (gone, ("a delete",))
    assert asides.aim_of(SiteKey(Span(M, 41, 0, 41, 9), "call")).why == F.NOT_LISTED


@pytest.mark.parametrize(("brought", "rests", "ended"), [
    (Brought(STATEMENT, None, ONE_LEFT, 3, ()), "host-clocks-in-step", F.NAMED_LEFT),
    (Brought(STATEMENT, None, ONE_LEFT, 3, ()), "log-lines-not-lost", F.LEFT_WITHHELD),
    (Brought(None, None, LEFT, 2, ()), "host-clocks-in-step", F.NOT_NAMED),
    (Brought(None, None, {}, 4, ()), "host-clocks-in-step", F.NONE_CAN),
    ("no such row", "host-clocks-in-step", F.NOT_NAMED)])  # fmt: skip
def test_the_one_statement_left_is_told_and_so_is_what_leaves_each_other_one(
        pin: Pin, monkeypatch: pytest.MonkeyPatch, brought: Any, rests: str, ended: str) -> None:  # fmt: skip
    named = replace(_named(getattr(brought, "statement", None), ((rests, "assumed"),)), brought=brought)
    got = _by_history(pin, monkeypatch, named).of(_asked())
    assert got.ended == ended and ended in F.ENDS and got.statement == ("pkg/m.py:12" if "one left" in ended else None)
    if isinstance(brought, str):
        assert (got.left, got.aside, got.candidate) == (0, 0, {}) and brought in got.question
    else:
        assert (got.left, got.aside) == (len(brought.left), brought.away)
        assert got.candidate == {0: {}, 1: {"a line": 1}, 2: {"not asked": 1, "a line": 1}}[len(brought.left)]


@pytest.mark.parametrize(("rests", "ended"), [
    ("host-clocks-in-step", F.NAMED_WRITTEN), ("log-lines-not-lost", F.WRITTEN_WITHHELD)])
def test_a_statement_named_by_the_cursors_line_is_told_so(
        pin: Pin, monkeypatch: pytest.MonkeyPatch, rests: str, ended: str) -> None:  # fmt: skip
    named = replace(_named(STATEMENT, ((rests, "assumed"),)), brought=Brought(None, None, LEFT, 2, ()), by_line=True)
    got = _by_history(pin, monkeypatch, named).of(_asked())
    assert got.ended == ended and ended in F.ENDS and got.statement == "pkg/m.py:12"
    # and with it, what is not known of the line at the time of the change, or that there is none
    got = _by_history(pin, monkeypatch, replace(named, then="its end is not found")).of(_asked())
    assert got.ended == ended and "its end is not found" in got.question
    # and why these lines name none is told beside the end, whichever it is
    got = _by_history(pin, monkeypatch, replace(named, statement=None, by_line=False, written="a line is not read")).of(_asked())
    assert got.ended == F.NOT_NAMED and "a line is not read" in got.question


def test_a_premise_that_holds_from_a_day_on_is_read_from_the_first_line_looked_for(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """status-log-records-commits is listed from 2026-11-12 20:20 on; and a census key is judged by its census."""
    key = ("status-log-records-commits", "assumed")
    for since, ended in ((AT, F.NAMED_BY), (datetime.datetime(2026, 11, 12, 20, 19), F.NAMED_WITHHELD)):
        got = _by_history(pin, monkeypatch, replace(_named(STATEMENT, (key,)), since=since)).of(_asked())
        assert got.ended == ended
    # the three on the log files from 2026-12-14 on, and the two on the values and the connections whatever is read
    files, other = ([(key, "assumed") for key in keys] for keys in (
        ("log-lines-not-lost", "log-machines-listed", "log-lines-in-order"),
        ("row-ids-as-digits", "one-run-a-connection")))  # fmt: skip
    day = datetime.datetime(2026, 12, 14)
    for rests, since, ended in ((files, day, F.NAMED_BY), (files, day - datetime.timedelta(seconds=1), F.NAMED_WITHHELD),
                                (other, AT, F.NAMED_BY)):  # fmt: skip
        got = _by_history(pin, monkeypatch, replace(_named(STATEMENT, rests), since=since)).of(_asked())
        assert got.ended == ended and len([one for one in got.question if one.startswith(F.PREMISE)]) == (
            0 if ended == F.NAMED_BY else 3)  # fmt: skip
    # what the question itself rests on counts as well
    run, real = _by_history(pin, monkeypatch, _named(STATEMENT, ())), F.I.intake
    for more, ended in (((), F.NAMED_BY), ((("log-lines-not-lost", "assumed"),), F.NAMED_WITHHELD)):
        monkeypatch.setattr(F.I, "intake", lambda *asked, more=more: replace(real(*asked), premises=more))
        assert run.of(_asked()).ended == ended
    monkeypatch.setattr(F.I, "intake", real)
    run = _by_history(pin, monkeypatch, _named(STATEMENT, (("callers-seen", None),)))
    for verdict, ended in (("holds", F.NAMED_BY), ("broken", F.NAMED_WITHHELD)):
        monkeypatch.setattr(pinviews.PV, "census_premise_of", lambda fragment, key, verdict=verdict: verdict)
        assert run.of(_asked()).ended == ended
    monkeypatch.setattr(pinviews.PV, "census_premise_of", lambda fragment, key: "holds")
    broken = _by_history(pin, monkeypatch, _named(STATEMENT, (("callers-seen", "broken"),))).of(_asked())
    assert broken.ended == F.NAMED_WITHHELD and f"{F.PREMISE}: callers-seen" in broken.question


# --- by the cursor's lines alone (design any-column) --------------------------------------------------------------------


class _LinesWay(_Way):
    """ByLines' face."""

    def more(self, row: Any, read: Any, never: Any) -> Any:
        return "more", row, read


def _by_lines(pin: Pin, monkeypatch: pytest.MonkeyPatch, answer: Any = "a reason: of its own", prints: Any = ("a print",)) -> F.FirstRun:
    """A run whose class is followed, asked of an attribute that no history keeps."""
    monkeypatch.setattr(F, "ByLines", type("Way", (_LinesWay,), {"made": [], "answer": answer}))
    monkeypatch.setattr(F, "Born", lambda pin, attribute: ("born by", attribute))
    run = _by_history(pin, monkeypatch)
    monkeypatch.setattr(type(run.pin), "cursor_prints", SimpleNamespace(prints=prints), raising=False)
    opened = run._opened
    monkeypatch.setattr(run, "_opened", lambda *given: got if isinstance(got := opened(*given), F.Found) else replace(got, history=None))
    return run


def test_a_column_no_history_keeps_is_read_by_the_cursors_lines(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _by_lines(pin, monkeypatch)
    said, row = cast(Any, run.asks(_asked()))
    assert said == "asks" and [one.value for one in row.history.rows] == ["running", "done"]  # those of the class's followed one
    assert cast(Any, run.more(_asked()))[0] == "more" and run.of(_asked()).stay == ("a reason",)
    ((views, attribute, born, skew, stands_from),) = F.ByLines.made  # type: ignore[attr-defined]
    assert views is run.pin and attribute == STATUS and (skew, stands_from) == (run.skew, run.stands_from) and born[0] == "born by"
    assert run.more(_asked("late")) == F.ANOTHER_KIND and run.more(replace(_asked(), rows=None)) == F.NO_ROWS
    assert run.more(_asked(key="8")) == "INTAKE stops: row-missing"
    none = _by_lines(pin, monkeypatch, prints=())
    assert none.asks(_asked()) == none.more(_asked()) == stays.NOT_FOLLOWED
    monkeypatch.setattr(type(run.pin), "cursor_prints", SimpleNamespace(prints=("a print",)))
    monkeypatch.setattr(none, "_followed", lambda spec: None)
    assert none.asks(_asked()) == stays.NOT_FOLLOWED


@pytest.mark.parametrize(("written", "statement", "rests", "ended", "left", "said"), [
    (None, STATEMENT, (("host-clocks-in-step", "assumed"),), F.NAMED_WRITTEN, 0, ()),
    (None, STATEMENT, (("log-lines-not-lost", "assumed"),), F.WRITTEN_WITHHELD, 0, (f"{F.PREMISE}: log-lines-not-lost",)),
    (Unnamed("two may have", frozenset({"a", "b"})), None, (), F.NOT_NAMED, 2, ("two may have",)),  # type: ignore[arg-type]
    ("a line is not read", None, (), F.NOT_NAMED, 0, ("a line is not read",)),
], ids=["named", "withheld", "two", "why"])  # fmt: skip
def test_what_the_cursors_lines_alone_say_is_told(pin: Pin, monkeypatch: pytest.MonkeyPatch, written: Any, statement: Any, rests: Any,
                                                  ended: str, left: int, said: tuple[str, ...]) -> None:  # fmt: skip
    asks: Any = SimpleNamespace(asks={1: {}, 2: {}})
    got = _by_lines(pin, monkeypatch, F.NamedByLines(written, asks, 5, AT, statement, rests)).of(_asked())
    assert got.ended == ended and got.question == (F.NO_RECORDS, *said) and got.left == left
    assert (got.asks, got.lines, got.statement) == (2, 5, "pkg/m.py:12" if statement else None)
