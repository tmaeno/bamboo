"""Who wrote V by the followed history (bamboo.querier.byhistory, design 3.15.143): what is asked of a row, what its parts
are handed, and what the answer rests on.  The parts themselves are faces; stays.beginning is the real one."""

from __future__ import annotations

import datetime
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core.keys import Module, SiteKey, Span
from bamboo.codemap.sql import keys as K
from bamboo.querier import aside, stays
from bamboo.querier import byhistory as B
from bamboo.querier.laidrows import HistoryRow, HistoryRows, Laid, RawValue, RowsToken
from bamboo.querier.stays import Pass
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")
AT = datetime.datetime(2026, 12, 10, 12)
HOUR, DAY, SKEW = datetime.timedelta(hours=1), datetime.timedelta(days=1), datetime.timedelta(seconds=5)
T, LOG = K.TableKey("t"), K.TableKey("log")
STATUS, ID, BORN, CHANGED = (K.ColumnKey(T, one) for one in ("status", "id", "born", "changed"))
HISTORY: Any = SimpleNamespace(attribute="the status", followed="the history's word")
KEYS = (("one row", "assumed"),)
TOKEN = RowsToken(1, "rows.json", "/r")


def _site(line: int) -> SiteKey:
    return SiteKey(Span(M, line, 0, line, 1), "call")


START, OWN, WRITE, OTHER = (_site(n) for n in range(1, 5))


def _write(column: K.ColumnKey, kind: str = "insert", clock: Optional[str] = "db", statement: Any = "a text", offset: Any = None) -> Any:
    return SimpleNamespace(kind=kind, statement=statement, table=column.table, columns=(column,),
                           value=SimpleNamespace(clock=clock, offset=offset))  # fmt: skip


def _row(times: Any = None, rows: Sequence[tuple[str, datetime.datetime]] = (("running", AT - HOUR), ("done", AT)),
         ids: Any = 7, identity: Sequence[K.ColumnKey] = (ID,), value: str = "done") -> B.Row:  # fmt: skip
    laid = [HistoryRow(one, at, RowsToken(1, "rows.json", f"/{n}"), "host") for n, (one, at) in enumerate(rows)]
    question: Any = SimpleNamespace(attribute="the status", value=value, token=laid[-1].token if laid else None)
    fetched = AT + HOUR
    return B.Row(question, RawValue(Laid(value, TOKEN), fetched.isoformat(), None),
                 HistoryRows(tuple(laid), None if laid else "no log", fetched, AT - 30 * DAY), identity,
                 SimpleNamespace(value=lambda column: None if ids is None else SimpleNamespace(value=ids)), KEYS,
                 (times or {}).get, fetched)  # fmt: skip


class Fixture:
    """The parts, each telling what it was handed; *one*: whether T-3 names a statement (*shown*: a pass is shown to have
    made the row all the same), *known*: the row before whose
    maker is shown, *away*: the writes aside, which leave the history's word *holds*."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, one: Any = "the statement", known: Any = None, holds: str = "assumed",
                 writes: Any = None, stands_from: datetime.datetime = AT - 9 * DAY, shown: bool = False) -> None:  # fmt: skip
        self.asked: list[Any] = []
        self.handed: dict[str, Any] = {}
        made = SimpleNamespace(by=Pass("def", AT, AT)) if one is not None or shown else stays.NOT_RUN
        recorded = SimpleNamespace(one=one, made=made)

        def of_row(begins: Any, lines: Any, skew: Any, keys: Any, *, ruled_out: Any, missing: Any) -> Any:
            self.handed["of_row"] = begins, lines, skew, keys, ruled_out
            self.gaps = missing({START}, AT)
            return SimpleNamespace(recorded=recorded, premises=((HISTORY.followed, "assumed"), ("the pass", "assumed")))

        def newest_shown(begins: Any, lines: Any, skew: Any, keys: Any, missing: Any) -> Any:
            self.handed["newest_shown"] = begins, lines, skew, keys, missing
            return known

        def aside_of(stretch: Any, row: Any, never: Any) -> aside.Answer:
            self.handed["aside"] = stretch, row, never
            return aside.Answer({WRITE: (("the lines", "assumed"),)}, {})

        def looked_for(identity: Any) -> str:
            self.asked.append(identity)
            return "the asides' prints"

        asks: Any = SimpleNamespace(covered=lambda read: {START: {"a.log": f"of {read}"}}, answered=lambda read: f"its own of {read}")
        monkeypatch.setattr(B, "stay_asks", lambda pin, wanted, row, start, end: (
            self.handed.update(asks=(wanted, row, start, end)), asks)[1])  # fmt: skip
        monkeypatch.setattr(B, "HeldLines", lambda pin, read, identity, values: SimpleNamespace(
            read=read, identity=identity, lines=("a line", "another")))  # fmt: skip
        self.landing: Any = ({"a": ("a.log",)}, (("landed", "holds"),))
        monkeypatch.setattr(B, "landing_of", lambda pin, site: self.landing)
        monkeypatch.setattr(B, "Expected", SimpleNamespace(of_print=lambda site, files, covered, rests: SimpleNamespace(
            left_none=lambda span: (("a gap",) if span[1] > AT else (), (*rests, (f"{covered[site]['a.log']}, {span[0]}", "assumed"))))))
        self.judged: list[Any] = []

        def record_holds(history: Any, away: Any) -> str:
            self.judged.append((history, set(away)))
            return holds

        pin: Any = SimpleNamespace(
            columns_of=lambda attribute: (STATUS,), writes=SimpleNamespace(writes=[_write(BORN)] if writes is None else writes),
            record_holds=record_holds)  # fmt: skip
        self.way = B.ByHistory(pin, HISTORY, SimpleNamespace(of_row=of_row, newest_shown=newest_shown, looked_for=lambda: [
            "the recorder's", "a def's"]), SimpleNamespace(of=aside_of, looked_for=looked_for), SKEW, stands_from)  # type: ignore


def test_a_row_is_asked_about_from_a_day_before_it_was_made_to_its_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = Fixture(monkeypatch)
    fixture.way.asks(_row({BORN: AT - 5 * HOUR}))
    assert fixture.handed["asks"] == (("the asides' prints", "the recorder's", "a def's"), "7", AT - 5 * HOUR - DAY,
                                      AT + HOUR + SKEW)  # fmt: skip
    # the history's first row where that is earlier, or no time is laid; the prints are looked for once
    for times in ({BORN: AT}, {}, None):
        fixture.way.asks(_row(times))
        assert fixture.handed["asks"][2] == AT - HOUR - DAY
    assert fixture.asked == [frozenset({ID})]


def test_the_time_a_row_was_made_is_one_that_an_insert_of_it_took_from_the_database(monkeypatch: pytest.MonkeyPatch) -> None:
    early = {BORN: AT - 5 * HOUR, CHANGED: AT - 6 * HOUR, K.ColumnKey(LOG, "at"): AT - 7 * HOUR}

    def since(*writes: Any) -> Any:
        fixture = Fixture(monkeypatch, writes=list(writes))
        fixture.way.asks(_row(early))
        return fixture.handed["asks"][2] + DAY

    assert since(_write(BORN), _write(CHANGED)) == AT - 6 * HOUR
    for other in (_write(CHANGED, kind="update"), _write(CHANGED, clock="local"), _write(CHANGED, statement=None),
                  _write(CHANGED, offset="a day"), _write(K.ColumnKey(LOG, "at"))):  # fmt: skip
        assert since(_write(BORN), other) == AT - 5 * HOUR


def test_nothing_is_asked_where_the_stay_the_code_or_the_id_is_not_had(monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = Fixture(monkeypatch, stands_from=AT - HOUR - DAY)
    assert not isinstance(fixture.way.asks(_row()), str)
    # an older code may have printed something else, or nothing
    for row, why in ((_row({BORN: AT - HOUR - SKEW}), B.BEFORE_THE_CODE), (_row(rows=()), "no log"),
                     (_row(value="lost"), stays.DISAGREES), (_row(ids=None), B.NO_ID), (_row(ids=7.0), B.NO_ID),
                     (_row(identity=(ID, STATUS)), B.NO_ID)):  # fmt: skip
        fixture.handed.clear()
        assert fixture.way.asks(row) == why == fixture.way.of(row, {}, {}) and fixture.handed == {}


def test_a_stay_from_the_first_row_begins_where_the_row_was_made(monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = Fixture(monkeypatch)
    got = fixture.way.of(_row(rows=[("done", AT)]), {}, {})
    assert isinstance(got, B.Named) and fixture.handed["of_row"][0].n == 0


def test_the_statement_is_named_where_every_excepted_write_is_aside_and_with_all_that_rests_on(
        monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    fixture = Fixture(monkeypatch)
    never: Any = {OTHER: (("its value", "holds"),)}
    got = fixture.way.of(_row({BORN: AT - 5 * HOUR}), "the records", never)  # type: ignore[arg-type]
    assert isinstance(got, B.Named) and got.statement == "the statement" and got.lines == 2
    since = AT - 5 * HOUR - DAY
    assert got.since == since and fixture.gaps == ()
    begins, lines, skew, keys, ruled_out = fixture.handed["of_row"]
    assert (begins.row.value, begins.n, skew, keys, ruled_out) == ("done", 1, SKEW, KEYS, never)
    assert lines.read == "its own of the records" and lines.identity == (ID,)
    # the history's word is asked for the question, with the writes aside; and what was searched, for how long, is named
    assert fixture.judged == [(HISTORY, {WRITE})]
    assert got.rests == ((HISTORY.followed, "assumed"), ("the pass", "assumed"), ("landed", "holds"),
                         (f"of the records, {since}", "assumed"), ("the lines", "assumed"))  # fmt: skip
    # with no earlier row's maker shown the stretch is the row's whole life, and no run is known to have held it
    stretch, row, handed = fixture.handed["aside"]
    assert stretch == aside.Stretch(AT - 5 * HOUR, AT + HOUR, None, AT - 5 * HOUR) and handed == never
    assert (row.lines, row.keys, row.begins, row.skew) == (lines, KEYS, begins, SKEW)
    assert row.covered == {START: {"a.log": "of the records"}} and row.laid(BORN) == AT - 5 * HOUR
    assert row.maker == (Pass("def", AT, AT), ((HISTORY.followed, "assumed"), ("the pass", "assumed")))
    # it begins with the newest one that is
    known = (HistoryRow("ready", AT - 2 * HOUR, TOKEN, "host"), (("its maker", "assumed"),))
    fixture = Fixture(monkeypatch, known=known)
    fixture.way.of(_row(), {}, {})
    assert fixture.handed["aside"][0] == aside.Stretch(AT - 2 * HOUR, AT + HOUR, known[1], AT - HOUR)
    assert fixture.handed["newest_shown"][:4] == fixture.handed["of_row"][:4]


def test_no_statement_is_named_where_a_write_is_open_or_the_maker_is_not_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    opened = Fixture(monkeypatch, holds="broken").way.of(_row(), {}, {})
    assert isinstance(opened, B.Named) and opened.statement is None
    assert [pair for pair in opened.rests if pair[0] == HISTORY.followed] == [(HISTORY.followed, "broken")]
    for shown in (False, True):  # a pass with a line of the time missing beside it is no maker
        fixture = Fixture(monkeypatch, one=None, shown=shown)
        got = fixture.way.of(_row(), {}, {})
        assert isinstance(got, B.Named) and got.statement is None and got.rests[0] == (HISTORY.followed, "assumed")
        assert fixture.handed["aside"][1].maker is None


def test_a_print_whose_files_are_not_known_or_not_searched_leaves_a_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = Fixture(monkeypatch)
    fixture.landing = None
    fixture.way.of(_row(), {}, {})
    assert fixture.gaps == ("files: none",)
    fixture = Fixture(monkeypatch)
    fixture.way.of(_row(), {}, {})
    assert fixture.handed["newest_shown"][4]({START}, AT + SKEW) == ("a gap",)
