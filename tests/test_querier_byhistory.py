"""Who wrote V by the followed history (bamboo.querier.byhistory, design 3.15.143): what is asked of a row, what its parts
are handed, and what the answer rests on.  The parts themselves are faces; stays.beginning is the real one."""

from __future__ import annotations

import datetime
from collections.abc import Sequence
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Optional, cast

import pytest

from bamboo.codemap.core.keys import Module, SiteKey, Span
from bamboo.codemap.sql import keys as K
from bamboo.querier import aside, stays
from bamboo.querier import byhistory as B
from bamboo.querier import bylines as L
from bamboo.querier.bringer import BESIDE, Brought
from bamboo.querier.laidrows import HistoryRow, HistoryRows, Laid, RawValue, RowsToken
from bamboo.querier.stays import Pass
from bamboo.querier.writtenline import END_NOT_FOUND, Since, Stood, Unnamed, Wrote
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")
AT = datetime.datetime(2026, 12, 10, 12)
HOUR, DAY, SKEW = datetime.timedelta(hours=1), datetime.timedelta(days=1), datetime.timedelta(seconds=5)
T, LOG = K.TableKey("t"), K.TableKey("log")
STATUS, ID, BORN, CHANGED = (K.ColumnKey(T, one) for one in ("status", "id", "born", "changed"))
HISTORY: Any = SimpleNamespace(attribute="the status", followed="the history's word")
KEYS = (("one row", "assumed"),)
TOKEN = RowsToken(1, "rows.json", "/r")
#: per value, no write is known to write none of it
NONE: Any = lambda value: {}  # noqa: E731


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
    made the row all the same), *known*: the row before whose maker is shown, *away*: the writes aside, which leave the
    history's word *holds*; *brought*: what is said of every statement, where T-3 names none."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, one: Any = "the statement", known: Any = None, holds: str = "assumed",
                 writes: Any = None, stands_from: datetime.datetime = AT - 9 * DAY, shown: bool = False,
                 brought: Any = "no such row", other: Any = None, match: Any = None, prints: bool = True) -> None:  # fmt: skip
        self.asked: list[Any] = []
        self.handed: dict[str, Any] = {}
        made = SimpleNamespace(by=Pass("def", AT, AT)) if one is not None or shown else stays.NOT_RUN
        recorded = SimpleNamespace(one=one, made=made)

        def of_row(begins: Any, lines: Any, skew: Any, keys: Any, *, ruled_out: Any, missing: Any) -> Any:
            self.handed["of_row"] = begins, lines, skew, keys, ruled_out
            self.gaps = missing({START}, AT)
            self.stayed = SimpleNamespace(recorded=recorded, premises=((HISTORY.followed, "assumed"), ("the pass", "assumed")),
                                          match=stays.Match(Pass("def", AT, AT), ()) if match is None else match or None)
            return self.stayed

        def newest_shown(begins: Any, lines: Any, skew: Any, keys: Any, missing: Any, but: Any = None) -> Any:
            self.handed["newest_shown" if but is None else "but"] = begins, lines, skew, keys, missing, but
            return known if but is None else other

        def brought_by(*handed: Any) -> Any:
            self.handed["bringers"] = handed
            return brought

        def aside_of(stretch: Any, row: Any, never: Any) -> aside.Answer:
            self.handed["aside"] = stretch, row, never
            return aside.Answer({WRITE: (("the lines", "assumed"),)}, {})

        def looked_for(identity: Any) -> str:
            self.asked.append(identity)
            return "the asides' prints"

        asks: Any = SimpleNamespace(covered=lambda read: {START: {"a.log": f"of {read}"}}, answered=lambda read: f"its own of {read}")
        monkeypatch.setattr(B, "stay_asks", lambda pin, wanted, row, start, end: (
            self.handed.update(asks=(wanted, row, start, end)), asks)[1])  # fmt: skip
        monkeypatch.setattr(L, "HeldLines", lambda pin, read, identity, values, until: SimpleNamespace(
            read=read, identity=identity, until=until, lines=("a line", "another")))  # fmt: skip
        #: what the cursor's lines are said to tell, and what they were handed
        self.says: Any = SimpleNamespace(why=B.NO_PRINT, pin=None, looked_for=lambda cannot: (), ends_looked_for=lambda lines, since: ())
        monkeypatch.setattr(B, "WrittenLines", lambda pin, attribute: self.says)
        self.landing: Any = ({"a": ("a.log",)}, (("landed", "holds"),))
        monkeypatch.setattr(L, "landing_of", lambda pin, site: self.landing)
        monkeypatch.setattr(L, "Expected", SimpleNamespace(of_print=lambda site, files, covered, rests: SimpleNamespace(
            left_none=lambda span: (("a gap",) if span[1] > AT else (), (*rests, (f"{covered[site]['a.log']}, {span[0]}", "assumed"))))))
        self.judged: list[Any] = []

        def record_holds(history: Any, away: Any) -> str:
            self.judged.append((history, set(away)))
            return holds

        pin: Any = SimpleNamespace(
            columns_of=lambda attribute: (STATUS,), writes=SimpleNamespace(writes=[_write(BORN)] if writes is None else writes),
            record_holds=record_holds)  # fmt: skip
        recorders: Any = SimpleNamespace(of_row=of_row, newest_shown=newest_shown,
                                         looked_for=lambda: ["the recorder's", "a def's"], surely_prints=prints,
                                         made_after=lambda got, missing: (got, missing({START}, AT + SKEW)))  # fmt: skip
        asides: Any = SimpleNamespace(of=aside_of, looked_for=looked_for)
        bringers: Any = SimpleNamespace(
            of=brought_by, looked_for=lambda never, identity: ("every statement's but", set(never)))  # fmt: skip
        self.way = B.ByHistory(pin, HISTORY, recorders, asides, bringers, SKEW, stands_from)


def test_a_row_is_asked_about_from_a_day_before_it_was_made_to_its_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = Fixture(monkeypatch)
    fixture.way.asks(_row({BORN: AT - 5 * HOUR}), NONE)
    wanted: Any = ("the asides' prints", "the recorder's", "a def's", ("every statement's but", set()))
    assert fixture.handed["asks"] == (wanted, "7", AT - 5 * HOUR - DAY, AT + HOUR + SKEW)
    # the history's first row where that is earlier, or no time is laid; the prints are looked for once
    for times in ({BORN: AT}, {}, None):
        fixture.way.asks(_row(times), NONE)
        assert fixture.handed["asks"][2] == AT - HOUR - DAY
    assert fixture.asked == [frozenset({ID})]
    # but anew where other writes can write none of the value
    fixture.way.asks(_row(), lambda value: {OTHER: ()} if value == "done" else {})
    assert fixture.handed["asks"][0][-1] == ("every statement's but", {OTHER}) and len(fixture.asked) == 2


def test_the_time_a_row_was_made_is_one_that_an_insert_of_it_took_from_the_database(monkeypatch: pytest.MonkeyPatch) -> None:
    early = {BORN: AT - 5 * HOUR, CHANGED: AT - 6 * HOUR, K.ColumnKey(LOG, "at"): AT - 7 * HOUR}

    def since(*writes: Any) -> Any:
        fixture = Fixture(monkeypatch, writes=list(writes))
        fixture.way.asks(_row(early), NONE)
        return fixture.handed["asks"][2] + DAY

    assert since(_write(BORN), _write(CHANGED)) == AT - 6 * HOUR
    for other in (_write(CHANGED, kind="update"), _write(CHANGED, clock="local"), _write(CHANGED, statement=None),
                  _write(CHANGED, offset="a day"), _write(K.ColumnKey(LOG, "at"))):  # fmt: skip
        assert since(_write(BORN), other) == AT - 5 * HOUR


def test_nothing_is_asked_where_the_stay_the_code_or_the_id_is_not_had(monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = Fixture(monkeypatch, stands_from=AT - HOUR - DAY)
    assert not isinstance(fixture.way.asks(_row(), NONE), str)
    # an older code may have printed something else, or nothing
    for row, why in ((_row({BORN: AT - HOUR - SKEW}), B.BEFORE_THE_CODE), (_row(rows=()), "no log"),
                     (_row(value="lost"), stays.DISAGREES), (_row(ids=None), B.NO_ID), (_row(ids=7.0), B.NO_ID),
                     (_row(identity=(ID, STATUS)), B.NO_ID)):  # fmt: skip
        fixture.handed.clear()
        assert fixture.way.asks(row, NONE) == why == fixture.way.of(row, {}, NONE) and fixture.handed == {}


def test_a_stay_from_the_first_row_begins_where_the_row_was_made(monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = Fixture(monkeypatch)
    got = fixture.way.of(_row(rows=[("done", AT)]), {}, NONE)
    assert isinstance(got, B.Named) and fixture.handed["of_row"][0].n == 0


def test_the_statement_is_named_where_every_excepted_write_is_aside_and_with_all_that_rests_on(
        monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    fixture = Fixture(monkeypatch)
    never: Any = {OTHER: (("its value", "holds"),)}
    nevers: Any = lambda value: never if value == "done" else {}  # noqa: E731
    got = fixture.way.of(_row({BORN: AT - 5 * HOUR}), "the records", nevers)  # type: ignore[arg-type]
    assert isinstance(got, B.Named) and got.statement == "the statement" and got.lines == 2
    since = AT - 5 * HOUR - DAY
    assert got.since == since and fixture.gaps == ()
    begins, lines, skew, keys, ruled_out = fixture.handed["of_row"]
    assert (begins.row.value, begins.n, skew, keys, ruled_out) == ("done", 1, SKEW, KEYS, never)
    assert lines.read == "its own of the records" and lines.identity == (ID,) and lines.until == AT + HOUR + SKEW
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
    fixture.way.of(_row(), {}, NONE)
    assert fixture.handed["aside"][0] == aside.Stretch(AT - 2 * HOUR, AT + HOUR, known[1], AT - HOUR)
    assert fixture.handed["newest_shown"][:4] == fixture.handed["of_row"][:4]


def test_no_statement_is_named_where_a_write_is_open_or_the_maker_is_not_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    opened = Fixture(monkeypatch, holds="broken").way.of(_row(), {}, NONE)
    assert isinstance(opened, B.Named) and opened.statement is None
    assert [pair for pair in opened.rests if pair[0] == HISTORY.followed] == [(HISTORY.followed, "broken")]
    for shown in (False, True):  # a pass with a line of the time missing beside it is no maker
        fixture = Fixture(monkeypatch, one=None, shown=shown)
        got = fixture.way.of(_row(), {}, NONE)
        assert isinstance(got, B.Named) and got.statement is None and got.rests[0] == (HISTORY.followed, "assumed")
        assert fixture.handed["aside"][1].maker is None


def test_where_no_call_names_a_statement_every_statement_is_asked_about(monkeypatch: pytest.MonkeyPatch) -> None:
    """3.15.146: from the newest row whose maker is shown and that says another value."""
    named = Brought("the one left", None, {WRITE: ("why",)}, 3, (("the others", "assumed"),))
    known = (HistoryRow("ready", AT - 2 * HOUR, TOKEN, "host"), (("its maker", "assumed"),))
    fixture = Fixture(monkeypatch, one=None, known=known, brought=named)
    got = fixture.way.of(_row({BORN: AT - 5 * HOUR}), {}, NONE)
    assert isinstance(got, B.Named) and (got.statement, got.brought) == ("the one left", named)
    # with what was searched for the lines by which the row that it goes from has a maker
    assert got.rests == (*named.rests, ("landed", "holds"), (f"of {{}}, {AT - 5 * HOUR - DAY}", "assumed"))
    assert got.since == AT - 5 * HOUR - DAY and "but" not in fixture.handed
    row, born, fetched, asked, never, maker = fixture.handed["bringers"]
    # the pass that made the stay's row is asked for of the reading of that row, with the same lines missing
    assert maker() == (fixture.stayed, ("a gap",))
    assert (row, born, fetched, never) == (known, AT - 5 * HOUR, AT + HOUR, NONE)
    assert asked is fixture.handed["aside"][1]
    # one that says the stay's own value is passed over for an older one
    same = (HistoryRow("done", AT - 2 * HOUR, TOKEN, "host"), ())
    fixture = Fixture(monkeypatch, one=None, known=same, other=known, brought=named)
    fixture.way.of(_row(), {}, NONE)
    assert fixture.handed["but"][-1] == "done" and fixture.handed["bringers"][0] == known
    assert fixture.handed["aside"][0].lo == AT - 2 * HOUR  # what is excepted is asked about from the newest, as before
    # where more are left, or none, or nothing is read, no statement is named, and why is handed on
    two = Brought(None, None, {WRITE: ("why",), OTHER: ("why",)}, 2, ())
    for brought in (two, Brought(None, None, {}, 4, ()), "no such row"):
        got = Fixture(monkeypatch, one=None, brought=brought).way.of(_row(), {}, NONE)
        assert isinstance(got, B.Named) and got.statement is None and got.brought is brought
        assert got.rests[0] == (HISTORY.followed, "assumed")
    # and where a call names one, the others are not asked about
    fixture = Fixture(monkeypatch, brought=named)
    got = fixture.way.of(_row(), {}, NONE)
    assert isinstance(got, B.Named) and got.statement == "the statement" and got.brought is None
    assert "bringers" not in fixture.handed


def test_a_print_whose_files_are_not_known_or_not_searched_leaves_a_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = Fixture(monkeypatch)
    fixture.landing = None
    fixture.way.of(_row(), {}, NONE)
    assert fixture.gaps == ("files: none",)
    fixture = Fixture(monkeypatch)
    fixture.way.of(_row(), {}, NONE)
    assert fixture.handed["newest_shown"][4]({START}, AT + SKEW) == ("a gap",)


def test_the_rows_table_is_told_where_its_maker_writes_that_alone_and_the_log_covers_its_birth(
        monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """3.15.149, B3."""
    def table(tables: Sequence[Any] = (T,), read: Optional[str] = "T", kept: Optional[datetime.datetime] = AT - HOUR,
              one: Any = "the statement") -> Any:  # fmt: skip
        fixture = Fixture(monkeypatch, one=one)
        recorders: Any = fixture.way.recorders
        recorders.writes_at = lambda statement: [SimpleNamespace(table=each) for each in tables] if statement == one else []
        row = _row()
        row = replace(row, laid=replace(row.laid, table=read), history=replace(row.history, kept_from=kept))
        fixture.way.of(row, {}, NONE)
        return fixture.handed["aside"][1].table

    assert table() == T
    assert table(read=None) is None and table(tables=[T, LOG]) is None and table(tables=[LOG]) is None and table(one=None) is None
    # the log is not whole from before the row was made
    assert table(kept=None) is None and table(kept=AT - HOUR + SKEW) is None


def _told(monkeypatch: pytest.MonkeyPatch, says: Any, copies: Any = None, rows: Any = None, **parts: Any) -> tuple[Any, Any]:
    """The answer where the cursor's lines say *says*, and what they were asked with."""
    fixture, asked = Fixture(monkeypatch, **parts), []
    fixture.says.why = None

    def of(*handed: Any) -> Any:
        asked.append(handed)
        return says

    fixture.says.of = of
    fixture.says.looked_for = lambda cannot: ("the cursor's prints",)
    fixture.way.recorders.copies = copies  # type: ignore[misc]
    got = fixture.way.of(_row({BORN: AT - 5 * HOUR}) if rows is None else _row(rows=rows), {}, NONE)
    assert fixture.handed["asks"][0][-1] == "the cursor's prints"
    return got, asked[0]


def test_the_cursors_lines_name_the_statement_where_the_history_names_none(monkeypatch: pytest.MonkeyPatch) -> None:
    wrote = Wrote("the written one", 2, (("its lines", "assumed"),), (Stood(AT, AT),))  # type: ignore[arg-type]
    got, asked = _told(monkeypatch, wrote, one=None)
    assert (got.statement, got.by_line, got.written) == ("the written one", True, wrote)
    assert got.rests == (*wrote.rests, *KEYS, *BESIDE)
    # where the history names the same, it is named as it was; where another, no statement is
    same = replace(wrote, statement="the statement")  # type: ignore[arg-type]
    got, _asked = _told(monkeypatch, same)
    assert (got.statement, got.by_line, got.written) == ("the statement", False, same) and got.rests[0] == (HISTORY.followed, "assumed")
    got, _asked = _told(monkeypatch, wrote)
    assert (got.statement, got.by_line, got.written) == (None, False, B.TWO_NAMED)
    # and what the lines leave open takes no name away
    got, _asked = _told(monkeypatch, "a line is not read")
    assert (got.statement, got.written) == ("the statement", "a line is not read")
    named = Brought("the one left", None, {WRITE: ("why",)}, 3, ())
    assert _told(monkeypatch, wrote, one=None, brought=named)[0].statement is None


def test_a_name_the_cursors_lines_do_not_bear_out_is_not_given(monkeypatch: pytest.MonkeyPatch) -> None:
    left = Brought("the statement", None, {WRITE: ("why",)}, 3, ())
    by_call: dict[str, Any] = {}
    by_left: dict[str, Any] = {"one": None, "brought": left}
    both, others = {"the statement", "another"}, {"another", "a third"}
    for why, may, how, held in (("two", both, by_call, True), ("two", both, by_left, False), ("two", others, by_call, False),
                                 ("two", others, by_left, False), ("none", (), by_call, False), ("none", (), by_left, False)):  # fmt: skip
        got, _asked = _told(monkeypatch, Unnamed(why, frozenset(may)), **how)  # type: ignore[arg-type]
        assert (got.statement, got.by_line, got.written) == (
            ("the statement", False, why) if held else (None, False, f"{B.NOT_BORNE_OUT}: {why}"))
    got, _asked = _told(monkeypatch, Unnamed("two", frozenset()), one=None)
    assert (got.statement, got.written) == (None, "two")  # there was no name


NO_PASS, TWO_PASSES = (stays.Match(None, (), why) for why in (stays.FEWER, stays.MORE))
LATE = (Stood(AT - HOUR, AT - HOUR / 2),)


@pytest.mark.parametrize("spans, then", [
    ((Stood(AT, AT + HOUR),), None), ((Stood(AT - HOUR, AT + HOUR),), None), ((Stood(AT + SKEW, AT + HOUR),), None),
    ((Stood(AT - HOUR, AT - SKEW),), None), ((Stood(AT + 1.3 * SKEW, AT + HOUR),), B.NONE_THEN),
    ((Stood(AT - HOUR, AT - 1.1 * SKEW),), B.NONE_THEN), (LATE, B.NONE_THEN), ((), B.NONE_THEN),
    ((*LATE, Stood(AT + HOUR / 2, AT + HOUR)), B.NONE_THEN),  # the time lies between two
    ((Stood(AT - HOUR, None, END_NOT_FOUND),), END_NOT_FOUND), ((Stood(AT + HOUR, None, END_NOT_FOUND),), B.NONE_THEN),
    ((Stood(AT - HOUR, None, END_NOT_FOUND), Stood(AT, AT)), None), ((*LATE, Stood(AT, AT, "unsaid")), "unsaid"),
], ids=["at-once", "within", "just-after", "just-before", "after", "before", "long-before", "undone", "between", "no-end", "no-end-after",
        "one-with-an-end", "not-told"])  # fmt: skip
def test_a_name_by_the_cursors_lines_needs_one_at_the_time_of_the_change(
        monkeypatch: pytest.MonkeyPatch, spans: Any, then: Optional[str]) -> None:  # fmt: skip
    wrote, named = Wrote("the one", 1, (), spans), then != B.NONE_THEN  # type: ignore[arg-type]
    left = Brought("the one", None, {WRITE: ("why",)}, 3, ())  # type: ignore[arg-type]
    for how in ({}, {"brought": left}):  # a pass of the recorder's is there, and does not do in its place
        got, _asked = _told(monkeypatch, wrote, one=None, **how)
        assert (got.statement, got.by_line, got.then) == ("the one" if named else None, named and not how, then)
    got, _asked = _told(monkeypatch, "a line is not read", one=None, match=NO_PASS)
    assert (got.statement, got.then) == (None, None)  # there was no name
    # where a call names it, a pass that holds the recorder's made the change
    got, _asked = _told(monkeypatch, replace(wrote, statement="the statement"))  # type: ignore[arg-type]
    assert (got.statement, got.then) == ("the statement", None)
    # but not where the history's premise does not hold, and the cursor's lines alone name it
    got, _asked = _told(monkeypatch, wrote, holds="broken")
    assert (got.statement, got.then) == ("the one" if named else None, then)


def test_the_history_s_second_is_any_time_of_it(monkeypatch: pytest.MonkeyPatch) -> None:
    whole = AT.replace(microsecond=0)
    second = datetime.timedelta(seconds=1)
    wrote = Wrote("the one", 1, (), (Stood(whole + SKEW + second, None, None),))  # type: ignore[arg-type]
    for time, named in ((whole, True), (whole + second / 2, False)):
        got, _asked = _told(monkeypatch, wrote, one=None, rows=(("running", AT - HOUR), ("done", time)))
        assert (got.statement is not None) == named


def test_the_one_left_needs_a_pass_of_the_recorder_where_the_cursor_says_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    left = Brought("the one", None, {WRITE: ("why",)}, 3, ())  # type: ignore[arg-type]
    for match, prints, named in ((None, True, True), (NO_PASS, True, False), (NO_PASS, False, True), (False, True, False),
                                 (False, False, True), (TWO_PASSES, True, True)):  # fmt: skip
        how: dict[str, Any] = {"one": None, "brought": left, "match": match, "prints": prints}
        silent = Fixture(monkeypatch, **how).way.of(_row(), {}, NONE)
        unread, _asked = _told(monkeypatch, "a line is not read", **how)
        for got in (silent, unread):
            assert isinstance(got, B.Named) and got.brought is left
            assert (got.statement, got.then) == (("the one", None) if named else (None, B.NONE_THEN))


def test_the_cursors_lines_are_read_from_when_the_row_said_another_value(monkeypatch: pytest.MonkeyPatch) -> None:
    copies = (("a copy", "assumed"),)
    known = (HistoryRow("ready", AT - 2 * HOUR, TOKEN, "host"), (("its maker", "assumed"),))
    # a history that copies the row: from its row before the stay's, and the row said the value at the stay's
    (_value, _lines, since, table, until, skew, cannot, missing) = _told(monkeypatch, "none", copies)[1]
    assert (since, table, until, skew, cannot) == (Since(AT - HOUR, copies), None, AT + HOUR, SKEW, {})
    assert missing({START}, AT + SKEW)[0] == ("a gap",)
    # one that is handed its value: from the newest row whose maker is shown, or from the row's birth
    assert _told(monkeypatch, "none", one=None, known=known)[1][2] == Since(AT - 2 * HOUR, known[1])
    assert _told(monkeypatch, "none", known=known)[1][2] == Since(AT - 2 * HOUR, known[1])  # whether the history names one or not
    assert _told(monkeypatch, "none")[1][2] == Since(AT - 5 * HOUR)
    assert _told(monkeypatch, "none", copies, rows=(("done", AT),))[1][2] == Since(AT)


def test_a_pin_whose_cursor_prints_nothing_is_read_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    same = (HistoryRow("done", AT - 2 * HOUR, TOKEN, "host"), ())
    fixture = Fixture(monkeypatch, known=same)
    got = fixture.way.of(_row(), {}, NONE)
    assert isinstance(got, B.Named) and got.written is None and not got.by_line and "but" not in fixture.handed


def test_how_the_transactions_ended_is_asked_in_a_second_round_over_the_same_time(monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = Fixture(monkeypatch)
    handed: list[Any] = []

    def ends_asked(*given: Any) -> str:
        handed.append(given)
        return "the ends"

    monkeypatch.setattr(B, "ends_asked", ends_asked)
    monkeypatch.setattr(B, "HeldLines", lambda pin, read, identity, values, until: (read, until))
    assert fixture.way.more(_row(), cast(Any, "the records"), NONE) == "the ends"
    ((written, row, lines, since, end),) = handed
    assert written is fixture.way.written and row.id == "7" and lines == ("its own of the records", AT + HOUR + SKEW)
    assert (since, end) == (AT - HOUR - DAY, AT + HOUR + SKEW)
    assert fixture.way.more(_row(ids=None), {}, NONE) == B.NO_ID
