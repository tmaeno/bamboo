"""ASIDE (design 3.15.142, C): which excepted writes are shown away for one question, over faces of the pin, the aims and
the held lines; what the code says of a real recorder is read over the small pins of test_querier_stayed."""

from __future__ import annotations

import datetime
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core.keys import Module, SiteKey, Span
from bamboo.codemap.core.models import FunctionTransactions
from bamboo.codemap.panda import view as PV
from bamboo.querier import aims, aside, stayed
from bamboo.querier import ran as R
from bamboo.querier.laidrows import HistoryRow, RowsToken
from tests.codemap_roots import FIXTURE
from tests.test_querier_stayed import CALLERS, HISTORY, STATUS, Pin, _through

M = Module(FIXTURE, "pkg/m.py")
T0 = datetime.datetime(2026, 12, 2, 9)
SKEW = datetime.timedelta(seconds=5)
FREE = (("the maker", "assumed"),)


def _at(seconds: float) -> datetime.datetime:
    return T0 + datetime.timedelta(seconds=seconds)


def _site(line: int) -> SiteKey:
    return SiteKey(Span(M, line, 0, line, 1), "call")


WRITE, BEFORE, REACHED, TELLS, START = (_site(n) for n in range(1, 6))
#: from the row at 0 s to the fetch at 100 s; the row was there from an hour before
OVER = aside.Stretch(_at(0), _at(100), FREE, _at(-3600))


@dataclass(frozen=True)
class Cov:
    """logrecords.Coverage, as far as RAN reads it."""

    searched: tuple[tuple[datetime.datetime, datetime.datetime], ...]
    machine: str = "m1"
    unsearched: tuple[tuple[datetime.datetime, datetime.datetime, str], ...] = ()
    premises: tuple[str, ...] = ("host-clocks-in-step",)
    nothing_to_search: bool = False


SEARCHED = Cov(((_at(-90_100), _at(106)),))
FILE = SimpleNamespace(file="a.log", landing=(("landed", "holds"),))


class Lines:
    """HeldLines' face over (site or None, second, machine, whose row)."""

    def __init__(self, *lines: tuple[Optional[SiteKey], float, str, str]) -> None:
        self.held = [SimpleNamespace(sites=frozenset({site} if site else ()), row=row, record=SimpleNamespace(
            time=_at(second), machine=machine)) for site, second, machine, row in lines]  # fmt: skip

    def at(self, sites: Any) -> list[Any]:
        return [one for one in self.held if one.sites & set(sites)]

    def for_ran(self, sites: Any, whose: Any) -> tuple[list[R.Placement], list[R.Unplaced]]:
        return ([R.Placement(next(iter(one.sites)), one.record.time, whose(one)[0]) for one in self.at(sites)],
                [R.Unplaced(one.record.time) for one in self.held if not one.sites])  # fmt: skip


def _asked(*lines: Any, rows: Sequence[tuple[float, str]] = (), coverage: Any = (SEARCHED,)) -> aside.ForRow:
    laid = tuple(HistoryRow("x", _at(second), RowsToken(1, "rows.json", "/"), host) for second, host in rows)
    found: Any = Lines(*lines)
    whose: Any = lambda one: (one.row, None)  # noqa: E731
    return aside.ForRow(found, whose, {} if coverage is None else {"a.log": coverage}, laid, SKEW)


def _telling(side: str, *sites: SiteKey) -> aims.Telling:
    holds: Any = None
    return aims.Telling({site: {"a": (FILE,)} for site in sites}, holds, (("tells", "assumed"),), side)


def _asides(telling: Sequence[aims.Telling] = (), aim: Any = None, backs: Any = None, recorded: Any = None) -> aside.Asides:
    """One excepted write; what its aim, its write-back and the recorder's call after it say."""
    got: Any = object.__new__(aside.Asides)
    got.excepted, got._backs = frozenset({WRITE}), {} if backs is None else {WRITE: SimpleNamespace(premises=backs)}
    found = aim or aims.Aim(WRITE, None, None, (BEFORE,), (REACHED,), (), (), tuple(telling))  # type: ignore[arg-type]
    got._aim_of = lambda site: found
    got.pin = SimpleNamespace(flow=SimpleNamespace(statement_of=lambda span: "S"))
    call = SimpleNamespace(statements=("S",), same_row=())
    got.recorders = SimpleNamespace(recordings=[] if recorded is None else [call])
    got._first_line = lambda one, statement: recorded
    made: aside.Asides = got
    return made


def _why(got: aside.Answer) -> tuple[str, ...]:
    assert got.away == {} and got.rests == ()
    return got.open[WRITE]


NEVER: Mapping[SiteKey, Any] = {}


def test_a_write_that_can_write_no_such_value_or_puts_back_what_it_read_is_away() -> None:
    by_value = _asides().of(OVER, _asked(), {WRITE: [("its value", "holds"), ("its value", "holds")]})
    assert by_value.away == {WRITE: (("its value", "holds"),)} and by_value.open == {}
    back = _asides(backs=(("the stores", "assumed"),)).of(OVER, _asked(), NEVER)
    assert back.away == {WRITE: (("the stores", "assumed"),)} and back.rests == (("the stores", "assumed"),)
    assert _why(_asides().of(OVER, _asked(), NEVER)) == (aside.NO_LINE_TELLS,)
    elsewhere = _asides(aim=aims.NoAim(WRITE, aims.ELSEWHERE))
    assert _why(elsewhere.of(OVER, _asked(), NEVER)) == (aims.ELSEWHERE,)


@pytest.mark.parametrize("side", [R.LOCKED, R.AFTER])
def test_a_write_is_away_where_the_line_each_run_prints_while_it_holds_the_row_is_not_there(side: str) -> None:
    got = _asides([_telling(side, TELLS)])
    away = got.of(OVER, _asked(), NEVER)
    assert away.open == {} and set(away.rests) == {
        *FREE, ("tells", "assumed"), ("landed", "holds"), ("host-clocks-in-step", "assumed")}  # fmt: skip
    # over the stretch, the clocks' 5 s at both ends
    for second, there in ((-5.1, False), (-4.9, True), (104.9, True), (105.1, False)):
        said = got.of(OVER, _asked((TELLS, second, "m1", R.THIS_ROW)), NEVER)
        assert bool(said.open) == there
    assert _why(got.of(OVER, _asked((None, 50, "m1", R.THIS_ROW)), NEVER)) != ()  # a line at no print may be it
    # what no ask searched, or not over the whole of it, says nothing; and nothing does with no maker known at its start
    assert _why(got.of(OVER, _asked(coverage=None), NEVER)) == (f"{R.NOT_ASKED}: a.log", R.NOT_TELLING)[:1]
    short = Cov(((_at(0), _at(105)),))
    assert R.NOT_SEARCHED in _why(got.of(OVER, _asked(coverage=[short]), NEVER))[0]
    assert R.MAY_BE_HELD in _why(got.of(replace(OVER, free=None), _asked(), NEVER))


def test_a_line_before_the_write_is_looked_for_from_a_day_before_the_row_was_there() -> None:
    got = _asides([_telling(R.BEFORE, BEFORE)])
    assert got.of(OVER, _asked(), NEVER).open == {}
    born = -3600
    for second, why in ((born - 86_500, None), (born - 86_300, R.RUN_BEFORE_SPAN), (-6, R.RUN_BEFORE_SPAN)):
        said = got.of(OVER, _asked((BEFORE, second, "m1", R.THIS_ROW)), NEVER)
        assert said.open == ({} if why is None else {WRITE: (why,)})
    assert _why(got.of(OVER, _asked((BEFORE, 50, "m1", R.THIS_ROW)), NEVER)) == (R.CAME,)
    late = Cov(((_at(born - 86_000), _at(105)),))
    assert R.NOT_SEARCHED in _why(got.of(OVER, _asked(coverage=[late]), NEVER))[0]


def test_a_run_that_reached_the_write_is_no_absence() -> None:
    got = _asides([_telling(R.AFTER, TELLS)])
    assert _why(got.of(OVER, _asked((REACHED, 50, "m1", R.THIS_ROW)), NEVER)) == (R.REACHED,)


RECORDED = (START, {"a": (FILE,)}, (("same row", "holds"),))


def _started(*starts: tuple[float, str], rows: Sequence[tuple[float, str]], row: str = R.THIS_ROW, **more: Any) -> aside.Answer:
    lines = [(START, second, host, row) for second, host in starts]
    return _asides(recorded=RECORDED).of(OVER, _asked(*lines, rows=rows, **more), NEVER)


def test_a_write_whose_next_step_is_the_recorder_is_away_where_each_of_its_lines_has_its_row() -> None:
    """retryChildTasks_JEDI: a run that left no row printed the recorder's first line all the same."""
    away = _started((0, "m1"), (50, "m1"), rows=[(0.1, "m1"), (50.1, "m1")])
    assert away.open == {} and set(away.rests) == {
        ("same row", "holds"), ("landed", "holds"), ("host-clocks-in-step", "assumed")}  # fmt: skip
    assert _started(rows=[]).open == {} == _started(rows=[(50, "m1")]).open
    # by number, by host, and each within the clocks' 5 s
    for starts, rows in ((((50, "m1"),), []), (((50, "m1"), (51, "m1")), [(50, "m1")]), (((50, "m1"),), [(50, "m2")]),
                         (((50, "m1"),), [(56.1, "m1")]), (((50, "m1"),), [(44.9, "m1")])):  # fmt: skip
        assert _why(_started(*starts, rows=rows)) == (aside.A_START_WITH_NO_ROW,)
    assert _started((50, "m1"), (51, "m1"), rows=[(46, "m1"), (55, "m1")]).open == {}
    assert _started((50, "m1"), rows=[(55.9, "m1")]).open == {}  # the clocks, and a second from the line to its row
    assert _started((50, "m1"), (50, "m2"), rows=[(50, "m1"), (50, "m2")]).open == {}
    # no row to spare for a run that left none (R2057): one before the stretch or past it, whose own line may stand
    # outside the time looked at; and the line of a row at its start is looked for as far back as it may stand
    for spare, own in ((-4, -6), (99, 101)):
        assert _why(_started((spare, "m1"), rows=[(own, "m1")])) == (aside.A_START_WITH_NO_ROW,)
    assert _why(_started((-5.9, "m1"), (3, "m1"), rows=[(0, "m1")])) == (aside.A_START_WITH_NO_ROW,)
    assert _started((-4, "m1"), rows=[(-6, "m1"), (0, "m1")]).open == {}
    assert _started((-5.9, "m1"), (3, "m1"), rows=[(0, "m1"), (3, "m1")]).open == {}
    assert _why(_started((104.9, "m1"), rows=[])) == (aside.A_START_WITH_NO_ROW,)
    # a line further off is not asked about; one that may be another's is
    assert _started((-6.1, "m1"), (105.1, "m1"), rows=[]).open == {}
    assert _why(_started((50, "m1"), rows=[(50, "m1")], row="a refusal")) == (aside.MAY_BE_ANOTHERS,)
    loose = _asides(recorded=RECORDED).of(OVER, _asked((None, 50, "m1", R.THIS_ROW)), NEVER)
    assert _why(loose) == (aside.MAY_BE_ANOTHERS,)
    assert _asides(recorded=RECORDED).of(OVER, _asked((None, 110, "m1", R.THIS_ROW)), NEVER).open == {}
    assert _why(_started(rows=[], coverage=None)) == (f"{R.NOT_ASKED}: a.log",)


# --- by the code ------------------------------------------------------------------------------------------------------

RECORDER = """\
        def record(self, key):
            given = {":id": key}
            log.info("R1")
            self.cur.execute("COPY", given)
            log.info("R2")
"""
MORE = """\
        def swallows(self, task):
            try:
                self.cur.execute("COUNTED", {":id": task})
                self.record(task)
            except Exception:
                pass

        def between(self, task):
            try:
                self.cur.execute("NESTED", {":id": task})
                len(task)
                self.record(task)
            except Exception:
                pass

        def tested(self, task):
            try:
                self.cur.execute("SECOND", {":id": task})
                if self.cur.rowcount > 0:
                    self.record(task)
                    log.info("T1")
            except Exception:
                self.conn.rollback()

        def other(self, task, parent):
            self.cur.execute("AFTER", {":id": parent})
            self.record(task)
"""
#: a second recorder, whose first line comes first where the other's does not
TWO = """\
        def record(self, key):
            other = str(key)
            log.info("R1")
            self.cur.execute("COPY", {":id": key})

        def note(self, key):
            log.info("N1")
            self.cur.execute("COPY2", {":id": key})
"""


def _next(at: Path, monkeypatch: pytest.MonkeyPatch, record: str = RECORDER, callers: str = CALLERS + "\n" + MORE,
          files: bool = True, named: bool = True, **parts: Any) -> dict[str, bool]:  # fmt: skip
    """Per calling def whose call may record one statement, whether that statement's next step is the recorder's call."""
    views: Any = Pin(at, record, callers).views(**parts)
    views.fragment.write_backs = []
    monkeypatch.setattr(PV, "write_backs_of", lambda fragment: {})
    monkeypatch.setattr(aside, "landing_of", lambda pin, site: ({"a": (FILE,)}, (("landing", "holds"),)) if files else None)
    monkeypatch.setattr(aside, "names_the_row", lambda prints, holds, column: named)
    recorders = stayed.Recorders(views, STATUS, HISTORY)
    recorders.recordings = [one if one.same_row is None else replace(one, same_row=(("same", "assumed"),))
                            for one in recorders.recordings]  # fmt: skip
    monkeypatch.setattr(type(views), "excepted", lambda self, history: frozenset())
    got = aside.Asides(views, STATUS, recorders, lambda site: aims.NoAim(site, "x"))
    found = {}
    for one in recorders.recordings:
        if len(one.statements) == 1:
            said = got._first_line(one, one.statements[0])
            found[one.target.def_.qualname.split(".")[-1]] = said is not None
            if said is not None:
                assert said[2][:2] == (("same", "assumed"), ("landing", "holds"))
                assert {*aims.EVERY_LINE, *aims.NO_OTHER_PROCESS} <= set(said[2])
    return found


def test_the_next_step_of_a_write_is_the_recorders_call_where_no_way_stands_without_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    got = _next(tmp_path / "a", monkeypatch)
    assert got["straight"] and got["swallows"]  # what the call raises, it had printed its first line before
    # something else may raise before it, or end the write
    assert not got["between"] and not got["counted"] and not got["nested"]
    assert not got["other"]  # the row it hands over is not the one it wrote
    # where the count says that a row was changed, and what is raised is rolled back
    line = next(number for number, text in enumerate(Pin(tmp_path / "d", RECORDER, CALLERS + "\n" + MORE).lines, 1)
                if "self.conn.rollback()" in text)  # fmt: skip
    ends = FunctionTransactions(owner="pkg/m.py::Proxy.tested", rollbacks=[line], through=[])
    assert not got["tested"] and _next(tmp_path / "e", monkeypatch, through=[ends])["tested"]
    # by the lines of the recorder it calls, and no other's
    assert not any(_next(tmp_path / "f", monkeypatch, record=TWO).values())
    # nor where it is not known which calls of its def may end the transaction
    assert not _next(tmp_path / "c", monkeypatch, through=[_through("straight", 1, leaves=True)])["straight"]
    # nothing where no line of the recorder's is known to name the row, or to land
    for more in ({"files": False}, {"named": False}):
        assert not any(_next(tmp_path / str(more), monkeypatch, **more).values())  # type: ignore[arg-type]
    # nor where the INSERT is put aside to run later
    assert not any(_next(tmp_path / "b", monkeypatch, aside="COPY").values())


@pytest.mark.parametrize(("lines", "first"), [
    (['log.info("R1")'], True), (['"""What it does."""', "one = 3", 'log.info("R1")'], True),
    (['given = {":id": key}', 'mine = logging.getLogger("x")', 'mine.info("R1")'], True),
    (['mine = logging.getLogger("x")', "len(key)", 'mine.info("R1")'], False),  # a call that may raise before it
    (["other = str(key)", 'log.info("R1")'], False), (["if key:", "    pass", 'log.info("R1")'], False),
    (["if key:", '    log.info("R1")'], False), (["try:", '    log.info("R1")', "finally:", "    pass"], True),
    (["if key:", "    mine = log", "else:", '    mine = logging.getLogger("x")', 'mine.info("R1")'], False),
    # what may raise with no call written (R2057)
    (['x = key["k"]', 'log.info("R1")'], False), (["x = key.name", 'log.info("R1")'], False),
    (["x = 1 / key", 'log.info("R1")'], False), (["missing_name", 'log.info("R1")'], False),
    (["key.name", 'log.info("R1")'], False), (['x = f"{key}"', 'log.info("R1")'], False),
    (["x = missing_name", 'log.info("R1")'], False), (["key.name = 3", 'log.info("R1")'], False),
    (["x = key.name = 3", 'log.info("R1")'], False), (["x = y = 3", 'log.info("R1")'], False),
    (["a, b = key", 'log.info("R1")'], False), (["x = {key: 1}", 'log.info("R1")'], False),
    (["x = {key}", 'log.info("R1")'], False), (["x = {**key}", 'log.info("R1")'], False),
    (["x = [*key]", 'log.info("R1")'], False), (["x = [missing_name]", 'log.info("R1")'], False),
    (["x = not key", 'log.info("R1")'], False), (["del key", 'log.info("R1")'], False),
    (["x: int", 'log.info("R1")'], False),
    # and what cannot
    (["x = key", "y: dict[str, int] = {'a': x, 'b': [key, 2]}", "z = {1, 2}", "pass", 'log.info("R1")'], True),
])  # fmt: skip
def test_a_recorders_line_comes_first_where_only_the_making_of_its_logger_may_fail_before_it(
        tmp_path: Path, lines: list[str], first: bool) -> None:  # fmt: skip
    body = "".join(f"            {line}\n" for line in [*lines, 'self.cur.execute("COPY", {":id": key})'])
    made = Pin(tmp_path, f"        def record(self, key):\n{body}")
    views = made.views()
    line = made.line('"R1"')
    site = next(one.site for one in made.built if one.site.span.line == line and (one.callee or {}).get("attr") == "info")
    assert views.path.comes_first(site) == first


def test_the_attributes_write_backs_are_those_of_its_columns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    views: Any = Pin(tmp_path).views()
    column = views.columns_of(STATUS)[0]
    other = replace(column, column="other")
    backs = {(WRITE, column): SimpleNamespace(premises=()), (BEFORE, other): SimpleNamespace(premises=())}
    monkeypatch.setattr(PV, "write_backs_of", lambda fragment: backs)
    monkeypatch.setattr(type(views), "excepted", lambda self, history: frozenset({WRITE}))
    got = aside.Asides(views, STATUS, stayed.Recorders(views, STATUS, HISTORY), lambda site: aims.NoAim(site, "x"))
    assert set(got._backs) == {WRITE} and got.excepted == {WRITE}
