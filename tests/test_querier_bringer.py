"""Which statement brought the value: the one left (bamboo.querier.bringer; design 3.15.146)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import SiteKey
from bamboo.codemap.core.texts import HoleKey
from bamboo.codemap.core.view import FlowView
from bamboo.codemap.sql import keys as K
from bamboo.querier import aims, bringer
from bamboo.querier import place as P
from bamboo.querier import ran as R
from bamboo.querier import targetholds as T
from bamboo.querier.aside import UNREAD_LINE, ForRow, Open
from bamboo.querier.laidrows import HistoryRow, RowsToken
from bamboo.querier.stays import Beginning
from tests.test_querier_aside import FILE, SEARCHED, SKEW, Lines, _at, _run, _site
from tests.test_querier_targetholds import COLUMN as ID
from tests.test_querier_targetholds import (  # noqa: F401  # view: a fixture
    _call,
    _placed,
    view,
)

TABLE, OTHER = K.TableKey("t"), K.TableKey("u")
COLUMN = K.ColumnKey(TABLE, "state")
#: statements that write the column, one that makes a row, one that deletes one; and prints
ONE, TWO, THREE, NEW, GONE = (_site(n) for n in range(1, 6))
PAST, BESIDE = _site(11), _site(12)
#: the rows of the history: K at 0 s, the one before the stay's at 40 s, and the stay's at 50 s, by the machine m1
ROWS = (("ready", 0), ("held", 40), ("done", 50))
ABSENT = (("no line", "assumed"),)


def _constant(value: Any) -> E.Constant:
    return E.Constant(value, type(value).__name__)


class World:
    """A pin, a recorder and what sets a write aside, each as far as the reading asks them."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, sites: Sequence[SiteKey] = (ONE, TWO), *,
                 deletes: Any = ((GONE, TABLE),), whole: bool = True, listed: bool = True) -> None:  # fmt: skip
        self.absent: dict[SiteKey, Any] = {}  # what the lines of a write say: ABSENT where not given
        self.asked: list[tuple[SiteKey, Any, Any]] = []
        self.own: dict[SiteKey, Any] = {}
        self.backs: dict[SiteKey, Any] = {}
        self.excepted: Optional[frozenset[SiteKey]] = frozenset()
        self.binds: dict[SiteKey, Sequence[Any]] = {}  # what is stored under the bind that the WHERE asks the column by
        self.counts: dict[float, int] = {}
        self.whole_fills = True
        self.never: dict[Any, Mapping[SiteKey, Any]] = {}
        self.lines: list[Any] = []
        self.placed: Sequence[Any] = ()  # where each line may stand
        self.also: frozenset[SiteKey] = frozenset()  # prints that each line may be of as well
        self.coverage: Any = (SEARCHED,)  # what was searched of the file of any print
        self.tied: list[tuple[Any, ...]] = []  # what was asked of each line, whose row it is
        self.known: Any = self.row(0), (("the maker", "assumed"),)
        writes = [SimpleNamespace(site=site, statement="s", kind="insert" if site == NEW else "update", table=TABLE)
                  for site in sites]  # fmt: skip
        gone = [SimpleNamespace(site=site, statement="d", kind="delete", table=table) for site, table in deletes]
        store = SimpleNamespace(site=THREE, statement=None, kind="assign", table=None)

        def record_holds(history: Any, away: Any) -> str:
            return "assumed" if self.excepted is not None and self.excepted <= set(away) else "broken"

        self.pin: Any = SimpleNamespace(
            columns_of=lambda attribute: (COLUMN,), whole_where=lambda text: (),
            writes=SimpleNamespace(writes=[*writes, *gone, store], writers_of=lambda attribute: SimpleNamespace(
                writes=[*writes, store], statements_complete=whole, statements_assumed=(("the list", "assumed"),))),
            flow=SimpleNamespace(statement_of=lambda span: ("the statement at", span.line), expr_of=lambda one: one),
            fills_of=lambda text, bind: SimpleNamespace(
                fills=[SimpleNamespace(value=one) for one in self.binds[text.at]], whole=self.whole_fills,
                premises=(("the fills", "holds"),)), record_holds=record_holds)
        self.recorders: Any = SimpleNamespace(
            history=SimpleNamespace(attribute="state", followed="the history"), listed=listed,
            texts_at=lambda site: [SimpleNamespace(op="update", at=site)] if site in self.binds else [],
            count_said=lambda statement, line: self.counts.get((line.record.time - _at(0)).total_seconds()),
            premises=(("the recorder", "holds"),))
        self.aim: Any = self.telling()

        def row_said(record: Any, *args: Any, **more: Any) -> tuple[str, Any]:
            self.tied.append((*args, more))
            return record.row, SimpleNamespace(premises=("a tie", "by"), verdicts=(("by", "assumed"),))

        monkeypatch.setattr(bringer, "row_said", row_said)
        monkeypatch.setattr(bringer, "takes_by", lambda text, columns, whole: SimpleNamespace(
            bind=":b", rests=(("the where", "assumed"),)) if text.at in self.binds else None)  # fmt: skip

    @staticmethod
    def telling(holds: Any = "the value it takes the row by", *sites: SiteKey) -> Any:
        """An aim with a print before the write, and one of *sites* that every run which changed the row passes after."""
        rests = (("the value", "holds"),)
        sides = ((R.BEFORE, (TWO,)), (R.AFTER, sites or (PAST, BESIDE)))
        return SimpleNamespace(telling=[aims.Telling({one: {"a": (FILE,)} for one in at}, holds, rests, side)
                                        for side, at in sides])  # fmt: skip

    @staticmethod
    def row(n: int, rows: Sequence[tuple[str, float]] = ROWS, host: Optional[str] = "m1") -> HistoryRow:
        return HistoryRow(rows[n][0], _at(rows[n][1]), RowsToken(1, "rows.json", "/"), host)

    # --- Asides' face ---

    def no_line(self, site: SiteKey, stretch: Any, asked: Any) -> Any:
        self.asked.append((site, stretch, asked.maker))
        return self.absent.get(site, ABSENT)

    def own_runs(self, site: SiteKey, stretch: Any, asked: Any) -> Any:
        return self.own.get(site)

    def aim_of(self, site: SiteKey) -> Any:
        return self.aim

    @staticmethod
    def prints_of(sites: Any, identity: Any) -> Any:
        return list(sites), identity

    # --- the reading ---

    def left_by_line(self, *sites: SiteKey, why: str = "a line of it is there") -> World:
        self.absent |= {site: Open((why,)) for site in sites}
        return self

    def of(self, rows: Sequence[tuple[str, float]] = ROWS, n: Optional[int] = None) -> Any:
        """*n*: the row that begins the stay, the last by default."""
        n = len(rows) - 1 if n is None else n
        laid = tuple(self.row(one, rows) for one in range(len(rows)))
        found: Any = Lines(*self.lines)
        found.identity, found.laid = (ID,), SimpleNamespace(value=lambda column: SimpleNamespace(value=7))
        for number, one in enumerate(found.held):
            one.record.token, one.record.row, one.sites = "the evidence", one.row, one.sites | self.also
            one.placed, one.removed = (self.placed[number],) if self.placed else ("placed",), (("less", "holds"),)
        maker: Any = ("the maker", ())
        covered: Any = SimpleNamespace(get=lambda site, none: none if self.coverage is None else {"a.log": self.coverage})
        asked = ForRow(found, (("one row", "holds"),), covered, Beginning(laid[n], n, laid, ()), SKEW, maker)
        self.made = bringer.Bringers(self.pin, self.recorders, self)  # type: ignore[arg-type]
        return self.made.of(self.known, _at(-3600), _at(100), asked, lambda value: self.never.get(value, {}))

    def left(self, **more: Any) -> dict[SiteKey, tuple[str, ...]]:
        got = self.of(**more)
        assert (got.statement is None) == (len(got.left) != 1) and got.none_can == (not got.left)
        return dict(got.left)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return World(monkeypatch)


def test_the_one_statement_that_is_not_set_aside_wrote_the_value(world: World) -> None:
    got = world.left_by_line(ONE).of()
    assert got.statement == ("the statement at", 1) and got.away == 1
    assert dict(got.left) == {ONE: ("a line of it is there",)}
    assert set(got.rests) == {("the maker", "assumed"), ("the list", "assumed"), *ABSENT}
    # each is asked from K to the fetch, with what K's run rests on, and with no maker to except
    assert [site for site, _stretch, _maker in world.asked] == [ONE, TWO]
    assert {(one.lo, one.hi, one.free, one.born, maker) for _site, one, maker in world.asked} == {
        (_at(0), _at(100), (("the maker", "assumed"),), _at(-3600), None)}


def test_two_left_name_nobody_and_none_left_is_no_open_answer(world: World) -> None:
    none = world.of()
    assert none.none_can and none.statement is None and none.run is None and none.away == 2
    two = world.left_by_line(ONE, TWO).of()
    assert not two.none_can and two.statement is None and two.run is None and list(two.left) == [ONE, TWO]


def test_nothing_is_read_with_no_row_before_or_where_the_list_is_not_whole(
        monkeypatch: pytest.MonkeyPatch, world: World) -> None:  # fmt: skip
    world.known = None
    assert world.of() == bringer.NO_ROW_BEFORE and world.asked == []
    for more in ({"whole": False}, {"listed": False}):
        assert World(monkeypatch, **more).of() == bringer.NOT_LISTED  # type: ignore[arg-type]


def test_a_statement_is_away_by_its_value_or_where_it_puts_back_what_it_read(world: World) -> None:
    world.left_by_line(ONE, TWO)
    world.never["done"] = {ONE: (("its value", "holds"),)}
    world.backs[TWO] = SimpleNamespace(premises=(("the stores", "assumed"),))
    got = world.of()
    assert got.none_can and {("its value", "holds"), ("the stores", "assumed")} <= set(got.rests) and world.asked == []


def test_an_insert_is_away_where_every_delete_of_its_tables_is(monkeypatch: pytest.MonkeyPatch) -> None:
    """getTasksToRefine_JEDI deletes a registered task's row and makes it anew later."""
    away = World(monkeypatch, (NEW,))
    assert away.left() == {} and [one[0] for one in away.asked] == [GONE] and set(ABSENT) <= set(away.of().rests)
    there = World(monkeypatch, (NEW,)).left_by_line(GONE, why="not asked: a.log")
    assert there.left() == {NEW: (bringer.MAY_BE_NEW, "not asked: a.log")}
    # another table's says nothing, and one of a table that is not known may be of this one
    assert World(monkeypatch, (NEW,), deletes=((GONE, OTHER),)).left_by_line(GONE).left() == {}
    assert World(monkeypatch, (NEW,), deletes=((GONE, None),)).left() == {NEW: (bringer.MAY_BE_NEW,)}


def test_a_statement_is_read_by_its_own_lines_where_no_missing_line_tells(world: World) -> None:
    world.left_by_line(ONE)
    harmless = [_run(20, "other"), _run(20, row=False), _run(20, value=None, sets=False), _run(-9, by=-5.1)]
    world.own[ONE] = harmless, (("its lines", "assumed"),)
    got = world.of()
    assert got.none_can and ("its lines", "assumed") in got.rests
    # one that was to write it and may have since K: whether it called the recorder or not, and seen to end or not
    for run in (_run(20), _run(20, called=True), _run(-9, by=-4.9), _run(70), replace(_run(-9), by=None)):
        world.own[ONE] = [*harmless, run], ()
        assert world.left() == {ONE: (bringer.A_RUN_WROTE,)}
    for run in (_run(20, value=None), _run(20, row=None), _run(20, value=None, sets=None),
                replace(_run(20), said=None)):  # fmt: skip
        world.own[ONE] = [run], ()
        assert world.left() == {ONE: (UNREAD_LINE,)}
    world.own[ONE] = Open(("not asked: b.log",))
    assert world.left() == {ONE: ("not asked: b.log",)}


def test_a_statement_that_runs_on_a_value_the_row_never_held_is_away(world: World) -> None:
    """set_scout_job_data_to_tasks_jedi_db takes a task only while it is running."""
    world.left_by_line(ONE)
    world.binds[ONE] = [_constant("running")]
    got = world.of()
    assert got.none_can
    assert {("the where", "assumed"), ("the fills", "holds"), ("the history", "assumed")} <= set(got.rests)
    # the row said it at K, or after
    for rows in ((("running", 0), *ROWS[1:]), (ROWS[0], ("running", 40), ROWS[2])):
        world.known = world.row(0, rows), ()
        assert world.left(rows=rows) == {ONE: ("a line of it is there",)}
    # before K is no matter
    older = (("running", -20), *ROWS)
    world.known = world.row(1, older), ()
    assert world.left(rows=older) == {}
    world.known = world.row(0), ()
    # that the stay's own row says it is no matter where that is the newest: the run is not later than its own row
    again = (*ROWS[:2], ("running", 50))
    assert world.left(rows=again) == {}
    # but where the value was recorded over itself since, a run may have found it there; not in a row after the fetch
    assert world.left(rows=(*again, ("running", 60)), n=2) == {ONE: ("a line of it is there",)}
    assert world.left(rows=(*again, ("running", 101)), n=2) == {}
    for binds in ([_constant("running"), _constant("held")], [_constant("running"), "a name"], [_constant(None)]):
        world.binds[ONE] = binds
        assert world.left() == {ONE: ("a line of it is there",)}
    world.binds[ONE], world.whole_fills = [_constant("running")], False
    assert world.left() == {ONE: ("a line of it is there",)}


def test_the_value_may_have_come_by_a_write_that_leaves_no_row(world: World) -> None:
    world.left_by_line(ONE, TWO)
    world.binds[ONE] = [_constant("running")]
    world.excepted = frozenset({TWO})
    assert world.left() == {ONE: ("a line of it is there",), TWO: ("a line of it is there",)}
    # it can write no such value: that is asked of the value the statement runs on, not of the stay's
    world.never["done"] = {TWO: (("not the stay's", "holds"),)}
    assert set(world.left()) == {ONE}
    world.never["running"] = {TWO: (("not that one", "holds"),)}
    got = world.of()
    assert got.none_can and {("not the stay's", "holds"), ("not that one", "holds")} <= set(got.rests)
    # and a statement that leaves no row itself may have run after the stay's
    world.excepted = frozenset({ONE, TWO})
    world.never["running"] = {ONE: (), TWO: ()}
    assert set(world.left()) == {ONE}


OURS = (PAST, 48, "m1", R.THIS_ROW)


@pytest.mark.parametrize(("lines", "seen"), [
    ([OURS], 48), ([(BESIDE, 48, "m1", R.THIS_ROW)], 48), ([], None),
    # from K to the fetch, a clock's 5 s allowed at both ends: the line is there, however far from R
    ([(PAST, -4.9, "m1", R.THIS_ROW)], -4.9), ([(PAST, 56, "m1", R.THIS_ROW)], 56),
    ([(PAST, 104.9, "m1", R.THIS_ROW)], 104.9),
    ([(PAST, -5.1, "m1", R.THIS_ROW)], None), ([(PAST, 105.1, "m1", R.THIS_ROW)], None),
    ([OURS, (PAST, -5.1, "m1", R.THIS_ROW)], 48),
    ([(TWO, 48, "m1", R.THIS_ROW)], None),  # a line before the write
    ([(PAST, 48, "m2", R.THIS_ROW)], None), ([OURS, (PAST, 49, "m2", R.THIS_ROW)], 48),  # another machine's
    ([(PAST, 48, "m1", R.OTHER_ROW)], None), ([(PAST, 48, "m1", R.NO_ID_HOLE)], None),
    # the line of the run before, past its own row at 40 s, and ours 6 s past R: either may be ours
    ([(PAST, 40.1, "m1", R.THIS_ROW), (PAST, 56, "m1", R.THIS_ROW)], None),
    ([OURS, (BESIDE, 49, "m1", R.THIS_ROW)], None), ([OURS, (PAST, 90, "m1", R.THIS_ROW)], None),
    ([OURS, (PAST, 47, "m1", R.THIS_ROW)], 48),  # that one says it changed no row
    ([(PAST, 48, "m1", R.MAY_BE_THIS_ROW)], None), ([OURS, (PAST, 49, "m1", R.MAY_BE_THIS_ROW)], None),
    ([OURS, (PAST, 49, "m1", R.NO_ID_HOLE)], 48),
    # a line that stands at no print may be ours
    ([OURS, (None, 70, "m1", R.THIS_ROW)], None), ([OURS, (None, 106, "m1", R.THIS_ROW)], 48),
])  # fmt: skip
def test_the_run_is_that_of_the_one_line_that_every_run_prints_from_k_to_the_fetch(
        world: World, lines: Any, seen: Optional[float]) -> None:  # fmt: skip
    world.left_by_line(ONE)
    world.lines, world.counts = lines, {47: 0, 48: 1}
    got = world.of()
    assert got.statement is not None and (got.run is None) == (seen is None)
    if got.run is not None and seen is not None:
        assert (got.run.at, got.run.evidence) == (_at(seen), "the evidence")
    world.also = frozenset({TWO})  # a line that may be another print's
    assert world.of().run is None


def test_no_run_is_told_where_its_line_or_its_row_may_not_be_there(world: World) -> None:
    world.lines = [OURS]
    assert world.left_by_line(ONE).of().run is not None
    # the statement may leave no row of the history: R need not be the row of the run that wrote the value
    for excepted, told in ((frozenset({TWO}), True), (frozenset({ONE}), False), (None, False)):
        world.excepted = excepted
        assert world.of().statement is not None and (world.of().run is not None) == told
    world.excepted = frozenset()
    # its files not asked, no machine that answered, or searched for a part of the time alone
    for coverage in (None, (), (replace(SEARCHED, searched=((_at(-90_100), _at(60)),)),)):
        world.coverage = coverage
        assert world.of().statement is not None and world.of().run is None
    world.coverage = (SEARCHED,)
    # updateTaskModTimeJEDI: no print that every run which changed the row passes before its write stands
    world.aim = SimpleNamespace(reached_by=(PAST,), telling=world.aim.telling[:1])
    assert world.of().statement is not None and world.of().run is None
    world.aim = aims.NoAim(ONE, aims.ELSEWHERE)
    assert world.of().statement is not None and world.of().run is None


def test_a_line_is_the_rows_by_what_the_historys_reading_asks_and_the_run_rests_on_that(world: World) -> None:
    world.lines = [OURS]
    got = world.left_by_line(ONE).of()
    ((placed, own, identity, laid, holds, more),) = world.tied
    assert (placed, own, identity, holds) == (("placed",), {PAST, BESIDE}, (ID,), world.aim.telling[1].holds)
    assert laid.value(ID).value == 7
    assert more == {"narrowed": (("less", "holds"),), "key_premises": (("one row", "holds"),)}
    # what the line is there by, whose it is, and that R is the row of its run (R2278 1)
    assert got.run.rests == (("the value", "holds"), ("landed", "holds"), ("host-clocks-in-step", "assumed"),
                             ("a tie", None), ("by", "assumed"), ("the recorder", "holds"), ("the history", "assumed"),
                             ("log-times-utc", "assumed"))  # fmt: skip
    assert not set(got.run.rests) & set(got.rests)  # the name stands without them


def test_a_line_that_shows_another_value_than_the_statement_takes_its_row_by_gives_no_run(
        world: World, view: FlowView, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811  # fmt: skip
    """R2274 1: by the tie itself, over a def that takes its row by ``tid``; each line shows our row's id, 7."""
    monkeypatch.setattr(bringer, "row_said", T.row_said)
    want, where = _call(view, "plain", "record(", "tid")
    value = T.value_of(want)
    assert value is not None
    hole = HoleKey(None, False, 0, False)

    def run(*shown: tuple[str, str], text: str = "7", only: bool = True) -> Any:
        world.aim = world.telling(T.TargetHolds(view, where, value, only=only))
        made = [_placed(*_call(view, "plain", marker, name)) for marker, name in shown]
        world.placed = [P.Placed(one.print, None, {hole: text}, 0, "as built", None, None, one.template,
                                 frozenset({hole}), ("a print",)) for one in made]  # fmt: skip
        world.lines = [(PAST, 48 + n, "m1", R.THIS_ROW) for n in range(len(shown))]
        got = world.left_by_line(ONE).of()
        assert got.statement is not None
        return got.run

    after = ('"after"', "tid")
    got = run(after)
    assert got.at == _at(48) and ("a print", None) in got.rests
    assert run(("log.info(other)", "other")) is None  # another object's id, though it is our row's
    assert run(("int(tid)", "int(tid)")) is None  # another form of the value
    assert run(after, text="8") is None  # the row of another id
    assert run(after, only=False) is None  # it may take its row by a constant
    assert run(after, after) is None  # two runs, and which is not said
    assert run(after, ("log.info(other)", "other")).at == _at(48)


def test_the_lines_of_every_statement_that_may_write_the_value_are_looked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    made = World(monkeypatch, (ONE, TWO, NEW))
    made.of()
    assert made.made.looked_for({TWO}, (COLUMN,)) == ([ONE, GONE], (COLUMN,))
    unknown = World(monkeypatch, (ONE,), deletes=((GONE, None),))
    unknown.of()
    assert unknown.made.looked_for((), (COLUMN,)) == ([ONE], (COLUMN,))
