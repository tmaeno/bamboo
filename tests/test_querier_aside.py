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

from bamboo.codemap.core.keys import AttributeKey, DefKey, Module, SiteKey, Span
from bamboo.codemap.core.models import FunctionTransactions
from bamboo.codemap.panda import view as PV
from bamboo.codemap.sql import keys as K
from bamboo.codemap.sql.statement import read_statement
from bamboo.querier import aims, aside, stayed, targetholds
from bamboo.querier import place as P
from bamboo.querier import ran as R
from bamboo.querier.laidrows import HistoryRow, RowsToken
from bamboo.querier.ownline import Said
from bamboo.querier.ownrecord import Wrote
from bamboo.querier.path import Path as Path_
from bamboo.querier.stayed import OwnRun
from bamboo.querier.stays import Beginning, Pass
from tests.codemap_roots import FIXTURE
from tests.test_querier_stayed import CALLERS, HISTORY, STATUS, TASKS, Pin, _through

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
        self.held = [SimpleNamespace(sites=site if isinstance(site, frozenset) else frozenset({site} if site else ()), row=row, record=SimpleNamespace(
            time=_at(second), machine=machine)) for site, second, machine, row in lines]  # fmt: skip

    def at(self, sites: Any) -> list[Any]:
        return [one for one in self.held if one.sites & set(sites)]

    def by_class(self, keys: Any) -> Any:
        return lambda one: (one.row, None)

    def for_ran(self, sites: Any, whose: Any) -> tuple[list[R.Placement], list[R.Unplaced]]:
        return ([R.Placement(next(iter(one.sites)), one.record.time, whose(one)[0]) for one in self.at(sites)],
                [R.Unplaced(one.record.time) for one in self.held
                 if not one.sites or len(one.sites) > 1 and one.sites & set(sites)])  # fmt: skip


def _asked(*lines: Any, rows: Sequence[tuple[float, str]] = (), coverage: Any = (SEARCHED,), n: int = -1,
           maker: Any = None) -> aside.ForRow:  # fmt: skip
    """*n*: the row that begins the stay, the last by default; each holds "x", and that one "done"."""
    laid = [HistoryRow("x", _at(second), RowsToken(1, "rows.json", "/"), host) for second, host in rows or [(0, "m1")]]
    laid[n] = replace(laid[n], value="done")
    begins = Beginning(laid[n], range(len(laid))[n], tuple(laid) if rows else (), ())
    found: Any = Lines(*lines)
    # of any print
    covered: Any = SimpleNamespace(get=lambda site, none: none if coverage is None else {"a.log": coverage})
    return aside.ForRow(found, (("one row", "holds"),), covered, begins, SKEW, maker)


def _telling(side: str, *sites: SiteKey) -> aims.Telling:
    holds: Any = None
    return aims.Telling({site: {"a": (FILE,)} for site in sites}, holds, (("tells", "assumed"),), side)


def _asides(telling: Sequence[aims.Telling] = (), aim: Any = None, backs: Any = None, recorded: Any = None) -> aside.Asides:
    """One excepted write; what its aim, its write-back and the recorder's call after it say."""
    got: Any = object.__new__(aside.Asides)
    got.excepted, got.backs = frozenset({WRITE}), {} if backs is None else {WRITE: SimpleNamespace(premises=backs)}
    found = aim or aims.Aim(WRITE, None, None, (BEFORE,), (REACHED,), (), (), tuple(telling))  # type: ignore[arg-type]
    got.aim_of = lambda site: found
    got.pin = SimpleNamespace(flow=SimpleNamespace(statement_of=lambda span: "S"), writes=SimpleNamespace(writes=[]))
    call = SimpleNamespace(statements=("S",), same_row=(), copied_by=None)
    got.recorders = SimpleNamespace(recordings=[] if recorded is None else [call], says_itself=lambda statement: None)
    got._first_line = lambda one, statement: recorded
    got._own_print = lambda site, asked: None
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
    assert _why(got.of(OVER, _asked(coverage=()), NEVER)) == (f"a.log: {R.NO_MACHINE}",)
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


@pytest.mark.parametrize("side", [R.BEFORE, R.LOCKED, R.AFTER])
def test_a_line_whose_class_does_not_tell_the_id_is_read_by_the_value_the_write_takes_its_row_by(
        monkeypatch: pytest.MonkeyPatch, side: str) -> None:  # fmt: skip
    site = BEFORE if side == R.BEFORE else TELLS
    tells = _telling(side, site)
    said: dict[str, Any] = {}

    def row_taken(record: Any, placed: Any, identity: Any, laid: Any, holds: Any, **rests: Any) -> Any:
        assert (identity, laid, holds) == ("the columns", "the values", tells.holds)
        assert rests == {"taken": (("by the bind", "holds"),), "narrowed": ("dropped",), "key_premises": (("one row", "holds"),)}
        return said["row"] and (said["row"], P.Tie(
            record, True, None, (), premises=("read past",), verdicts=(("read past", "holds"),)))

    monkeypatch.setattr(aside, "row_taken", row_taken)
    aim = aims.Aim(WRITE, None, None, (BEFORE,), (REACHED,), (), (), (tells,), (), (("by the bind", "holds"),))  # type: ignore[arg-type]

    def of(row: Optional[str], at: float = 50, print_: SiteKey = site, by_class: str = P.NOT_COVERED) -> aside.Answer:
        said["row"] = row
        asked = _asked((print_, at, "m1", by_class))
        held: Any = asked.lines
        held.identity, held.laid = "the columns", "the values"
        for one in held.held:
            one.placed, one.removed = (), ("dropped",)
        return _asides(aim=aim).of(OVER, asked, NEVER)

    past = of(R.OTHER_ROW)
    assert past.open == {} and ("read past", "holds") in past.rests and past.rests.count(("tells", "assumed")) == 1
    assert _why(of(R.THIS_ROW)) == ((R.CAME,) if side == R.BEFORE else (R.NOT_TELLING,))
    # neither: as the class left it; and what the class says stands
    assert _why(of(None)) == ((P.NOT_COVERED,) if side == R.BEFORE else (R.NOT_TELLING,))
    assert of(R.OTHER_ROW, by_class=P.NOT_LAID).open != {} != of(R.OTHER_ROW, by_class=R.THIS_ROW).open
    # a line of a print that does not tell of the write is not read so
    if side == R.BEFORE:
        assert _why(of(R.OTHER_ROW, print_=REACHED)) == (P.NOT_COVERED,)
    # a run that began before the stretch may write in it: its line too is read past
    begun = of(R.OTHER_ROW, at=-100)
    assert begun.open == {} and ("read past", "holds") in begun.rests
    if side != R.BEFORE:  # and one of this row's own, whose write was before it, is no line read past
        own = of(R.THIS_ROW, at=-100)
        assert own.open == {} and ("read past", "holds") not in own.rests
    # out of the time looked in, nothing rests on whose it is
    early = of(R.OTHER_ROW, at=-3600 - 86_500)
    assert early.open == {} and ("read past", "holds") not in early.rests


def test_a_run_that_reached_the_write_is_no_absence() -> None:
    got = _asides([_telling(R.AFTER, TELLS)])
    assert _why(got.of(OVER, _asked((REACHED, 50, "m1", R.THIS_ROW)), NEVER)) == (R.REACHED,)


RECORDED = (START, {"a": (FILE,)}, (("same row", "holds"),))


def _started(*starts: Any, rows: Sequence[tuple[float, str]], sure: bool = True,
             lines: Any = (), one_recorder: bool = True, **more: Any) -> aside.Answer:  # fmt: skip
    """The recorder's passes, each with its first line's second and host, and its last line's, half a second on by default."""
    got: Any = _asides(recorded=RECORDED)
    found: dict[str, tuple[Pass, ...]] = {}
    for at, host, *by in starts:
        past = _at(by[0]) if by and by[0] is not None else None if by else _at(at + 0.5)
        found[host] = (*found.get(host, ()), Pass("rec", _at(at), past, first=_at(at)))
    got.recorders.own_passes = lambda held, keys: (found, (*keys, ("its id", "holds"))) if sure else None
    got.recorders.one_recorder, got.recorders.premises = one_recorder, (("the history's rows", "assumed"),)
    answer: aside.Answer = got.of(OVER, _asked(*lines, rows=rows, **more), NEVER)
    return answer


def test_a_write_whose_next_step_is_the_recorder_is_away_where_each_of_its_passes_left_a_row() -> None:
    """retryChildTasks_JEDI: a run that left no row printed the recorder's first line all the same."""
    away = _started((0, "m1"), (50, "m1"), rows=[(0.1, "m1"), (50.1, "m1")])
    assert away.open == {} and set(away.rests) == {
        ("same row", "holds"), ("landed", "holds"), ("host-clocks-in-step", "assumed"), ("one row", "holds"),
        ("its id", "holds"), ("the history's rows", "assumed")}  # fmt: skip
    assert _started(rows=[]).open == {} == _started(rows=[(50, "m1")]).open
    # by number, by host, and each within the clocks' 5 s
    for starts, rows in ((((50, "m1"),), []), (((50, "m1"), (51, "m1")), [(50, "m1")]), (((50, "m1"),), [(50, "m2")]),
                         (((50, "m1"),), [(55.6, "m1")]), (((50, "m1"),), [(43.9, "m1")])):  # fmt: skip
        assert _why(_started(*starts, rows=rows)) == (aside.A_PASS_WITH_NO_ROW,)
    assert _started((50, "m1"), (51, "m1"), rows=[(46, "m1"), (55, "m1")]).open == {}
    assert _started((50, "m1"), (50, "m2"), rows=[(50, "m1"), (50, "m2")]).open == {}


def test_a_row_of_a_pass_that_took_long_does_not_stand_in_for_one_that_is_missing() -> None:
    """R2059: from its first line to its INSERT a pass may wait, so a row in the stretch may be of a pass begun before."""
    slow = (-60, "m1", 3)
    assert _why(_started(slow, (2, "m1"), rows=[(2.5, "m1")])) == (aside.A_PASS_WITH_NO_ROW,)
    assert _started(slow, (2, "m1"), rows=[(2.2, "m1"), (2.5, "m1")]).open == {}
    assert _why(_started((-60, "m1", None), (2, "m1"), rows=[(2.5, "m1")])) == (aside.A_PASS_WITH_NO_ROW,)
    # a row past the fetch is not read: its pass began after the time looked at, or stays without one
    assert _why(_started((99, "m1"), rows=[(101, "m1")])) == (aside.A_PASS_WITH_NO_ROW,)
    # only the passes that began in the stretch have to have one, the clocks' 5 s at both ends
    for second, open_ in ((-60, False), (-5.1, False), (-4.9, True), (104.9, True), (105.1, False)):
        assert bool(_started((second, "m1"), rows=[]).open) == open_


def test_the_recorders_passes_say_nothing_where_one_may_be_missing_or_another_puts_rows_there() -> None:
    whole = {"starts": ((50, "m1"),), "rows": [(50, "m1")]}
    assert _started(*whole["starts"], rows=whole["rows"]).open == {}  # type: ignore[arg-type]
    assert _why(_started((50, "m1"), rows=[(50, "m1")], sure=False)) == (aside.MAY_BE_ANOTHERS,)
    assert _why(_started((50, "m1"), rows=[(50, "m1")], one_recorder=False)) == (aside.NO_LINE_TELLS,)
    born = -3600
    for second, open_ in ((born - 86_500, False), (born - 86_300, True), (50, True), (104.9, True), (110, False)):
        loose = _started((50, "m1"), rows=[(50, "m1")], lines=[(None, second, "m1", R.THIS_ROW)])
        assert loose.open == ({WRITE: (aside.MAY_BE_ANOTHERS,)} if open_ else {})
    assert _why(_started(rows=[], coverage=None)) == (f"{R.NOT_ASKED}: a.log",)
    late = Cov(((_at(born - 86_000), _at(106)),))
    assert R.NOT_SEARCHED in _why(_started(rows=[], coverage=[late]))[0]


# --- by the row's birth -----------------------------------------------------------------------------------------------

BIRTH, STATE = K.ColumnKey(K.TableKey("t"), "born"), K.ColumnKey(K.TableKey("t"), "state")
FLUSH, CLOCKED = _site(20), _site(21)


def _attribute(name: str) -> AttributeKey:
    return AttributeKey(DefKey(M, "Row", 0), name)


def _write(site: SiteKey, kind: str = "insert", column: K.ColumnKey = BIRTH, clock: Optional[str] = "db", offset: Any = None,
           changed: bool = False, named: bool = True) -> Any:  # fmt: skip
    """*named*: whether the map gives the write's attribute, or its column alone."""
    return SimpleNamespace(site=site, statement="its text", kind=kind, columns=(column,), changed_set=changed,
                           attribute=_attribute(column.column) if named else None,
                           value=SimpleNamespace(clock=clock, offset=offset))  # fmt: skip


def _born(at: Optional[float], *writes: Any, since: float = 0, whole: bool = True, own: Any = None, lines: Any = (),
          told: Sequence[aims.Telling] = (), kept: Mapping[K.ColumnKey, str] = {BIRTH: "born"}, **more: Any
          ) -> aside.Answer:  # fmt: skip
    """The fetched row's birth column holds *at* seconds; *writes*: every one of the corpus, the excepted INSERT's by
    default; *own*: the runs that FLUSH's own lines show, *told* what tells of it; *kept*: the attribute that the class
    keeps in a column."""
    got: Any = _asides()

    def in_(column: K.ColumnKey) -> Optional[AttributeKey]:
        return _attribute(kept[column]) if column in kept else None

    got.pin.columns = SimpleNamespace(attribute_of=lambda column, written: in_(column) if written else "a read")
    every = list(writes) or [_write(WRITE)]
    got.pin.writes = SimpleNamespace(writes=every, writers_of=lambda attribute: SimpleNamespace(
        writes=[one for one in every if (one.attribute or in_(one.columns[0])) == attribute], statements_complete=whole,
        statements_assumed=(("typed", "assumed"),)))  # fmt: skip
    plain = got.aim_of
    got.aim_of = lambda site: plain(site) if site == WRITE else aims.Aim(  # type: ignore[arg-type]
        site, None, None, (), (), (), (), tuple(told))  # type: ignore[arg-type]
    got._own_print = lambda site, asked: None if own is None or site != FLUSH else ("the call", LINE, {"a": (FILE,)}, CALLED)
    got.recorders.own_runs = lambda call, lines, keys, _skew: (list(own), (*keys, ("the ties", "assumed")))
    asked = replace(_asked(*lines, **more), laid=lambda column: None if at is None or column != BIRTH else _at(at))
    answer: aside.Answer = got.of(replace(OVER, lo=_at(since)), asked, NEVER)
    return answer


def test_an_insert_is_away_where_the_row_there_is_older_than_the_stretch() -> None:
    """getTasksToRefine_JEDI makes the row with the database's time in it."""
    away = _born(-1)
    assert away.away == {WRITE: (("typed", "assumed"),)}
    # by a second or more, since the column keeps no part of one
    assert _born(-1, since=0.9).open == {} and _born(0, since=1).open == {}
    for at, since in ((-0.5, 0), (-0.5, 0.9), (0, 0), (0, 0.9), (5, 0), (None, 0)):
        assert _why(_born(at, since=since)) == (aside.NO_LINE_TELLS,)  # type: ignore[arg-type]
    # not by a column that holds another time, nor for a statement that makes no row
    for write in (_write(WRITE, clock=None), _write(WRITE, clock="local"), _write(WRITE, offset="a day"),
                  _write(WRITE, column=STATE), _write(WRITE, kind="update")):  # fmt: skip
        assert _why(_born(-1, write)) == (aside.NO_LINE_TELLS,)
    assert _born(-1, _write(WRITE, column=STATE), _write(WRITE)).open == {}
    assert _why(_born(-1, _write(WRITE), _write(WRITE, kind="update", column=STATE))) == (aside.NO_LINE_TELLS,)


def test_an_insert_that_names_its_columns_alone_is_read_by_the_attribute_the_class_keeps_there() -> None:
    """3.15.145: getTasksToRefine_JEDI writes its SQL out beside the class, and the map gives it columns alone."""
    made = _write(WRITE, named=False)
    assert _born(-1, made).away == {WRITE: (("typed", "assumed"),)}
    for at, since in ((-0.5, 0), (5, 0), (None, 0)):  # the row's own time is of the stretch, or not there
        assert _why(_born(at, made, since=since)) == (aside.NO_LINE_TELLS,)  # type: ignore[arg-type]
    assert _why(_born(-1, made, kept={})) == (aside.NO_LINE_TELLS,)  # no class keeps an attribute in it, or two do
    both = SimpleNamespace(**{**vars(made), "columns": (BIRTH, STATE)})
    assert _why(_born(-1, both, kept={BIRTH: "born", STATE: "state"})) == (aside.NO_LINE_TELLS,)
    # kept under another name, whose writers are not all told by the map (R2244)
    assert _why(_born(-1, made, kept={BIRTH: "madeAt"})) == (aside.NO_LINE_TELLS,)
    # another statement may have set it in the stretch, whether the map names the attribute there or its column alone
    for named in (True, False):
        assert _why(_born(-1, made, _write(CLOCKED, kind="update", named=named))) == (aside.NO_LINE_TELLS,)
    assert _why(_born(-1, made, whole=False)) == (aside.NO_LINE_TELLS,)


def test_a_column_that_another_statement_may_have_given_an_older_time_says_nothing_of_the_birth() -> None:
    made, flush = _write(WRITE), _write(FLUSH, kind="update", clock=None, changed=True)
    assert _why(_born(-1, made, whole=False)) == (aside.NO_LINE_TELLS,)
    assert _why(_born(-1, made, _write(CLOCKED, kind="update"))) == (aside.NO_LINE_TELLS,)  # one that sets it always
    assert _why(_born(-1, made, flush, own=[], coverage=None)) == (aside.NO_LINE_TELLS,)  # with no line of it asked for
    assert _born(-1, made, _write(CLOCKED)).open == {}  # another INSERT gives its own time as well
    store = SimpleNamespace(**{**vars(_write(CLOCKED, kind="assign")), "statement": None})  # what an object is given is flushed by a statement
    assert _born(-1, made, store).open == {}
    # one that sets what an object changed: by its own lines, or by a line of its that is not there
    assert _why(_born(-1, made, flush)) == (aside.NO_LINE_TELLS,)
    plain = replace(_run(20), said=Said(SAYS, True, True, "x", ((STATE, T0),)))
    older = replace(_run(20), said=Said(SAYS, True, True, "x", ((STATE, T0), (BIRTH, T0))))
    other = replace(older, said=replace(older.said, row=False))  # type: ignore[type-var]
    away = _born(-1, made, flush, own=[plain, other])
    assert away.open == {} and set(away.rests) >= {("typed", "assumed"), *CALLED, ("landed", "holds"), ("the ties", "assumed")}
    for run in (older, replace(older, said=replace(older.said, row=None)), replace(older, said=None)):  # type: ignore[type-var]
        assert _why(_born(-1, made, flush, own=[plain, run])) == (aside.NO_LINE_TELLS,)
    tells = [_telling(R.AFTER, TELLS)]
    assert _born(-1, made, flush, told=tells).open == {}
    assert _why(_born(-1, made, flush, told=tells, lines=[(TELLS, 9, "m1", R.THIS_ROW)])) == (aside.NO_LINE_TELLS,)


# --- by its own lines -------------------------------------------------------------------------------------------------

LINE = SiteKey(Span(M, 9, 0, 9, 1), "call")
SAYS = read_statement(K.StatementKey(LINE, K.digest("s")), "UPDATE t SET a=:a WHERE id=:id", (), lambda column: None)
CALLED = (("the mark", "assumed"),)
#: the row before the stay's at 0 s, the stay's own at 50 s, made by the pass whose line stands at 49 s
ROWS = [(0, "m1"), (50, "m1")]
MAKER = (Pass("def", _at(49), _at(51), places=(("a.log", 49), ("a.log", 51)), by_place=("a.log", 51)),
         (("made", "assumed"),))  # fmt: skip


def _run(at: float, value: Optional[str] = "done", by: Optional[float] = None, *, called: bool = False,
         rows: Optional[int] = 1, row: Optional[bool] = True, sets: Optional[bool] = True, **more: Any) -> OwnRun:  # fmt: skip
    """A run whose own line stands at *at* seconds; seen past its call half a second on, or at *by*."""
    past = _at(at + 0.5 if by is None else by)
    return OwnRun(**{"said": Said(SAYS, row, sets, value), "at": _at(at), "place": ("a.log", int(at)), "by": past,
                     "called": called, "rows": rows, "host": "m1", **more})  # type: ignore[arg-type]  # fmt: skip


def _by_lines(*runs: OwnRun, maker: Any = MAKER, rows: Any = ROWS, others: Any = None, lines: Any = (),
              never: Mapping[SiteKey, Any] = NEVER, **more: Any) -> aside.Answer:  # fmt: skip
    got: Any = _asides()
    got._own_print = lambda site, asked: ("the call", LINE, {"a": (FILE,)}, (("the id", "holds"),)) if site == WRITE else None
    got.recorders.own_runs = lambda call, lines, keys, _skew: (list(runs), (*keys, ("the ties", "assumed")))
    if others is not None:  # a second excepted write, and what its line says over each stretch it is asked about
        got.excepted = frozenset({WRITE, BEFORE})
        plain = got.no_line
        got.no_line = lambda site, stretch, row: others(stretch) if site == BEFORE else plain(site, stretch, row)
    answer: aside.Answer = got.of(OVER, _asked(*lines, rows=rows, maker=maker, **more), never)
    return answer


MADE_IT = _run(49, called=True)


def test_a_write_whose_every_run_prints_its_value_is_away_where_none_can_have_begun_the_stay() -> None:
    """updateTask_JEDI: its line stands before it holds the row, so every one since a day before the row counts."""
    away = _by_lines(MADE_IT)
    assert away.open == {} and set(away.rests) == {("the id", "holds"), ("landed", "holds"), ("host-clocks-in-step", "assumed"),
                                                   ("one row", "holds"), ("the ties", "assumed")}  # fmt: skip
    assert _by_lines().open == {}
    # another row's, no status, and one that is seen past its write before the row before the stay's
    harmless = [_run(20, row=False), _run(20, value=None, sets=False), _run(-9, by=-6)]
    assert _by_lines(*harmless, MADE_IT).open == {}
    # what a line does not say may be the value
    for run in (replace(MADE_IT, said=None), _run(20, row=None), _run(20, value=None, sets=None), _run(20, value=None)):
        assert _why(_by_lines(run)) == (aside.UNREAD_LINE,)
    assert _by_lines(_run(20, value=None, row=False)).open == {}
    # and what no ask searched since then, says nothing; nor where a line may stand at any print
    late = Cov(((_at(-3600 - 86_000), _at(106)),))
    assert R.NOT_SEARCHED in _why(_by_lines(MADE_IT, coverage=[late]))[0]
    for second, open_ in ((-3600 - 86_500, False), (-3600 - 86_300, True), (104.9, True), (105.1, False)):
        assert _by_lines(MADE_IT, lines=[(None, second, "m1", R.THIS_ROW)]).open == (
            {WRITE: (R.UNPLACED_IN_SPAN,)} if open_ else {})  # fmt: skip


@pytest.mark.parametrize(("run", "why"), [
    (_run(20), aside.MAY_HAVE_BEGUN), (_run(-9, by=-4.9), aside.MAY_HAVE_BEGUN), (_run(-9, by=20), aside.MAY_HAVE_BEGUN),
    (replace(_run(-9), by=None), aside.MAY_HAVE_BEGUN),  # not seen past its write
    (_run(54.9, place=("b.log", 54)), aside.MAY_HAVE_BEGUN),  # the clocks may differ by so much
    (_run(20, called=True), None),  # it left a row where it stood, and there is none
    (_run(49, called=True, place=("a.log", 48)), aside.WENT_AND_CAME), (_run(70, called=True), aside.WENT_AND_CAME),
    (_run(20, value="other"), None), (_run(70, value="other"), None),  # with V not written again it is not the row's
])  # fmt: skip
def test_a_run_that_was_to_write_the_value_is_the_maker_too_early_or_leaves_the_question_open(
        run: OwnRun, why: Optional[str]) -> None:  # fmt: skip
    got = _by_lines(MADE_IT, run)
    assert got.open == ({} if why is None else {WRITE: (why,)})


@pytest.mark.parametrize(("run", "past"), [
    # the maker's line past the call stands at 51 s, at offset 51 of a.log on m1; a stamp in one file says nothing
    (_run(50.9, place=("a.log", 53)), True), (_run(53, place=("a.log", 53)), True),
    (_run(53, place=("a.log", 50)), False),
    # in another file of the machine by the stamps, whatever the offset: past where they lie more than 10 s apart
    (_run(54.9, place=("b.log", 99)), False), (_run(54.9, place=("b.log", 1)), False),
    # another machine's file of the same name
    (replace(_run(53, place=("a.log", 53)), host="m2"), False),
    (replace(_run(56, place=("a.log", 1)), host="m2"), True),
])  # fmt: skip
def test_a_run_whose_line_stands_past_the_makers_wrote_after_the_row(run: OwnRun, past: bool) -> None:
    """3.15.145: pending written over pending 61 ms after the row, in the same file."""
    got = _by_lines(MADE_IT, run)
    assert got.open == ({} if past else {WRITE: (aside.MAY_HAVE_BEGUN,)})


def test_a_run_past_the_makers_is_one_only_where_the_maker_is_known_and_seen_past_its_call() -> None:
    late = _run(53, place=("a.log", 53))
    assert _by_lines(late, maker=None).open == {WRITE: (aside.MAY_HAVE_BEGUN,)}
    by, rests = MAKER
    unseen = (replace(by, by=None, by_place=None), rests)
    assert _by_lines(MADE_IT, late, maker=unseen).open == {WRITE: (aside.MAY_HAVE_BEGUN,)}
    # with the value written over itself, a run of another value after the row opens it as before
    assert _by_lines(MADE_IT, late, replace(_run(60, "other"), rows=None)).open == {WRITE: (aside.ANOTHER_VALUE,)}


def test_a_run_shown_to_have_called_the_recorder_is_the_rows_maker_only_where_that_is_known() -> None:
    assert _why(_by_lines(MADE_IT, maker=None)) == (aside.WENT_AND_CAME,)
    assert _by_lines(replace(MADE_IT, at=_at(44.9)), maker=None).open == {}


def test_a_run_before_the_first_row_of_the_history_counts_where_the_row_was_there_when_it_wrote() -> None:
    first = [(50, "m1")]
    assert _why(_by_lines(MADE_IT, _run(-3604), rows=first)) == (aside.MAY_HAVE_BEGUN,)
    assert _why(_by_lines(MADE_IT, _run(-9000, by=-3604), rows=first)) == (aside.MAY_HAVE_BEGUN,)
    assert _by_lines(MADE_IT, _run(-3606), rows=first).open == {}  # it was past its write before the row was there


def test_a_value_written_over_itself_asks_for_every_other_value_from_the_stays_row_on() -> None:
    """V may have gone and come back by it; the other excepted writes are asked about again, of any value."""
    again = _run(70)
    assert _by_lines(MADE_IT, again).open == {} and ("the ties", "assumed") in _by_lines(MADE_IT, again).rests
    assert _by_lines(MADE_IT, again, _run(60, value=None, sets=False)).open == {}
    # its own runs of another value: away where one is seen to have changed no row, and not for want of a line
    for other, there in ((_run(60, "other"), True), (_run(60, "other", rows=0), False), (_run(46, "other"), True),
                         (_run(44, "other"), False), (replace(_run(60, "other"), rows=None), True),
                         (replace(_run(60, "other"), rows=None, by=None), True),
                         (replace(_run(20, "other"), rows=None, by=None), True)):  # fmt: skip
        assert _by_lines(MADE_IT, again, other).open == ({WRITE: (aside.ANOTHER_VALUE,)} if there else {})
    # the others: over the time from the row on, which its maker held
    seen: list[Any] = []

    def line(stretch: aside.Stretch) -> Any:
        seen.append((stretch.lo, stretch.hi, stretch.free))
        return (("a line" if len(seen) == 1 else "another", "holds"),) if len(seen) < 3 else aside.Open(("a run",))

    got = _by_lines(MADE_IT, again, others=line)
    assert got.open == {} and set(got.away) == {WRITE, BEFORE}
    assert got.away[BEFORE] == (("a line", "holds"), ("another", "holds"))
    assert seen == [(_at(0), _at(100), FREE), (_at(49), _at(100), MAKER[1])]  # since its line: the maker too may write again
    assert _by_lines(MADE_IT, again, others=line).open == {BEFORE: ("a run",)}
    left = _by_lines(MADE_IT, again, others=lambda stretch: (("a line", "holds"),) if stretch.lo == _at(0) else aside.Open(("a run",)))
    assert left.open == {BEFORE: ("a run",)} and set(left.away) == {WRITE}
    # that it can write no such value says nothing of another
    seen.clear()
    never = {BEFORE: (("its value", "holds"),)}
    assert _by_lines(MADE_IT, again, others=lambda stretch: aside.Open(("a run",)), never=never).open == {BEFORE: ("a run",)}
    assert _by_lines(MADE_IT, others=line, never=never).open == {} and seen == []
    seen.clear()
    _by_lines(MADE_IT, others=line)
    assert len(seen) == 1  # not where V is not written again
    seen.clear()
    assert _by_lines(MADE_IT, again, others=line, maker=(MAKER[0], ())).open == {} and [free for *_, free in seen] == [FREE, ()]


@pytest.mark.parametrize(("other", "there"), [
    (_run(60, "other"), True), (_run(60, "other", rows=0), False), (_run(44, "other"), False)])  # fmt: skip
def test_one_write_of_another_value_stays_open_where_another_write_wrote_the_value_after(other: OwnRun, there: bool) -> None:
    """Each is a write whose own lines are read: that of the one says nothing of the value the other found there."""
    def of(*runs: OwnRun) -> aside.Answer:
        got: Any = _asides()
        got.excepted = frozenset({WRITE, BEFORE})
        got._own_print = lambda site, asked: (site, LINE, {"a": (FILE,)}, (("the id", "holds"),))
        own = {WRITE: [MADE_IT, *runs], BEFORE: [other]}
        got.recorders.own_runs = lambda site, lines, keys, _skew: (own[site], (*keys, ("the ties", "assumed")))
        answer: aside.Answer = got.of(OVER, _asked(rows=ROWS, maker=MAKER), NEVER)
        return answer

    assert of(_run(70)).open == ({BEFORE: (aside.ANOTHER_VALUE,)} if there else {})
    alone = of()
    assert alone.open == {} and ("the ties", "assumed") in alone.away[BEFORE]  # with V not written again it is not the row's


def test_a_second_row_of_the_value_says_that_it_was_written_again() -> None:
    """The write that left it is one the history has, so no excepted write's lines say so."""
    def of(run: Optional[OwnRun], *later: str, never: bool = False, maker: Any = MAKER) -> aside.Answer:
        got: Any = _asides()
        got._own_print = lambda site, asked: ("the call", LINE, {"a": (FILE,)}, (("the id", "holds"),))
        got.recorders.own_runs = lambda call, lines, keys, _skew: ([] if run is None else [run], keys)
        asked = _asked(rows=ROWS, maker=maker)
        one = asked.begins.row
        rows = (*asked.begins.rows, *(replace(one, value=value, time=_at(70 + n)) for n, value in enumerate(later)))
        known = {WRITE: (("its value", "holds"),)} if never else NEVER
        answer: aside.Answer = got.of(OVER, replace(asked, begins=replace(asked.begins, rows=rows)), known)
        return answer

    other = _run(60, "other")
    for never in (False, True):
        assert of(other, "done", never=never).open == {WRITE: (aside.ANOTHER_VALUE,)}
        assert of(other, never=never).open == {} == of(_run(60, "other", rows=0), "done", never=never).open
        assert of(None, "done", never=never).open == {} == of(_run(44, "other"), "done", never=never).open
        # the same where the run that made the stay's row is not known
        assert of(other, "done", never=never, maker=None).open == {WRITE: (aside.ANOTHER_VALUE,)}
        assert of(None, "done", never=never, maker=None).open == {}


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
          files: bool = True, named: bool = True, raised: Optional[set[str]] = None,
          **parts: Any) -> dict[str, bool]:  # fmt: skip
    """Per calling def whose call may record one statement, whether that statement's next step is the recorder's call.
    *raised*: takes the defs for which that rests on it that a statement that raised did nothing."""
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
                if raised is not None and set(aims.RAISED) <= set(said[2]):
                    raised.add(one.target.def_.qualname.split(".")[-1])
    return found


def test_the_next_step_of_a_write_is_the_recorders_call_where_no_way_stands_without_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    # of a table that the premise does not speak of, a write that may stand though it raised is not read (R2307)
    assert not any(_next(tmp_path / "h", monkeypatch).values())
    monkeypatch.setattr(aims, "RAISED_TABLES", {TASKS.name})
    raised: set[str] = set()
    got = _next(tmp_path / "a", monkeypatch, raised=raised)
    assert got["straight"] and got["swallows"]  # what the call raises, it had printed its first line before
    # where the write itself raised, its def's caller or a handler may go on (3.15.147): said where it is rested on
    assert {"straight", "swallows"} <= raised
    # something else may raise before it, or end the write
    assert not got["between"] and not got["counted"] and not got["nested"]
    assert not got["other"]  # the row it hands over is not the one it wrote
    # where the count says that a row was changed, and what is raised is rolled back
    line = next(number for number, text in enumerate(Pin(tmp_path / "d", RECORDER, CALLERS + "\n" + MORE).lines, 1)
                if "self.conn.rollback()" in text)  # fmt: skip
    ends = FunctionTransactions(owner="pkg/m.py::Proxy.tested", rollbacks=[line], through=[])
    rolled: set[str] = set()
    assert not got["tested"] and _next(tmp_path / "e", monkeypatch, through=[ends], raised=rolled)["tested"]
    assert "tested" not in raised | rolled and rolled == raised
    # a commit of the def's own, wherever it stands, is an end that both are asked with
    asked: list[Any] = []
    may = Path_.may_stand_raised

    def told(self: Any, *args: Any) -> bool:
        asked.append(args)
        return may(self, *args)

    monkeypatch.setattr(Path_, "may_stand_raised", told)
    _next(tmp_path / "g", monkeypatch, through=[ends.model_copy(update={"commits": [line - 2]})])
    assert {(tuple(one.line for one in commits), tuple(one.line for one in rollbacks)) for _, commits, rollbacks in asked
            if rollbacks} == {((line - 2,), (line,))}  # fmt: skip
    # by the lines of the recorder it calls, and no other's
    assert not any(_next(tmp_path / "f", monkeypatch, record=TWO).values())
    # nor where it is not known which calls of its def may end the transaction
    assert not _next(tmp_path / "c", monkeypatch, through=[_through("straight", 1, leaves=True)])["straight"]
    # nothing where no line of the recorder's is known to name the row, or to land
    for more in ({"files": False}, {"named": False}):
        assert not any(_next(tmp_path / str(more), monkeypatch, **more).values())  # type: ignore[arg-type]
    # nor where the INSERT is put aside to run later
    assert not any(_next(tmp_path / "b", monkeypatch, aside="COPY").values())


KEY = K.ColumnKey(TASKS, "id")


def test_an_own_line_names_the_row_where_every_text_of_the_run_asks_for_it_by_its_id(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """What a line that is not there says rests on this: that a run on the row would have printed the row's id."""
    made = Pin(tmp_path)
    views: Any = made.views()
    monkeypatch.setattr(PV, "write_backs_of", lambda fragment: {})
    monkeypatch.setattr(type(views), "excepted", lambda self, history: frozenset())
    landed: Any = {"files": {"a": (FILE,)}}
    monkeypatch.setattr(aside, "landing_of", lambda pin, site: (landed["files"], (("landing", "holds"),)) if landed["files"] else None)
    before, past = (next(one.site for one in made.built if one.site.span.line == made.line(word)) for word in ('"S1"', '"S2"'))
    run = made.runs["STRAIGHT"][0].site
    asked = replace(_asked(), lines=SimpleNamespace(identity=(KEY,)))  # type: ignore[arg-type]
    recorders = stayed.Recorders(views, STATUS, HISTORY)
    got = aside.Asides(views, STATUS, recorders, lambda site: aims.NoAim(site, "x"))
    whole = PV.RowsAsked(TASKS, ((KEY, ":id"),), True, True, (("filled", "assumed"),))

    def told(rows: Any = whole, *prints: SiteKey) -> Any:
        views.asked_rows = SimpleNamespace(of=lambda site: rows if site == run else None)
        views.bind_prints = SimpleNamespace(of=lambda site: [SimpleNamespace(print=one) for one in prints or (before,)])
        return got._own_print(run, asked)

    call, print_, files, rests = told()
    assert call.target.def_.qualname.endswith("straight") and print_ == before and files == {"a": (FILE,)}
    assert rests == (("filled", "assumed"), ("landing", "holds"), *aims.NO_OTHER_PROCESS, *aims.EVERY_LINE)
    other = K.ColumnKey(TASKS, "name")
    for rows in (replace(whole, why="a computed key"), replace(whole, unique=None), replace(whole, unique=False),
                 replace(whole, columns=()), replace(whole, columns=((other, ":id"),))):  # fmt: skip
        assert told(rows) is None
    assert told(replace(whole, columns=((KEY, ":id"), (other, ":n")))) is not None
    # by a print that every run passes before the write, and whose files are known
    assert told(whole, past) is None and told(whole, past, before)[1] == before
    landed["files"] = None
    assert told() is None
    # nor for a write whose def calls no recorder for it
    landed["files"] = {"a": (FILE,)}
    recorders.recordings = []
    assert told() is None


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
    assert set(got.backs) == {WRITE} and got.excepted == {WRITE}


# --- the prints looked for (3.15.143) ---------------------------------------------------------------------------------

ROW_ID, SECOND_ID = K.ColumnKey(K.TableKey("t"), "id"), K.ColumnKey(K.TableKey("t"), "part")


def _looked(monkeypatch: pytest.MonkeyPatch, tells: Mapping[SiteKey, Sequence[SiteKey]], shows: Mapping[SiteKey, SiteKey],
            rows: Any = None, backs: Any = None, none: Sequence[SiteKey] = ()) -> Any:  # fmt: skip
    """The excepted writes are the keys of *tells*, each with the prints that tell of it; *shows*: the print of a write's
    own binds; *rows*: what each asks its rows by, its id under ":id" by default; *none*: the prints that name no row."""
    got = _asides(backs=backs)
    pin: Any = got.pin
    got.excepted = frozenset(tells)
    got.aim_of = lambda site: aims.NoAim(site, aims.ELSEWHERE) if not tells[site] else aims.Aim(  # type: ignore[arg-type]
        site, None, None, (), (), (), (), (_telling(R.BEFORE, *tells[site]),))  # type: ignore[arg-type]
    whole = PV.RowsAsked(K.TableKey("t"), ((ROW_ID, ":id"),), True, True)
    pin.asked_rows = SimpleNamespace(of=lambda site: (rows or {}).get(site, whole))
    pin.bind_prints = SimpleNamespace(of=lambda site: [SimpleNamespace(print=shows[site])] if site in shows else [])
    pin.logs = SimpleNamespace(records=SimpleNamespace(get=lambda site, other: site))
    monkeypatch.setattr(aside, "names_the_row", lambda prints, holds, column: prints not in none)
    return got


def test_the_prints_that_tell_of_an_excepted_write_are_looked_for_and_its_binds_only_where_none_does(
        monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """Many defs print the id under ":jediTaskID", so it is asked for only for updateTask_JEDI, ":cr_jediTaskID"."""
    got = _looked(monkeypatch, {WRITE: [TELLS], FLUSH: [], START: [REACHED]}, {WRITE: BEFORE, FLUSH: LINE})
    wanted = got.looked_for({ROW_ID})
    assert set(wanted.holds) == {TELLS, REACHED} and wanted.binds == {LINE: (":id",)} and wanted.needed
    # a print of its own binds tells of it too, and names the row by them alone
    own = _looked(monkeypatch, {WRITE: [BEFORE]}, {WRITE: BEFORE}, none=[BEFORE]).looked_for({ROW_ID})
    assert (own.holds, own.binds) == ({}, {BEFORE: (":id",)})
    # nor is one asked for that puts back what it read; one print may tell of two, or show the binds of two
    back = _looked(monkeypatch, {WRITE: [REACHED], FLUSH: [TELLS]}, {WRITE: LINE}, backs=()).looked_for({ROW_ID})
    assert back == targetholds.Wanted({TELLS: (None,)}, {})  # type: ignore[dict-item]
    of_two = _looked(monkeypatch, {WRITE: [TELLS], FLUSH: [TELLS]}, {})
    plain = of_two.aim_of
    of_two.aim_of = lambda site: replace(plain(site), telling=(
        replace(plain(site).telling[0], holds=f"of {site.span.line}"),))  # fmt: skip
    assert of_two.looked_for({ROW_ID}).holds == {TELLS: ("of 1", "of 20")}
    named = PV.RowsAsked(K.TableKey("t"), ((ROW_ID, ":key"),), True, True)
    two = _looked(monkeypatch, {WRITE: [], FLUSH: []}, {WRITE: LINE, FLUSH: LINE}, {FLUSH: named}).looked_for({ROW_ID})
    assert two.binds == {LINE: (":id", ":key")}
    got.excepted = None
    assert got.looked_for({ROW_ID}) == targetholds.Wanted({}, {})


@pytest.mark.parametrize(("rows", "identity", "binds"), [
    ({"why": "a computed key"}, [ROW_ID], None), ({"unique": None}, [ROW_ID], None), ({"unique": False}, [ROW_ID], None),
    ({}, [ROW_ID, SECOND_ID], None), ({}, [SECOND_ID], None),
    ({"columns": ((ROW_ID, ":id"), (SECOND_ID, ":p"))}, [ROW_ID, SECOND_ID], (":id", ":p")),
    ({"columns": ((ROW_ID, ":id"), (SECOND_ID, ":p"))}, [ROW_ID], (":id",))])  # fmt: skip
def test_binds_are_looked_for_where_every_text_asks_the_row_by_its_id(
        monkeypatch: pytest.MonkeyPatch, rows: Any, identity: Any, binds: Any) -> None:  # fmt: skip
    whole = PV.RowsAsked(K.TableKey("t"), ((ROW_ID, ":id"),), True, True)
    got = _looked(monkeypatch, {WRITE: []}, {WRITE: LINE}, {WRITE: replace(whole, **rows)}).looked_for(identity)
    assert got.binds == ({} if binds is None else {LINE: binds})


# --- what the write's def says itself (3.15.149, B1) ------------------------------------------------------------------


def _wrote(at: float, new: Optional[str] = "done", old: Optional[str] = "x", rows: Optional[str] = "1", host: str = "m1",
           file: str = "a.log") -> Wrote:  # fmt: skip
    return Wrote(_at(at), (file, int(at)), host, rows, old, new)


OWN_MAKER = (replace(MAKER[0], after_place=("a.log", 49)), MAKER[1])


def _by_def(monkeypatch: pytest.MonkeyPatch, *runs: Wrote, maker: Any = OWN_MAKER, rows: Any = ROWS, landing: Any = True,
            raised: Any = (("raised", "assumed"),), others: Any = None, lines: Any = (), **more: Any) -> aside.Answer:  # fmt: skip
    """One excepted write whose def says by its line what each run changed; *runs* are what the lines show."""
    got: Any = _asides()
    own = SimpleNamespace(says=LINE, one=SimpleNamespace(target=SimpleNamespace(def_="def")), rests=(("on", None),))
    got.recorders.says_itself = {"S": own}.get
    got.recorders.writes_at = lambda statement: []
    got.pin.ends_of, got.pin.may_end_of = lambda def_: (["C"], ["R"]), lambda def_: ["E"]
    monkeypatch.setattr(aside, "landing_of", lambda pin, site: ({"a": (FILE,)}, (("landing", "holds"),)) if landing else None)
    monkeypatch.setattr(aside, "if_raised", lambda pin, statement, writes, ends, rollbacks: raised if (
        ends, rollbacks) == (("C", "E"), ["R"]) else None)  # fmt: skip
    monkeypatch.setattr(aside.OwnRecords, "writes", lambda self, own, held, keys: (list(runs), [("tied", "assumed")]))
    if others is not None:
        got.excepted = frozenset({WRITE, BEFORE})
        plain = got.no_line
        got.no_line = lambda site, stretch, row: others(stretch) if site == BEFORE else plain(site, stretch, row)
    answer: aside.Answer = got.of(OVER, _asked(*lines, rows=rows, maker=maker, **more), NEVER)
    return answer


MAKERS = _wrote(49)


def test_a_def_that_says_what_it_changed_shows_its_other_runs_away(monkeypatch: pytest.MonkeyPatch) -> None:
    away = _by_def(monkeypatch, MAKERS)
    assert away.open == {} and set(away.rests) == {
        ("landing", "holds"), ("landed", "holds"), ("host-clocks-in-step", "assumed"), ("raised", "assumed"), ("tied", "assumed"),
        ("made", "assumed"), ("on", None), *aims.NO_OTHER_PROCESS, *aims.EVERY_LINE, (aside.ONE_RUN, "assumed")}  # fmt: skip
    for more in ({"maker": None}, {"landing": False}, {"raised": None}):
        assert _why(_by_def(monkeypatch, MAKERS, **more)) == (aside.NO_LINE_TELLS,)  # type: ignore[arg-type]
    # what no ask searched from the row before the stay's on, and a line that may stand at any print
    late = Cov(((_at(10), _at(106)),))
    assert R.NOT_SEARCHED in _why(_by_def(monkeypatch, MAKERS, coverage=[late]))[0]
    for second, open_ in ((-5.1, False), (-4.9, True), (104.9, True), (105.1, False)):
        assert _by_def(monkeypatch, MAKERS, lines=[(None, second, "m1", R.THIS_ROW)]).open == (
            {WRITE: (R.UNPLACED_IN_SPAN,)} if open_ else {})  # fmt: skip


@pytest.mark.parametrize(("run", "why"), [
    (_wrote(20, old="done"), aside.MAY_HAVE_BEGUN), (_wrote(-4.9, old="None"), aside.MAY_HAVE_BEGUN),
    (_wrote(-5.1, old="done"), None),  # surely before the row before the stay's
    (_wrote(20), None),  # it left a row where it stood, and there is none
    (_wrote(70), aside.WENT_AND_CAME), (_wrote(70, old="done"), None),  # V over V, after it
    # one that wrote V and came to the call, not surely before the maker's line nor surely after its end
    (_wrote(48), None), (_wrote(50), aside.WENT_AND_CAME), (_wrote(48, host="m2"), aside.WENT_AND_CAME),
    (_wrote(55, host="m2"), aside.WENT_AND_CAME), (_wrote(38.9, host="m2"), None), (_wrote(39.1, host="m2"), aside.WENT_AND_CAME),
    (_wrote(50, old="done"), aside.MAY_HAVE_BEGUN), (_wrote(52, old="done"), None),  # by the places in one file
    (_wrote(60.9, old="done", file="b.log"), aside.MAY_HAVE_BEGUN), (_wrote(61.1, old="done", file="b.log"), None),
    (_wrote(60.9, old="done", host="m2"), aside.MAY_HAVE_BEGUN), (_wrote(61.1, old="done", host="m2"), None),
    (_wrote(49, old="done", host="m2"), aside.MAY_HAVE_BEGUN),  # another machine's line at the maker's place
    (_wrote(20, rows="0", old="done"), None), (_wrote(20, rows=None), aside.UNREAD_LINE),
    (_wrote(20, rows="2", old="done"), aside.MAY_HAVE_BEGUN),
    (_wrote(20, old=None), aside.UNREAD_LINE), (_wrote(20, new=None), aside.UNREAD_LINE), (_wrote(-6, new=None), None),
    (_wrote(70, "other", "other"), None), (_wrote(70, "other"), None),  # with V not written again it is not the row's
])  # fmt: skip
def test_each_other_run_the_def_says_of_is_away_or_leaves_the_question_open(
        monkeypatch: pytest.MonkeyPatch, run: Wrote, why: Optional[str]) -> None:  # fmt: skip
    assert _by_def(monkeypatch, MAKERS, run).open == ({} if why is None else {WRITE: (why,)})


def test_the_first_row_of_the_history_has_no_row_before_it(monkeypatch: pytest.MonkeyPatch) -> None:
    first = [(50, "m1")]
    for second, why in ((-3600, aside.MAY_HAVE_BEGUN), (-3600 - 86_400, aside.MAY_HAVE_BEGUN), (-3606 - 86_400, None)):
        got = _by_def(monkeypatch, MAKERS, _wrote(second, old="done"), rows=first)
        assert got.open == ({} if why is None else {WRITE: (why,)})


def test_the_value_written_over_itself_asks_for_the_others_by_the_defs_line_too(monkeypatch: pytest.MonkeyPatch) -> None:
    again = _wrote(70, old="done")
    for other, there in ((_wrote(60, "other", "other"), True), (_wrote(60, "other"), False), (_wrote(48, "other", "other"), False),
                         (_wrote(44, "other", "other", file="b.log"), True), (_wrote(38.9, "other", "other", file="b.log"), False),
                         (_wrote(60, "other", "None"), True), (_wrote(50, "other", "other"), True),
                         (_wrote(48, "other", "other", host="m2"), True),
                         (_wrote(39.5, "other", "other", file="b.log"), True)):  # fmt: skip
        for runs in ((again, other), (again, _wrote(20), other), (other, again)):
            assert _by_def(monkeypatch, MAKERS, *runs).open == ({WRITE: (aside.ANOTHER_VALUE,)} if there else {})
    seen: list[Any] = []

    def line(stretch: aside.Stretch) -> Any:
        seen.append(stretch.lo)
        return (("a line", "holds"),)

    assert _by_def(monkeypatch, MAKERS, again, others=line).open == {} and seen == [_at(0), _at(49)]
    # one before the maker's did not write it again
    assert _by_def(monkeypatch, MAKERS, _wrote(20), _wrote(60, "other", "other")).open == {}
    # and another write's again asks for its runs of another value
    def beside(run: Wrote) -> Any:
        return _by_def(monkeypatch, MAKERS, run, others=lambda stretch: aside.Again((("a line", "holds"),))).open

    assert beside(_wrote(60, "other", "other")) == {WRITE: (aside.ANOTHER_VALUE,)} and beside(_wrote(60, "other")) == {}


# --- the binds of a text that is not read whole (3.15.149, B2) --------------------------------------------------------


def test_the_binds_a_statement_takes_its_row_by_are_looked_for_whatever_else_its_text_asks(
        monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """updateJob's SET is put together at run time, so its rows are not read whole; its WHERE has PandaID=:PandaID."""
    unread = PV.RowsAsked(None, (), False, None, why="a computed text")
    got = _looked(monkeypatch, {WRITE: [BEFORE]}, {WRITE: BEFORE}, {WRITE: unread}, none=[BEFORE])
    plain = got.aim_of
    assert got.looked_for({ROW_ID}).binds == {}
    got.aim_of = lambda site: replace(plain(site), binds=(":id", ":key"))
    assert got.looked_for({ROW_ID}).binds == {BEFORE: (":id", ":key")}
    assert got.looked_for({ROW_ID, SECOND_ID}).binds == {}  # one bind does not name a row of two columns
    # what each text asks is taken first, and nothing is where another print names the row
    whole = PV.RowsAsked(K.TableKey("t"), ((ROW_ID, ":own"),), True, True)
    got.pin.asked_rows = SimpleNamespace(of=lambda site: whole)
    assert got.looked_for({ROW_ID}).binds == {BEFORE: (":own",)}


# --- the table the fetched row stood in (3.15.149, B3 and B4) ---------------------------------------------------------

LIVE, OTHER_TABLE, KEYS = K.TableKey("live"), K.TableKey("other"), (("one row", "holds"),)


def _by_table(tables: Sequence[Optional[K.TableKey]], *, table: Optional[K.TableKey] = LIVE, maker: Any = OWN_MAKER,
              rows: Any = ROWS, fresh: Sequence[K.TableKey] = ()) -> aside.Answer:  # fmt: skip
    """One excepted write into *tables*; *table*: the one the row was read from; *fresh*: where a sequence gives its id."""
    got: Any = _asides()
    got.pin.writes.writes = [SimpleNamespace(site=WRITE, statement="s", table=one, kind="insert") for one in tables] + [
        SimpleNamespace(site=WRITE, statement=None, table=LIVE), SimpleNamespace(site=BEFORE, statement="s", table=LIVE)]  # fmt: skip
    got.pin.new_ids = lambda site: frozenset(fresh) if site == WRITE else frozenset()
    got._by_birth = lambda site, stretch, asked: None
    answer: aside.Answer = got.of(OVER, replace(_asked(rows=rows, maker=maker), table=table), NEVER)
    return answer


def test_a_write_into_another_table_than_the_fetched_rows_is_away() -> None:
    away = _by_table([OTHER_TABLE])
    assert away.open == {} and set(away.rests) == {*KEYS, ("made", "assumed")}
    for got in (_by_table([OTHER_TABLE], table=None), _by_table([OTHER_TABLE], maker=None), _by_table([OTHER_TABLE, LIVE]),
                _by_table([OTHER_TABLE, None]), _by_table([])):  # fmt: skip
        assert _why(got) == (aside.NO_LINE_TELLS,)


def test_a_write_into_another_table_is_open_where_the_history_has_the_value_again() -> None:
    # the row may have left its table after the stay's row, been changed elsewhere, and come back by a recorded INSERT
    got: Any = _asides()
    got.pin.writes.writes = [SimpleNamespace(site=WRITE, statement="s", table=OTHER_TABLE, kind="insert")]
    got.pin.new_ids = lambda site: frozenset()
    got._by_birth = lambda site, stretch, asked: None
    once = replace(_asked(rows=ROWS, n=1, maker=MAKER), table=LIVE)
    last = HistoryRow("done", _at(70), RowsToken(1, "rows.json", "/"), "m1")
    twice = replace(once, begins=replace(once.begins, rows=(*once.begins.rows, last)))
    assert (once.written_again, twice.written_again) == (False, True)
    assert got.of(OVER, once, NEVER).open == {}
    assert _why(got.of(OVER, twice, NEVER)) == (aside.NO_LINE_TELLS,)


def test_an_insert_under_a_new_id_is_of_another_row_where_the_id_is_older_than_the_stay() -> None:
    away = _by_table([LIVE, OTHER_TABLE], fresh=[LIVE, OTHER_TABLE], maker=None)
    assert away.open == {} and away.rests == KEYS
    for got in (_by_table([LIVE, OTHER_TABLE], fresh=[LIVE]), _by_table([LIVE], fresh=[LIVE], rows=[(50, "m1")]),
                _by_table([LIVE], fresh=[LIVE], table=None)):  # fmt: skip
        assert _why(got) == (aside.NO_LINE_TELLS,)


# --- each of its runs ended before the row before the stay's (3.15.153) ------------------------------------------------

DONE = _site(6)
#: r1 at 50 s holds "x", and R at 60 s begins the stay
TWO_ROWS = [(0, "m2"), (50, "m2"), (60, "m2")]


def _ended(monkeypatch: pytest.MonkeyPatch, *lines: Any, rows: Any = TWO_ROWS, n: int = -1, coverage: Any = (SEARCHED,),
           committed: Any = (DONE,), names: Any = (DONE,), side: str = R.BEFORE, loop: bool = False, copied: Any = ("id",),
           one: bool = True, value: Any = "x", files: Any = None) -> aside.Answer:  # fmt: skip
    """*lines*: (print, second, whose row, file, and where in it: by default in the order given); the write's one telling
    print is BEFORE."""
    monkeypatch.setattr(aside, "names_the_row", lambda records, holds, column: records in names)
    tells = _telling(side, BEFORE)
    aim = aims.Aim(WRITE, "S", None, (BEFORE,), (REACHED,), committed, (("stood", "assumed"),), (tells,))  # type: ignore[arg-type]
    asides = _asides(aim=aim)
    asides.pin.path = SimpleNamespace(in_a_loop=lambda statement: loop)  # type: ignore[assignment]
    asides.pin.logs = SimpleNamespace(records=SimpleNamespace(get=lambda site, none: site))  # type: ignore[misc]
    asides.recorders = SimpleNamespace(  # type: ignore[assignment]
        recordings=[SimpleNamespace(statements=(), copied_by=each) for each in copied], one_recorder=one,
        premises=(("one recorder", "holds"),), says_itself=lambda statement: None)  # fmt: skip
    asked = _asked(*((site, second, "m1", row) for site, second, row, *_where in lines), rows=rows, n=n, coverage=coverage)
    begins = asked.begins
    laid = tuple(replace(each, value=value) if k == begins.n - 1 else each for k, each in enumerate(begins.rows))
    asked = replace(asked, begins=replace(begins, rows=laid, premises=(("the log", "assumed"),)))
    held: Any = asked.lines
    held.by_class = lambda keys: lambda line: (line.row, P.Tie(line.record, True, None, (), premises=("tied",), verdicts=(("tied", "holds"),)))  # fmt: skip
    for offset, (line, given) in enumerate(zip(held.held, lines, strict=True)):
        line.record.file, line.record.offset = given[3], given[4] if given[4:] else offset
    return asides.of(OVER, asked, NEVER)


def _pass(at: float, end: Optional[float] = None, row: str = R.THIS_ROW, file: str = "f") -> list[Any]:
    return [(BEFORE, at, row, file), *([(DONE, end, row, file)] if end is not None else [])]


@pytest.mark.parametrize("lines", [
    _pass(10, 11),
    [*_pass(10, 11), *_pass(20, 21)], [*_pass(10, 11), *_pass(10.5, 12, file="g")],
    _pass(10, 44.9),
    _pass(-3700, -3699),  # before the row was there, as registration's line stands
    [*_pass(10, 11), *_pass(55, None, R.OTHER_ROW)],  # another object's, whenever
    [(BEFORE, 10, R.THIS_ROW, "f"), (BEFORE, 10.1, R.OTHER_ROW, "f"), (DONE, 10.2, R.OTHER_ROW, "f"), (DONE, 11, R.THIS_ROW, "f")],
    [*_pass(10, 11), (DONE, 55, R.THIS_ROW, "g")],  # past the commit of a run whose first line would have been read
    [*_pass(10, 11), (DONE, 12, R.NO_ID_HOLE, "f")],  # whose it is does not matter
    [(DONE, 10, R.THIS_ROW, "f", 7), (BEFORE, 10, R.THIS_ROW, "f", 3)],  # by their places, of one stamp
], ids=["one", "two", "two-files", "just-before", "before-the-row", "another-row", "between-its-lines", "an-end-alone",
        "an-end-of-no-row", "one-stamp"])  # fmt: skip
def test_a_write_whose_every_run_ended_before_the_row_before_the_stays_is_away(
        monkeypatch: pytest.MonkeyPatch, lines: list[Any]) -> None:  # fmt: skip
    """The runs were on another machine than r1's maker: only the clocks' difference counts between them."""
    got = _ended(monkeypatch, *lines)
    assert got.open == {} and {"tells", "stood", "the log", "one recorder", "tied", "landed", "host-clocks-in-step"} <= {
        key for key, _verdict in got.rests}  # fmt: skip


@pytest.mark.parametrize(("lines", "how"), [
    (_pass(10), {}),  # it failed, or its line past the commit was not asked for: that it is not there says nothing
    ([*_pass(10, 11), *_pass(20)], {}), ([*_pass(10), *_pass(20, 21)], {}),
    (_pass(10, 45), {}), (_pass(10, 49), {}), (_pass(10, 51), {}), (_pass(55, 56), {}),
    ([*_pass(10, 11), *_pass(61, 62)], {}),
    ([(BEFORE, 10, R.THIS_ROW, "f"), (BEFORE, 10.5, R.THIS_ROW, "f"), (DONE, 11, R.THIS_ROW, "f"), (DONE, 12, R.THIS_ROW, "f")], {}),
    ([(BEFORE, 10, R.THIS_ROW, "f"), (DONE, 11, R.THIS_ROW, "g")], {}),
    ([(DONE, 9, R.THIS_ROW, "f"), (BEFORE, 10, R.THIS_ROW, "f")], {}),
    ([(BEFORE, 10, R.THIS_ROW, "f"), (DONE, 11, R.OTHER_ROW, "f")], {}),
    ([(BEFORE, 10, R.THIS_ROW, "f"), (DONE, 11, R.NO_ID_HOLE, "f")], {}),
    ([*_pass(10, 11), (BEFORE, 20, R.NO_ID_HOLE, "f"), (DONE, 21, R.THIS_ROW, "f")], {}),  # one that may be the row's
    ([*_pass(10, 11), (None, 20, R.THIS_ROW, "f")], {}),  # a line at no print
    ([(BEFORE, 10, R.THIS_ROW, "f"), (frozenset({DONE, REACHED}), 11, R.THIS_ROW, "f")], {}),  # it may be the other's
    (_pass(10, 11), {"rows": [(60, "m2")]}),  # no row before it
    (_pass(10, 11), {"value": None}),
    (_pass(10, 11), {"coverage": None}),
    (_pass(10, 11), {"coverage": (Cov(((_at(0), _at(106)),)),)}),
    (_pass(10, 11), {"committed": ()}),
    (_pass(10, 11), {"names": ()}),
    (_pass(10, 11), {"side": R.LOCKED}),
    (_pass(10, 11), {"loop": True}),
    (_pass(10, 11), {"copied": ()}), (_pass(10, 11), {"copied": ("id", None)}), (_pass(10, 11), {"one": False}),
], ids=["no-end", "one-with-no-end", "the-first-with-no-end", "at-the-skew", "within-the-skew", "after-it", "between-it-and-the-stays",
        "one-after", "one-in-another", "end-in-another-file", "end-before", "another-rows-end", "an-end-of-no-row", "may-be-the-rows",
        "at-no-print", "an-end-of-two-prints", "first-row", "no-value", "not-asked", "a-gap", "no-print-past-the-commit", "names-no-row", "holds-the-row-only",
        "in-turns", "no-recorder", "handed-the-value", "two-recorders"])  # fmt: skip
def test_a_write_with_a_run_not_seen_to_end_before_it_stays_open(
        monkeypatch: pytest.MonkeyPatch, lines: list[Any], how: dict[str, Any]) -> None:  # fmt: skip
    got = _ended(monkeypatch, *lines, **how)
    assert got.away == {} and got.open != {}


def test_where_the_value_was_written_again_the_row_before_says_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """From the stay's own row on every other value is asked about, and there the runs' ends are not read."""
    rows = [*TWO_ROWS, (80, "m2")]
    assert _ended(monkeypatch, *_pass(10, 11), rows=rows, n=2).open == {}
    monkeypatch.setattr(aside.ForRow, "written_again", True)
    assert _ended(monkeypatch, *_pass(10, 11), rows=rows, n=2).away == {}


def test_a_line_past_the_commit_is_told_the_rows_by_the_value_the_write_takes_its_row_by(monkeypatch: pytest.MonkeyPatch) -> None:
    """As one before the write is; but no absence is read past it, so whose else it is is nothing to rest on."""
    rows, asked = {10: R.THIS_ROW, 11: R.THIS_ROW, 20: R.OTHER_ROW, 21: R.OTHER_ROW}, []

    def row_taken(record: Any, *_given: Any, **_rests: Any) -> Any:
        second = (record.time - T0).total_seconds()
        asked.append(second)
        return rows[int(second)], P.Tie(record, True, None, (), premises=(f"at {second:g}",), verdicts=((f"at {second:g}", "holds"),))

    monkeypatch.setattr(aside, "row_taken", row_taken)
    whole = Lines.__init__

    def lines(self: Any, *given: Any) -> None:
        whole(self, *given)
        self.identity, self.laid = "the columns", "the values"
        for one in self.held:
            one.placed, one.removed = (), ()

    monkeypatch.setattr(Lines, "__init__", lines)
    got = _ended(monkeypatch, *_pass(10, 11, P.NOT_COVERED), *_pass(20, 21, P.NOT_COVERED))
    assert got.open == {} and {10, 11, 20, 21} == set(asked)
    assert {key for key, _verdict in got.rests if key.startswith("at ")} == {"at 10", "at 11", "at 20"}
