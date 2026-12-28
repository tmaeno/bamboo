"""Which statement wrote a value, by the lines the cursor's own print left (writtenline): over real texts read by the map's
own reader, with the pin's views, the prints and the held lines faces.  What is asked most is that a line that may be
another statement's is never passed over."""

from __future__ import annotations

import datetime
import itertools
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any, Optional, Sequence

import pytest

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import DefKey, Module, SiteKey, Span
from bamboo.codemap.core.prints import PrintKey
from bamboo.codemap.core.texts import match
from bamboo.codemap.panda.view import CursorEnd, CursorPrint
from bamboo.codemap.sql import keys as K
from bamboo.codemap.sql.statement import read_statement
from bamboo.querier import writtenline as W
from bamboo.querier.callerline import Place
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")
AT = datetime.datetime(2026, 12, 10, 12)
SKEW = datetime.timedelta(seconds=5)
TASKS, OLD = K.TableKey("tasks"), K.TableKey("tasksarchived")
STATUS, ID = K.ColumnKey(TASKS, "status"), K.ColumnKey(TASKS, "id")
SINCE = W.Since(AT, (("the row before", "assumed"),))


def _site(line: int, path: str = "pkg/m.py") -> SiteKey:
    return SiteKey(Span(Module(FIXTURE, path), line, 0, line, 1), "call")


ONE, TWO, OLD_ONE, MADE, LATER, MAYBE, OTHER = (_site(n) for n in range(10, 17))
PRINT, MANY, FAIL, END = (_site(n, "pkg/cursor.py") for n in (1, 2, 3, 4))
TEXTS = {
    ONE: ("UPDATE s.tasks SET status=:status WHERE id=:id",),
    TWO: ("UPDATE s.tasks SET status=:newStatus,name=:name WHERE id=:id",),
    # the bind called status is what the row had
    OLD_ONE: ("UPDATE s.tasks SET status='done' WHERE id=:id AND status=:oldStatus",),
    MADE: ("INSERT INTO s.tasks (id,status) VALUES (seq.nextval,:statusBorn) RETURNING id INTO :newID /* a comment */",),
    LATER: ("INSERT INTO s.tasksarchived (id,status) VALUES (:id,:statusOld)",),
    # one call of two texts, told apart by their binds
    MAYBE: ("UPDATE s.tasks SET status=:statusTo WHERE id=:id", "UPDATE s.tasks SET name=:name WHERE id=:id AND status=:statusHad"),
}


def _texts(more: dict[Any, tuple[str, ...]]) -> dict[Any, Any]:
    found = {}
    for site, texts in {**TEXTS, **more}.items():
        for text in texts:
            key = K.StatementKey(site, K.digest(text))
            found[key] = read_statement(key, text, (), lambda column: None)
    return found


#: what a line shows beside the places: the transaction, the count and the binds; and how one ended
TEMPLATE = E.Template("fstring", (E.Literal("t="), E.Hole(E.Constant(3, "int")), E.Literal(" n="), E.Hole(E.Constant(1, "int")),
                                  E.Literal(" "), E.Hole(E.Constant(2, "int"))))  # fmt: skip
ENDED = E.Template("fstring", (E.Literal("end t="), E.Hole(E.Constant(1, "int")), E.Literal(" how="), E.Hole(E.Constant(2, "int"))))


@dataclass(frozen=True)
class _Placed:
    print: Any
    template: E.Template
    captures: Any
    sole: Any
    places: Any


class _Print(CursorPrint):
    def surely_of(self, text: str) -> bool:
        return self._reader(text)  # type: ignore[no-any-return]

    def shows(self, bind: str) -> bool:
        return "extra" not in bind

    @property
    def shows_every(self) -> bool:
        return not getattr(self._keys, "hides", False)

    def may_lack(self, text: str) -> bool:
        return text.startswith("INSERT")


def _written(sure: Any = lambda text: True, prints: bool = True, whole: bool = True, runs_at: Any = None,
             more: Any = None, born: Any = (MADE,), ends: bool = True) -> W.WrittenLines:  # fmt: skip
    """*more*: texts of more calls; *born*: the calls that give a new id."""
    more, runs_at = more or {}, runs_at or {}
    found = [_Print(site, DefKey(M, f"Cursor.{name}"), 2, 2, 1, frozenset({FAIL}), site == MANY, (), None, sure, 0, (("all", "all"),))
             for site, name in ((PRINT, "execute"), (MANY, "executemany"))] if prints else []  # fmt: skip
    others = {site for site, texts in more.items() if any("tasks_log " in one for one in texts)}
    writes = [SimpleNamespace(statement="a text", site=site, runs_at=runs_at.get(site)) for site in (*TEXTS, *more)]
    writers = SimpleNamespace(writes=[one for one in writes if one.site not in others], statements_complete=whole, statements_assumed=(("every one", "assumed"),))
    runs = set(runs_at.values())
    pin: Any = SimpleNamespace(
        columns_of=lambda attribute: (STATUS, K.ColumnKey(OLD, "status")),
        tables=[SimpleNamespace(name=name, rows_of="Spec", identity=("ID",)) for name in ("TASKS", "TASKSARCHIVED")],
        writes=SimpleNamespace(writers_of=lambda attribute: writers, statements=_texts(more), writes=writes),
        cursor_prints=SimpleNamespace(prints=found, ends=[CursorEnd(END, 0, 1)] if ends else [],
                                      of=lambda site: [one for one in found if one.many == (site in runs)],
                                      hands_on=lambda file, line: file == "dumper.py"),
        caller_lines=SimpleNamespace(places_said=lambda placed: placed.places,
                                     as_shown=lambda value, up, place: f"{place.name}:{place.file}:{place.line}" if value == E.Constant(3, "int") else None),
        logs=SimpleNamespace(records={PRINT: [SimpleNamespace(template=TEMPLATE)], MANY: [SimpleNamespace(template=TEMPLATE)],
                                      END: [SimpleNamespace(template=ENDED)]}),
        statement_runs=frozenset({*TEXTS, *more, OTHER, *runs} - set(runs_at)), new_ids=lambda site: {TASKS} if site in born else set(),
        whole_where=lambda text: (), asked_rows=SimpleNamespace(of=lambda site: SimpleNamespace(
            columns=(), whole=False, unique=False, premises=())),
        flow=SimpleNamespace(statement_of=lambda span: _at(span), function_of=lambda at: SimpleNamespace(qualname="C.f")))  # fmt: skip
    return W.WrittenLines(pin, SimpleNamespace(owner=SimpleNamespace(qualname="pkg.Spec")))


def _at(span: Span) -> SiteKey:
    return SiteKey(span, "call")


_NUMBERS = itertools.count()


def _record(second: float) -> Any:
    return SimpleNamespace(time=AT + datetime.timedelta(seconds=second), machine="m1", file="cursor.log", offset=second)


def _line(site: Any, second: float, binds: str, rows: str = "1", places: Any = None, at: SiteKey = PRINT, tran: Any = None,
          ended: Any = ("commit", 1.0), beside: bool = False) -> Any:  # fmt: skip
    """*ended*: how its transaction ended, and how long after; *beside*: whether the row's id is not in it."""
    key = PrintKey(at, None, 0)
    where = {2: Place("m.py", site.span.line, "f"), 3: Place("m.py", 1, "g")} if places is None else places
    tran = tran or f"new{next(_NUMBERS)}"
    captures = match(TEMPLATE, f"t={tran} n={rows} {binds}", key)
    placed = _Placed(SimpleNamespace(key=key), TEMPLATE, captures, frozenset(captures or ()), where)
    return SimpleNamespace(sites=frozenset({at}), placed=(placed,), removed=(("placed", "assumed"),), record=_record(second),
                           beside=beside, end=ended and _end(tran, *(ended[0], second + ended[1])))  # fmt: skip


def _end(tran: str, how: str, second: float) -> Any:
    key = PrintKey(END, None, 0)
    captures = match(ENDED, f"end t={tran} how={how}", key)
    return SimpleNamespace(sites=frozenset({END}), record=_record(second), placed=(
        _Placed(SimpleNamespace(key=key), ENDED, captures, frozenset(captures or ()), {}),))  # fmt: skip


class _Lines:
    """HeldLines' face."""

    identity = (ID,)

    def __init__(self, lines: Sequence[Any], failed: Sequence[float] = ()) -> None:
        self._lines, self._failed = lines, [SimpleNamespace(time=AT + datetime.timedelta(seconds=one)) for one in failed]
        self.laid = SimpleNamespace(value=lambda column: SimpleNamespace(value=7))

    def at(self, sites: Any) -> list[Any]:
        return [one for one in self._lines if not one.beside and not one.sites.isdisjoint(sites)]

    def beside(self, sites: Any) -> list[Any]:
        ends = {id(one.end): one.end for one in self._lines if one.end is not None}
        return list(ends.values()) if END in sites else [one for one in self._lines if one.beside]

    def standing(self, sites: Any) -> list[Any]:
        return self._failed if FAIL in sites else []


def _ask(written: W.WrittenLines, *lines: Any, **more: Any) -> Any:
    """The answer, by its words alone where no statement is named."""
    got = _got(written, *lines, **more)
    return got.why if isinstance(got, W.Unnamed) else got


def _got(written: W.WrittenLines, *lines: Any, value: Any = "done", table: Any = TASKS, failed: Sequence[float] = (), cannot: Any = None,
         gaps: Sequence[str] = ()) -> Any:  # fmt: skip
    return written.of(value, _Lines(lines, failed), SINCE, table,  # type: ignore[arg-type]
                      AT + datetime.timedelta(seconds=600), SKEW, cannot or {}, lambda prints, until: (gaps, (("held", "assumed"),)))


def _of(site: Any, second: float, value: Any = "done", row: int = 7, **more: Any) -> Any:
    """A line of the statement at *site* that wrote *value*, by the bind its text takes it from."""
    bind = {ONE: ":status", TWO: ":newStatus", MADE: ":statusBorn", LATER: ":statusOld", MAYBE: ":statusTo", OLD_ONE: ":oldStatus"}[site]
    named = {":name": "x"} if site is TWO else {}
    return _line(site, second, repr({bind: value, ":newID" if site is MADE else ":id": row, **named}), **more)


def test_the_one_statement_whose_line_made_it_say_the_value_is_named() -> None:
    got = _ask(_written(), _of(ONE, 10, "running"), _of(TWO, 100), _of(TWO, 200))
    assert isinstance(got, W.Wrote) and (got.statement, got.lines) == (TWO, 2)
    # what it rests on: since when, that the writers are every one, the cursor's class, the lines held, placed and in
    # order, how the transactions ended and that all is printed
    assert {("the row before", "assumed"), ("every one", "assumed"), W.RUNS_ONLY, ("held", "assumed"), ("placed", "assumed"),
            *W.IN_ORDER, (W.END_LINES_TELL, "assumed"), (W.ALL_IS_PRINTED, "assumed")} == set(got.rests)  # fmt: skip
    for site in (MADE, MAYBE):
        assert _ask(_written(), _of(site, 100)).statement == site
    assert _ask(_written(), _of(LATER, 100), table=OLD).statement == LATER


SECOND = datetime.timedelta(seconds=1)


def test_each_of_its_lines_stands_from_its_write_to_its_transaction_s_end() -> None:
    def spans(*lines: Any, **more: Any) -> list[tuple[float, Optional[float], Optional[str]]]:
        got = _ask(_written(**more), *lines)
        assert isinstance(got, W.Wrote)
        return [((one.start - AT).total_seconds(), one.end and (one.end - AT).total_seconds(), one.open) for one in got.spans]

    assert spans(_of(TWO, 100), _of(TWO, 200, ended=("commit", 60))) == [(100, 101, None), (200, 260, None)]
    # one rolled back is none, nor is one of another value, or another statement's
    assert spans(_of(ONE, 10), _of(TWO, 80, "running"), _of(TWO, 90, ended=("rollback", 1)), _of(TWO, 100)) == [(100, 101, None)]
    assert spans(_of(TWO, 100, ended=None)) == [(100, None, W.END_NOT_FOUND)]
    assert spans(_of(TWO, 100), ends=False) == [(100, None, W.END_NOT_FOUND)]
    assert spans(_of(TWO, 100, ended=("unknown", 1))) == [(100, 101, W.END_NOT_TOLD)]
    # two ends of one name
    assert spans(_of(TWO, 100, tran="same"), _of(TWO, 200, tran="same")) == [(100, None, W.END_NOT_TOLD), (200, None, W.END_NOT_TOLD)]
    # an end whose line has no time
    write: Any = SimpleNamespace(start=AT, transaction="its")
    assert W.WrittenLines._span(write, {"its": (None, True)}) == W.Stood(AT, None, W.END_NOT_TOLD)


def test_a_time_lies_in_a_span_up_to_the_skew_on_each_side() -> None:
    def at(*spans: Any, first: float = 0, last: float = 0) -> Optional[W.Stood]:
        wrote = W.Wrote("its", 1, (), spans)  # type: ignore[arg-type]
        return wrote.at(AT + first * SECOND, AT + last * SECOND, 5 * SECOND)

    def stood(start: float, end: Optional[float], why: Optional[str] = None) -> W.Stood:
        return W.Stood(AT + start * SECOND, None if end is None else AT + end * SECOND, why)

    for start, end, within in ((-9, -5, True), (-9, -5.1, False), (5, 9, True), (5.1, 9, False), (-9, 9, True), (-9, None, True),
                               (5, None, True), (5.1, None, False)):  # fmt: skip
        assert (at(stood(start, end)) is not None) == within
    # the time is any between the two
    assert at(stood(6, 9), last=1) == stood(6, 9) and at(stood(-9, -6), first=-1) == stood(-9, -6)
    assert at(stood(-9, -6), stood(6, 9)) is None and at() is None
    # one whose end is known comes before others
    assert at(stood(-9, None, "open"), stood(-1, 1)) == stood(-1, 1) == at(stood(-1, 1), stood(-9, None, "open"))


@pytest.mark.parametrize("line", [
    _of(ONE, 90, rows="0"), _of(ONE, 90, "running"), _of(ONE, 90, row=8), _of(ONE, -7),
    _line(ONE, 90, "{':status': 'done', ':id': 7}", ended=("rollback", 1)),
    _line(MAYBE, 90, "{':name': 'x', ':statusHad': 'done', ':id': 7}"),  # the text that sets it not
], ids=["no-row", "another-value", "another-row", "before", "undone", "a-text-that-sets-it-not"])
def test_a_line_that_surely_did_not_make_it_say_the_value_is_passed_over(line: Any) -> None:
    assert _ask(_written(), line, _of(TWO, 100)).statement == TWO
    assert _ask(_written(), line) == W.NO_LINE


def test_a_line_that_writes_the_value_over_itself_changes_no_name() -> None:
    assert _ask(_written(), _of(ONE, 90), _of(TWO, 300)).statement == ONE
    # nor does one that may have written it, as the row said it whatever it did
    assert _ask(_written(), _of(ONE, 90), _of(TWO, 300, ended=("unknown", 1))).statement == ONE
    # but the row may have left the value and come back
    assert _ask(_written(), _of(ONE, 90), _of(ONE, 200, "running"), _of(TWO, 300)).statement == TWO
    assert _ask(_written(), _of(ONE, 90), _of(ONE, 200, "running", ended=None), _of(TWO, 300)) == W.TWO


@pytest.mark.parametrize("line, why", [
    (_of(ONE, 98), W.TWO), (_of(ONE, 103), W.TWO), (_of(ONE, 90, ended=("commit", 60)), W.TWO),
    (_of(ONE, 90, ended=None), W.TWO), (_of(ONE, 90, ended=("unknown", 1)), W.TWO),
    (_of(OLD_ONE, 98, "ready"), W.TWO),
    (_of(ONE, 90, rows="None"), W.TWO), (_of(ONE, 90, rows="-1"), W.TWO), (_of(ONE, 90, rows="3", at=MANY), W.TWO),
    (_line(ONE, 90, "{':status': 'do"), W.UNREAD), (_line(ONE, 90, "{':status': 'done', ':id': None}"), W.TWO),
    (_line(ONE, 90, "{':status': 'done'}"), W.UNREAD), (_line(ONE, 90, "{':id': 7, ':aStatus': 'done'}"), W.UNREAD),
    (_line(ONE, 90, "{':status': 'done', ':id': 7, ':subStatus': 1}"), W.UNREAD),
    (_line(OTHER, 90, "{':status': 'done', ':id': 7}"), W.UNREAD),  # a statement that is not known
    (_line(None, 90, "{':status': 'done', ':id': 7}", places={2: Place("m.py", 99, "f"), 3: Place("m.py", 1, "g")}), W.UNREAD),
    (_line(None, 90, "{':status': 'done', ':id': 7}", places={}), W.UNREAD),
], ids=["just-before", "just-after", "ends-later", "no-end", "end-not-known", "written-beside", "no-count", "count-not-said", "of-many",
        "cut", "no-id", "id-not-shown", "of-no-text", "one-bind-more", "a-statement-not-known", "no-call-there", "no-place"])  # fmt: skip
def test_a_line_that_may_have_made_it_say_the_value_leaves_no_name(line: Any, why: str) -> None:
    assert _ask(_written(), line, _of(TWO, 100)) == why


def test_two_ends_of_one_name_say_nothing() -> None:
    first = _of(ONE, 90, tran="same")
    assert _ask(_written(), first, _of(TWO, 100, tran="same", ended=("rollback", 9))) == W.TWO
    assert _ask(_written(), first).statement == ONE


def test_the_value_a_statement_writes_itself_is_read_off_its_text() -> None:
    assert _ask(_written(), _of(OLD_ONE, 90, "ready")).statement == OLD_ONE
    assert _ask(_written(), _of(OLD_ONE, 90, "ready"), value="ready") == W.NO_LINE  # the bind is what the row had
    more = {_site(40): ("UPDATE s.tasks SET status=NULL WHERE id=:id",), _site(41): ("UPDATE s.tasks SET status=12 WHERE id=:id",),
            _site(42): ("UPDATE s.tasks SET status=CURRENT_DATE WHERE id=:id",), _site(43): ("UPDATE s.tasks SET status=status+1 WHERE id=:id",)}
    lines = {line: _line(_site(line), 100, "{':id': 7}") for line in range(40, 44)}
    written = _written(more=more)
    for line, value in ((40, None), (41, 12), (42, "2026-12-10T12:01:39"), (43, 5)):
        assert _ask(written, lines[line], value=value).statement == _site(line)
        assert _ask(written, _of(ONE, 90, value), lines[line], value=value).statement == ONE  # it may have changed nothing
    for line, value in ((40, 1), (41, 11), (42, "2026-12-10T12:02:00")):  # the clock was not there yet
        assert _ask(written, lines[line], value=value) == W.NO_LINE
    # one of the clock's that is older than what its transaction had written before
    one = [_of(ONE, 60, tran="one", ended=None), _line(_site(42), 100, "{':id': 7}", tran="one")]
    assert _ask(written, *one, value="2026-12-10T12:00:40") == W.NO_LINE


def test_a_bind_that_an_insert_leaves_out_is_none_and_a_column_it_does_not_name_is_not_known() -> None:
    line = _line(MADE, 100, "{':newID': 7}")
    assert _ask(_written(), line, value=None).statement == MADE and _ask(_written(), line) == W.NO_LINE
    short = _site(40)
    written = _written(more={short: ("INSERT INTO s.tasks (id,name) VALUES (:id,:name)",)})
    line = _line(short, 100, "{':id': 7, ':name': 'x'}")
    assert _ask(written, line, value=None).statement == short == _ask(written, line).statement
    assert _ask(written, _of(ONE, 90, "running"), line, _of(TWO, 150)) == W.TWO  # it may have given the value


def _moved(*, gone: Any = 1, tran: str = "move", also: Sequence[Any] = ()) -> tuple[W.WrittenLines, list[Any]]:
    """A row made in tasks and moved to tasksarchived, by two statements of one transaction."""
    away, too = _site(50), _site(51)
    written = _written(more={away: ("DELETE FROM s.tasks WHERE id=:id",), too: ("DELETE FROM s.tasksarchived WHERE id=:id",)})
    return written, [_of(MADE, 10, "running"), _of(TWO, 50), _line(away, 99, "{':id': 7}", tran=tran, rows=str(gone), ended=None),
                     *also, _of(LATER, 100, tran="move")]  # fmt: skip


def test_a_row_that_was_moved_keeps_who_wrote_it() -> None:
    written, lines = _moved()
    assert _ask(written, *lines, table=OLD).statement == TWO
    assert _ask(written, *lines, table=None).statement == TWO  # whichever of the two it was read from
    # what was written to the table it left, after it had gone, is not the row's
    assert _ask(written, *lines, _of(ONE, 200, "running"), table=OLD).statement == TWO


@pytest.mark.parametrize("moved", [
    _moved(gone=0), _moved(gone=None), _moved(tran="another"), _moved(also=[_line(_site(51), 99.5, "{':id': 7}", tran="move", ended=None)]),
], ids=["none-was-deleted", "how-many-not-told", "another-transaction-s", "deleted-from-two"])
def test_where_it_is_not_known_from_where_a_row_came_every_writer_may_be_it(moved: Any) -> None:
    written, lines = moved
    assert _ask(written, *lines, table=OLD) == W.TWO
    assert _got(written, *lines, table=OLD).may == {TWO, LATER}


def test_a_line_that_two_prints_may_have_written_is_not_read() -> None:
    line = _of(ONE, 90)
    line.sites, line.placed = frozenset({PRINT, MANY}), line.placed * 2
    assert _ask(_written(), line, _of(TWO, 100)) == W.UNREAD


def test_a_statement_handed_on_is_found_a_place_above() -> None:
    dumper = {2: Place("dumper.py", 5, "execute"), 3: Place("m.py", TWO.span.line, "f")}
    assert _ask(_written(), _of(TWO, 100, places=dumper)).statement == TWO
    assert _ask(_written(), _of(TWO, 100, places={2: dumper[2], 3: dumper[2]})) == W.UNREAD


def test_a_line_where_two_calls_stand_is_not_read() -> None:
    beside = SiteKey(Span(M, TWO.span.line, 5, TWO.span.line, 6), "call")
    assert _ask(_written(more={beside: TEXTS[TWO]}), _of(TWO, 100)) == W.UNREAD


def test_a_statement_put_aside_is_the_one_that_runs_elsewhere() -> None:
    written = _written(runs_at={LATER: (ran := _site(30))})
    line = _line(ran, 100, "{':id': 7, ':statusOld': 'done'}", at=MANY)
    assert written.why is None and _ask(written, line, table=OLD).statement == LATER
    assert _ask(written, _line(LATER, 100, "{':id': 7, ':statusOld': 'done'}"), table=OLD) == W.UNREAD  # nothing runs there


def test_a_statement_of_other_tables_is_passed_over() -> None:
    log = _site(40)
    written = _written(more={log: ("INSERT INTO s.tasks_log (id,status) SELECT id,status FROM s.tasks WHERE id=:id",)})
    assert _ask(written, _line(log, 90, "{':id': 7}"), _of(TWO, 100)).statement == TWO


def test_nothing_is_named_where_a_line_may_be_missing() -> None:
    line = _of(TWO, 100)
    assert _ask(_written(), line, gaps=("a file is not read",)) == "a file is not read"
    assert _ask(_written(), line, failed=[50]) == W.FAILED and _ask(_written(), line, failed=[-4]) == W.FAILED
    assert _ask(_written(), line, failed=[-6]).statement == TWO
    assert _ask(_written(), line, cannot={TWO: ()}) == W.RULED_OUT


def test_the_statements_whose_lines_may_have_written_it_are_told() -> None:
    lines = [_of(ONE, 98), _of(TWO, 100), _of(LATER, 100, "running")]
    assert _got(_written(), *lines) == W.Unnamed(W.TWO, frozenset({ONE, TWO}))  # type: ignore[arg-type]
    assert _got(_written(), *lines, cannot={ONE: ()}) == W.Unnamed(W.TWO, frozenset({TWO}))  # type: ignore[arg-type]
    assert _got(_written(), lines[1], cannot={TWO: ()}) == W.Unnamed(W.RULED_OUT, frozenset())
    assert _got(_written(), lines[2]) == W.Unnamed(W.NO_LINE, frozenset())


def test_more_orders_than_are_gone_through_leave_no_name() -> None:
    assert _ask(_written(), *(_of((ONE, TWO)[n % 2], 100 + n / 10) for n in range(20))) == W.TOO_MANY


def test_the_code_says_whether_every_write_leaves_a_line() -> None:
    assert _written().why is None
    assert _written(prints=False).why == W.NO_PRINT and _written(prints=False).looked_for() == ()
    assert _written(whole=False).why == W.NOT_LISTED
    assert _ask(_written(whole=False), _of(TWO, 100)) == W.NOT_LISTED  # a statement not known may have written it
    silent = _written(sure=lambda text: "tasksarchived" not in text)
    assert silent.why == f"{W.NO_LINE_SURE}: {LATER.span.module.path}:{LATER.span.line}" and silent.looked_for() == ()


def test_a_statement_whose_line_names_no_row_is_asked_for_by_its_place() -> None:
    assert _written().unsure == frozenset()
    for text in ("UPDATE s.tasks SET status=:status WHERE name=:name", "INSERT INTO s.tasks (id,status) VALUES (seq.nextval,:status)",
                 "INSERT INTO s.tasks (id,status) VALUES (seq.nextval,:status) RETURNING name INTO :newID",
                 "DELETE FROM s.tasks WHERE name=:name"):  # fmt: skip
        assert _written(more={_site(40): (text,)}).unsure == {_site(40)}
    assert _written(more={_site(40): ("UPDATE s.tasks SET name=:name WHERE name=:old",)}).unsure == frozenset()
    written = _written(more={_site(40): ("UPDATE s.tasks SET status=:status WHERE name=:name",)})
    (wanted,) = written.looked_for()
    assert wanted.texts == dict.fromkeys((PRINT, MANY), ("f:m.py:40",)) and written.looked_for([_site(40)])[0].texts == {}
    may = _line(_site(40), 90, "{':status': 'done', ':name': 'x'}", beside=True)
    assert _ask(written, may, _of(TWO, 100)) == W.TWO  # it may have been of the row
    assert _ask(written, may, _of(TWO, 100), cannot={_site(40): (away := ("no such value", "assumed"),)}).statement == TWO
    assert away in _ask(written, _of(TWO, 100), cannot={_site(40): (away,)}).rests
    # one that wrote another value may have stood between
    other = _line(_site(40), 200, "{':status': 'running', ':name': 'x'}", beside=True)
    assert _ask(written, _of(TWO, 100), other).statement == TWO and _ask(written, _of(TWO, 100), other, _of(ONE, 300)) == W.TWO
    # a line without the id that is of another statement was brought by another text of the ask
    assert _ask(written, _line(ONE, 90, "{':status': 'done', ':id': 8}", beside=True), _of(TWO, 100)).statement == TWO
    assert _ask(written, _line(ONE, 90, "{':status': 'do", beside=True), _of(TWO, 100)) == W.UNREAD


def test_the_lines_are_asked_for_by_the_binds_that_name_the_row_and_the_failures_by_their_text() -> None:
    (wanted,) = _written().looked_for()
    assert dict(wanted.binds) == dict.fromkeys((PRINT, MANY), (":id", ":newID")) and wanted.plain == {FAIL} and wanted.texts == {}


def test_how_the_transactions_ended_is_asked_for_by_their_names() -> None:
    lines: Any = _Lines([_of(ONE, 90, tran="a-1"), _of(TWO, 100, tran="b-2"), _of(TWO, -50, tran="c-3")])
    (wanted,) = _written().ends_looked_for(lines, AT)
    assert wanted.texts == {END: ("end t=a-1", "end t=b-2")}
    assert _written().ends_looked_for(_Lines([]), AT) == () == _written(ends=False).ends_looked_for(lines, AT)  # type: ignore[arg-type]


def test_a_statement_run_on_several_tables_may_have_written_each() -> None:
    """A loop over the tables runs one text on each; the line that changed a row does not say in which."""
    each = _site(60)
    more = {each: [f"UPDATE {table} SET status=:status WHERE id=:id" for table in ("tasks", "tasksarchived")]}
    written, line = _written(more=more), _line(each, 100, "{':id': 7, ':status': 'done'}")
    for table in (TASKS, OLD, None):
        assert _ask(written, line, table=table).statement == each
    assert _ask(written, _of(ONE, 50), line).statement == ONE  # over itself, if there
    # another value that it may have written undoes none
    other = _line(each, 100, "{':id': 7, ':status': 'running'}")
    assert _ask(written, _of(ONE, 50), other).statement == ONE
    # and a row that it may have made is not known to be new there
    made = _site(61)
    born = _written(more={made: [f"INSERT INTO {table} (id,status) VALUES (:id,:status)" for table in ("tasks", "tasksarchived")]})
    line = _line(made, 100, "{':id': 7, ':status': 'done'}")
    assert _ask(born, line).statement == made and _ask(born, _of(ONE, 50), line) == W.TWO


def test_a_row_of_no_known_table_is_read_of_each() -> None:
    lines = _of(MADE, 50), _of(LATER, 100)
    assert _ask(_written(), *lines).statement == MADE and _ask(_written(), *lines, table=None) == W.TWO
    # each table is looked at, whichever comes first
    assert _got(_written(), *lines, table=None).may == {MADE, LATER}
    assert _got(_written(), _of(LATER, 50), _of(MADE, 100), table=None).may == {MADE, LATER}


def test_a_line_of_a_merge_is_not_read() -> None:
    both = _site(62)
    written = _written(more={both: ["MERGE INTO tasks t USING dual ON (t.id=:id) WHEN MATCHED THEN UPDATE SET status=:status"]})
    assert _ask(written, _of(ONE, 50), _line(both, 100, "{':id': 7, ':status': 'x'}")) == W.UNREAD


def _with(*texts: str) -> tuple[W.WrittenLines, SiteKey]:
    """One more call, of these *texts*."""
    site = _site(63)
    return _written(more={site: list(texts)}), site


def test_what_the_texts_of_a_line_differ_in_is_not_known() -> None:
    written, site = _with("UPDATE tasks SET status=:status WHERE id=:id", "UPDATE tasks SET name=:status WHERE id=:id")
    assert _ask(written, _of(ONE, 50), _line(site, 100, "{':id': 7, ':status': 'x'}")).statement == ONE  # it may be a name
    written, site = _with("UPDATE tasks SET status=:b,name=:a WHERE id=:id", "UPDATE tasks SET status=:a,name=:b WHERE id=:id")
    assert _ask(written, _line(site, 100, "{':id': 7, ':a': 'done', ':b': 'x'}")).statement == site
    # two statements put aside, that one call runs
    first, other, run = _site(64), _site(65), _site(66)
    text = ["UPDATE tasks SET status=:status WHERE id=:id"]
    written = _written(more={first: text, other: text}, runs_at={first: run, other: run})
    assert _ask(written, _line(run, 100, "{':id': 7, ':status': 'done'}", at=MANY)) == W.UNREAD


def test_a_value_that_may_not_have_been_set_undoes_none() -> None:
    written = _written()
    (text,) = written._texts[OLD_ONE]
    line = _line(OLD_ONE, 100, "{':id': 7, ':oldStatus': 'x'}")
    assert _ask(written, _of(ONE, 50, "running"), line, value="running") == W.NO_LINE
    maybe = _written()
    maybe._texts[OLD_ONE] = [replace(text, sets=tuple(replace(one, may=True) for one in text.sets))]
    assert _ask(maybe, _of(ONE, 50, "running"), line, value="running").statement == ONE
    # a bind that is there was set, and an INSERT that left the column out gave it what the table gives
    maybe = _written()
    (text,) = maybe._texts[TWO]
    maybe._texts[TWO] = [replace(text, sets=tuple(replace(one, may=True) for one in text.sets))]
    assert _ask(maybe, _of(ONE, 50), _of(TWO, 100, "running")) == W.NO_LINE
    born = _site(68)
    made = _written(more={born: ["INSERT INTO s.tasks (id,status) VALUES (:id,'done')"]})
    (text,) = made._texts[born]
    made._texts[born] = [replace(text, sets=tuple(replace(one, may=one.kind == "literal") for one in text.sets))]
    assert _ask(made, _line(born, 100, "{':id': 7}"), value="running").statement == born


def test_a_bind_that_the_print_never_shows_is_not_one_left_out_as_none() -> None:
    written, site = _with("INSERT INTO tasks (id,status) VALUES (:id,:extraStatus)")
    assert _ask(written, _line(site, 100, "{':id': 7}")).statement == site
    written, site = _with("INSERT INTO tasks (id,status) VALUES (:id,:hadStatus)")
    assert _ask(written, _line(site, 100, "{':id': 7}")) == W.NO_LINE


def test_a_quote_in_a_written_text_is_one() -> None:
    written, site = _with("UPDATE tasks SET status='it''s' WHERE id=:id")
    assert _ask(written, _line(site, 100, "{':id': 7}"), value="it's").statement == site


def test_a_row_with_a_new_id_has_nothing_before_it() -> None:
    assert _ask(_written(), _of(ONE, 50), _of(MADE, 100)).statement == MADE
    assert _ask(_written(), _of(LATER, 50), _of(MADE, 100)).statement == MADE
    assert _ask(_written(born=()), _of(LATER, 50), _of(MADE, 100)) == W.TWO


def test_two_texts_that_take_the_row_from_two_tables_do_not_say_from_where() -> None:
    one = W._Line(AT, ONE, None, "insert", TASKS, True, None, frozenset({OLD}))
    ((got,), (same,)) = W.WrittenLines._one_of([one, replace(one, takes=frozenset({TASKS}))]), W.WrittenLines._one_of([one, one])  # type: ignore[misc]
    assert got.takes == frozenset() and same.takes == {OLD}


def test_a_row_copied_from_one_table_and_deleted_from_another_is_from_neither_for_sure() -> None:
    copied, away, too = _site(63), _site(64), _site(65)
    more = {copied: ["INSERT INTO s.tasksarchived (id,status) SELECT :id,status FROM s.tasks WHERE id=:id"],
            away: ["DELETE FROM s.tasks WHERE id=:id"], too: ["DELETE FROM s.tasksarchived WHERE id=:id"]}  # fmt: skip
    more[there := _site(66)] = ["UPDATE s.tasksarchived SET status=:status WHERE id=:id"]
    written = _written(more=more)

    def asked(gone: Any) -> Any:
        return _got(written, _of(MADE, 10, "running"), _of(TWO, 50), _line(there, 60, "{':id': 7, ':status': 'done'}"),
                    _line(gone, 99, "{':id': 7}", tran="move", ended=None), _line(copied, 100, "{':id': 7}", tran="move"), table=OLD)  # fmt: skip

    # copied with the row, the value is still TWO's
    assert asked(away).statement == TWO and asked(too).may == {TWO, there, copied}


def _filling(text: str, hides: bool = False) -> tuple[W.WrittenLines, SiteKey]:
    """A call whose *text* the code fills a column's name into, which the map says may be the asked one's."""
    call = _site(67)
    written = _written(more={call: [text]})
    written._writing |= {key for key in written.pin.writes.statements if key.site == call}
    for one in written.pin.cursor_prints.prints:
        object.__setattr__(one, "_keys", SimpleNamespace(hides=hides))
    return written, call


@pytest.mark.parametrize("text", [
    "UPDATE s.tasks SET {}=:{} WHERE id=:id", "UPDATE s.tasks SET name=:name, {} = :{} WHERE id=:id",
    "UPDATE s.tasks SET \ue000{}=:{},\ue001 WHERE id=:id", "UPDATE s.tasks SET a{}=:{},b{}=:b{} WHERE id=:id",
])  # fmt: skip
def test_a_column_whose_name_is_filled_in_is_set_to_no_value_that_no_such_bind_has(text: str) -> None:
    written, call = _filling(text)
    fixed = ", ':name': 'done'" if ":name" in text else ""
    wrote, other = (_line(call, 100, f"{{':id': 7{fixed}, ':x': '{one}'}}") for one in ("done", "running"))
    assert _ask(written, _of(ONE, 50, "running"), wrote).statement == call
    assert _ask(written, _of(ONE, 50), other).statement == ONE  # it may have left the column as it was
    assert _got(written, _of(ONE, 50, "running"), other) == W.Unnamed(W.NO_LINE, frozenset())
    assert _got(written, _of(ONE, 50), other, _of(TWO, 150)).may == {ONE, TWO}  # or not: TWO may have brought it back
    assert _got(written, _of(ONE, 50), wrote).statement == ONE  # over itself, if it did


@pytest.mark.parametrize("text, hides", [
    ("UPDATE s.tasks SET {}=CURRENT_DATE WHERE id=:id", False), ("UPDATE s.tasks SET {}={}+:{} WHERE id=:id", False),
    ("UPDATE s.tasks SET {}=:{} + 1 WHERE id=:id", False), ("UPDATE s.tasks SET {}=:{},{}=NULL WHERE id=:id", False),
    ("UPDATE s.tasks SET {}=:x WHERE id=:id", False), ("UPDATE s.tasks SET {}=:{} WHERE id=:id", True),
])  # fmt: skip
def test_a_filled_column_may_have_been_set_to_any_value_where_the_line_does_not_show_it(text: str, hides: bool) -> None:
    written, call = _filling(text, hides)
    line = _line(call, 100, "{':id': 7, ':x': 'running'}" if ":" in text.split("WHERE")[0] else "{':id': 7}")
    assert _ask(written, _of(ONE, 50, "running"), line).statement == call
    assert _got(written, _of(ONE, 50), line, _of(TWO, 150)).may == {ONE, TWO}


def test_a_value_that_is_not_told_from_the_asked_one_may_be_it() -> None:
    written, call = _filling("UPDATE s.tasks SET {}=:{} WHERE id=:id")
    assert _ask(written, _of(ONE, 50, "running"), _line(call, 100, "{':id': 7, ':x': 'don'}")).statement == call


def test_a_filled_column_that_the_map_does_not_give_the_asked_one_is_another() -> None:
    written, call = _filling("UPDATE s.tasks SET {}=:{} WHERE id=:id")
    written._writing = set()
    assert _ask(written, _of(ONE, 50, "running"), _line(call, 100, "{':id': 7, ':x': 'done'}")) == W.NO_LINE
