"""Which statement wrote a value, by the lines the cursor's own print left (writtenline): over real texts read by the map's
own reader, with the pin's views, the prints and the held lines faces.  What is asked most is that a line that may be
another statement's is never passed over."""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Sequence

import pytest

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import DefKey, Module, SiteKey, Span
from bamboo.codemap.core.prints import PrintKey
from bamboo.codemap.core.texts import match
from bamboo.codemap.panda.view import CursorPrint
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
SAID = (("the row said it", "assumed"),)


def _site(line: int, path: str = "pkg/m.py") -> SiteKey:
    return SiteKey(Span(Module(FIXTURE, path), line, 0, line, 1), "call")


ONE, TWO, OLD_ONE, MADE, LATER, MAYBE, OTHER = (_site(n) for n in range(10, 17))
PRINT, MANY, FAIL = (_site(n, "pkg/cursor.py") for n in (1, 2, 3))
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


#: what a line shows beside the places: the count and the binds
TEMPLATE = E.Template("fstring", (E.Literal("n="), E.Hole(E.Constant(1, "int")), E.Literal(" "), E.Hole(E.Constant(2, "int"))))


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
        return "id" in bind.lower() or "status" in bind.lower()


def _written(sure: Any = lambda text: True, prints: bool = True, whole: bool = True, runs_at: Any = None,
             more: Any = None) -> W.WrittenLines:  # fmt: skip
    """*more*: texts of more calls."""
    more = more or {}
    many = {MANY}
    found = [_Print(site, DefKey(M, f"Cursor.{name}"), 2, 1, 0, frozenset({FAIL}), site in many, (), None, sure)
             for site, name in ((PRINT, "execute"), (MANY, "executemany"))] if prints else []  # fmt: skip
    writes = [SimpleNamespace(statement="a text", site=site, runs_at=(runs_at or {}).get(site)) for site in (*TEXTS, *more)]
    writers = SimpleNamespace(writes=writes, statements_complete=whole, statements_assumed=(("every one", "assumed"),))
    runs = set((runs_at or {}).values())
    pin: Any = SimpleNamespace(
        columns_of=lambda attribute: (STATUS, K.ColumnKey(OLD, "status")),
        tables=[SimpleNamespace(name=name, rows_of="Spec", identity=("ID",)) for name in ("TASKS", "TASKSARCHIVED")],
        writes=SimpleNamespace(writers_of=lambda attribute: writers, statements=_texts(more)),
        cursor_prints=SimpleNamespace(prints=found, of=lambda site: [one for one in found if one.many == (site in runs)], hands_on=lambda file, line: file == "dumper.py"),
        caller_lines=SimpleNamespace(places_said=lambda placed: placed.places), statement_runs=frozenset({*TEXTS, *more, OTHER, *runs} - set(runs_at or {})),
        whole_where=lambda text: (), asked_rows=SimpleNamespace(of=lambda site: SimpleNamespace(
            columns=(), whole=False, unique=False, premises=())),
        flow=SimpleNamespace(statement_of=lambda span: _at(span)))  # fmt: skip
    return W.WrittenLines(pin, SimpleNamespace(owner=SimpleNamespace(qualname="pkg.Spec")))


def _at(span: Span) -> SiteKey:
    return SiteKey(span, "call")


def _line(site: Any, second: float, binds: str, rows: str = "1", places: Any = None, at: SiteKey = PRINT, **more: Any) -> Any:
    key = PrintKey(at, None, 0)
    where = {2: Place("m.py", site.span.line, "f"), 3: Place("m.py", 1, "g")} if places is None else places
    placed = _Placed(SimpleNamespace(key=key), TEMPLATE, match(TEMPLATE, f"n={rows} {binds}", key), frozenset(), where)
    return SimpleNamespace(sites=frozenset({at}), placed=(placed,), removed=(("placed", "assumed"),),
                           record=SimpleNamespace(time=AT + datetime.timedelta(seconds=second)), **more)  # fmt: skip


class _Lines:
    """HeldLines' face."""

    identity = (ID,)

    def __init__(self, lines: Sequence[Any], failed: Sequence[float] = ()) -> None:
        self._lines, self._failed = lines, [SimpleNamespace(time=AT + datetime.timedelta(seconds=one)) for one in failed]
        self.laid = SimpleNamespace(value=lambda column: SimpleNamespace(value=7))

    def at(self, sites: Any) -> list[Any]:
        return [one for one in self._lines if not one.sites.isdisjoint(sites)]

    def standing(self, sites: Any) -> list[Any]:
        return self._failed if FAIL in sites else []


def _ask(written: W.WrittenLines, *lines: Any, **more: Any) -> Any:
    """The answer, by its words alone where no statement is named."""
    got = _got(written, *lines, **more)
    return got.why if isinstance(got, W.Unnamed) else got


def _got(written: W.WrittenLines, *lines: Any, value: str = "done", first: float = 100, said: Any = None, failed: Sequence[float] = (),
         cannot: Any = None, gaps: Sequence[str] = (), others: Any = None) -> Any:  # fmt: skip
    return written.of(value, _Lines(lines, failed), SINCE, (AT + datetime.timedelta(seconds=first), said),  # type: ignore[arg-type]
                      AT + datetime.timedelta(seconds=600), SKEW, cannot or {}, lambda prints, until: (gaps, (("held", "assumed"),)), others)


def _of(site: Any, second: float, value: Any = "done", row: int = 7, **more: Any) -> Any:
    """A line of the statement at *site* that wrote *value*, by the bind its text takes it from."""
    bind = {ONE: ":status", TWO: ":newStatus", MADE: ":statusBorn", LATER: ":statusOld", MAYBE: ":statusTo", OLD_ONE: ":oldStatus"}[site]
    return _line(site, second, repr({bind: value, ":newID" if site is MADE else ":id": row}), **more)


def test_the_one_statement_whose_lines_may_have_written_the_value_wrote_it() -> None:
    got = _ask(_written(), _of(ONE, 10, "running"), _of(TWO, 100), _of(TWO, 200))
    assert isinstance(got, W.Wrote) and (got.statement, got.lines, got.at_first) == (TWO, 2, False)
    # what it rests on: since when, that the writers are every one, the cursor's class, the lines held and placed
    assert {("the row before", "assumed"), ("every one", "assumed"), W.RUNS_ONLY, ("held", "assumed"),
            ("placed", "assumed")} == set(got.rests)  # fmt: skip
    for site in (MADE, LATER, MAYBE):
        assert _ask(_written(), _of(site, 100)).statement == site


@pytest.mark.parametrize("line", [
    _of(ONE, 90, rows="0"), _of(ONE, 90, "running"), _of(ONE, 90, row=8), _of(ONE, -6),
    _line(OTHER, 90, "{':status': 'done', ':id': 7}"),  # it writes the attribute of no row
    _line(MAYBE, 90, "{':statusHad': 'done', ':id': 7}"),  # the text that sets it not
], ids=["no-row", "another-value", "another-row", "before", "no-writer", "a-text-that-sets-it-not"])
def test_a_line_that_surely_wrote_no_such_value_is_passed_over(line: Any) -> None:
    assert _ask(_written(), line, _of(TWO, 100)).statement == TWO
    assert _ask(_written(), line) == W.NO_LINE


@pytest.mark.parametrize("line, why", [
    (_of(ONE, 90), W.TWO), (_of(ONE, -4), W.TWO), (_of(ONE, 300), W.TWO),
    (_of(OLD_ONE, 90, "ready"), W.TWO),  # the status it shows is the one before: what it wrote is not seen
    (_of(ONE, 90, rows="None"), W.TWO), (_of(ONE, 90, rows="-1"), W.TWO),
    (_line(ONE, 90, "{':status': 'do"), W.UNREAD), (_line(ONE, 90, "{':status': 'done', ':id': None}"), W.UNREAD),
    (_line(ONE, 90, "{':status': 'done'}"), W.UNREAD), (_line(ONE, 90, "{':id': 7, ':aStatus': 'done'}"), W.UNREAD),
    (_line(ONE, 90, "{':status': 'done', ':id': 7, ':subStatus': 1}"), W.UNREAD),
    (_line(None, 90, "{':status': 'done', ':id': 7}", places={2: Place("m.py", 99, "f"), 3: Place("m.py", 1, "g")}), W.UNREAD),
    (_line(None, 90, "{':status': 'done', ':id': 7}", places={}), W.UNREAD),
], ids=["another", "just-before", "later", "old-value", "no-count", "count-not-said", "cut", "no-id", "id-not-shown", "of-no-text",
        "one-bind-more",         "no-call-there", "no-place"])  # fmt: skip
def test_a_line_that_may_have_written_it_leaves_no_name(line: Any, why: str) -> None:
    assert _ask(_written(), line, _of(TWO, 100)) == why


def test_a_line_that_shows_the_old_value_alone_names_its_statement() -> None:
    assert _ask(_written(), _of(OLD_ONE, 90, "ready")).statement == OLD_ONE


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
    assert written.why is None and _ask(written, line).statement == LATER
    assert _ask(written, _line(LATER, 100, "{':id': 7, ':statusOld': 'done'}")) == W.UNREAD  # nothing runs there


def test_where_the_row_said_the_value_what_came_later_is_passed_over() -> None:
    """Rule 4: the stay's first row was made at 100, when the row said the value."""
    lines = [_of(ONE, 90), _of(TWO, 300)]
    got = _ask(_written(), *lines, said=SAID)
    assert (got.statement, got.at_first, got.lines) == (ONE, True, 1) and SAID[0] in got.rests
    assert _ask(_written(), *lines) == W.TWO  # it is not known to have
    # a line within the skew of the row stands on both sides
    assert _ask(_written(), _of(ONE, 90), _of(TWO, 104), said=SAID) == W.TWO
    assert _ask(_written(), _of(ONE, 90), _of(TWO, 106), said=SAID).statement == ONE
    for second in (200, 96, 104):  # the row may have left the value and come back
        assert _ask(_written(), *lines, _of(ONE, second, "running"), said=SAID) == W.TWO
    assert _ask(_written(), *lines, _of(ONE, 94, "running"), said=SAID).statement == ONE
    # one whose value is not seen may have written another
    assert _ask(_written(), *lines, _of(OLD_ONE, 200, "done"), said=SAID) == W.TWO
    # a statement that may leave no line may have written another
    unsure = _written(sure=lambda text: "tasksarchived" not in text)
    assert _ask(unsure, *lines, said=SAID, others=((ONE, TWO), ())) == W.TWO
    # all that is left is after it: none may have written what the row said then
    assert _ask(_written(), _of(ONE, 200), _of(TWO, 300), said=SAID) == W.NO_LINE


def test_nothing_is_named_where_a_line_may_be_missing() -> None:
    line = _of(TWO, 100)
    assert _ask(_written(), line, gaps=("a file is not read",)) == "a file is not read"
    assert _ask(_written(), line, failed=[50]) == W.FAILED and _ask(_written(), line, failed=[-4]) == W.FAILED
    assert _ask(_written(), line, failed=[-6]).statement == TWO
    assert _ask(_written(), line, cannot={TWO: ()}) == W.RULED_OUT


def test_the_statements_whose_lines_may_have_written_it_are_told() -> None:
    lines = [_of(ONE, 90), _of(TWO, 100), _of(LATER, 100, "running")]
    assert _got(_written(), *lines) == W.Unnamed(W.TWO, frozenset({ONE, TWO}))  # type: ignore[arg-type]
    assert _got(_written(), *lines, cannot={ONE: ()}) == W.Unnamed(W.TWO, frozenset({TWO}))  # type: ignore[arg-type]
    assert _got(_written(), lines[1], cannot={TWO: ()}) == W.Unnamed(W.RULED_OUT, frozenset())
    assert _got(_written(), lines[2]) == W.Unnamed(W.NO_LINE, frozenset())


def test_the_code_says_whether_every_write_leaves_a_line() -> None:
    assert _written().why is None
    assert _written(prints=False).why == W.NO_PRINT and _written(prints=False).looked_for() == ()
    assert _written(whole=False).why == W.NOT_LISTED
    assert _ask(_written(whole=False), _of(TWO, 100)) == W.NOT_LISTED  # a statement not known may have written it
    assert _written().unsure == frozenset()
    assert _written(sure=lambda text: "tasksarchived" not in text).unsure == {LATER}
    # it leaves one that names no row
    for text in ("UPDATE s.tasks SET status=:status WHERE name=:name", "INSERT INTO s.tasks (id,status) VALUES (seq.nextval,:status)",
                 "INSERT INTO s.tasks (id,status) VALUES (seq.nextval,:status) RETURNING name INTO :newID"):  # fmt: skip
        assert _written(more={_site(40): (text,)}).unsure == {_site(40)}
    # a text that writes it not need leave none
    assert _written(sure=lambda text: "SET name" not in text).unsure == frozenset()


def test_a_statement_that_may_leave_no_line_has_to_be_away_by_what_else_is_known() -> None:
    written, line = _written(sure=lambda text: "tasksarchived" not in text), _of(TWO, 100)
    away = (("its other prints", "assumed"),)
    where = f"{W.NO_LINE_SURE}: {LATER.span.module.path}:{LATER.span.line}"
    assert _ask(written, line) == where == _ask(written, line, others=((TWO, LATER), away))
    got = _ask(written, line, others=((TWO, ONE), away))
    assert got.statement == TWO and away[0] in got.rests
    # or it can write no such value
    got = _ask(written, line, cannot={LATER: away})
    assert got.statement == TWO and away[0] in got.rests
    assert away[0] not in _ask(_written(), line, others=((TWO, ONE), away)).rests  # nothing rests on it where none is unsure


def test_the_lines_are_asked_for_by_the_binds_that_name_the_row_and_the_failures_by_their_text() -> None:
    (wanted,) = _written().looked_for()
    assert dict(wanted.binds) == dict.fromkeys((PRINT, MANY), (":id", ":newID")) and wanted.plain == {FAIL}
