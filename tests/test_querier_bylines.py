"""Who made a column say V by the cursor's lines alone (bamboo.querier.bylines): what is asked in each round, what the
reading is handed, and what the answer rests on.  What the lines say is a face here (writtenline has its own tests)."""

from __future__ import annotations

import datetime
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.sql import keys as K
from bamboo.querier import bylines as L
from bamboo.querier.bringer import BESIDE
from bamboo.querier.writtenline import Since, Unnamed, Wrote

AT = datetime.datetime(2026, 12, 10, 12)
HOUR, DAY, SKEW = datetime.timedelta(hours=1), datetime.timedelta(days=1), datetime.timedelta(seconds=5)
T, LOG = K.TableKey("t"), K.TableKey("log")
BORN, CHANGED = K.ColumnKey(T, "born"), K.ColumnKey(T, "changed")
KEYS = (("one row", "assumed"),)
NEVER: Any = lambda value: {f"never {value}": ()}  # noqa: E731
END = AT + HOUR + SKEW


def _write(column: K.ColumnKey, kind: str = "insert", clock: Optional[str] = "db", statement: Any = "text", offset: Any = None) -> Any:
    return SimpleNamespace(kind=kind, statement=statement, table=column.table, columns=(column,), value=SimpleNamespace(clock=clock, offset=offset))


def _pin(*writes: Any) -> Any:
    return SimpleNamespace(columns_of=lambda attribute: [K.ColumnKey(T, attribute)], writes=SimpleNamespace(writes=writes))


def _row(times: Any = None, history: Sequence[datetime.datetime] = (AT,), values: Sequence[Any] = (7,), table: Optional[str] = "T") -> L.Row:
    identity = [K.ColumnKey(T, f"id{n}") for n in range(len(values))]
    laid = {column: None if value is None else SimpleNamespace(value=value) for column, value in zip(identity, values, strict=True)}
    question: Any = SimpleNamespace(value="done")
    return L.Row(question, SimpleNamespace(table=table), SimpleNamespace(rows=[SimpleNamespace(time=one) for one in history]),  # type: ignore[arg-type]
                 identity, SimpleNamespace(value=laid.get), KEYS, (times or {}).get, AT + HOUR)  # fmt: skip


def test_a_row_was_made_by_the_earliest_of_its_history_and_the_times_its_insert_gave() -> None:
    born = L.Born(_pin(_write(BORN)), "status")
    assert born.of(_row()) == AT == born.of(_row({BORN: AT + HOUR}))
    assert born.of(_row({BORN: AT - HOUR})) == AT - HOUR == born.of(_row({BORN: AT - HOUR}, ()))
    assert born.of(_row(history=())) is None
    for other in (_write(CHANGED, kind="update"), _write(CHANGED, clock=None), _write(CHANGED, clock="process"), _write(CHANGED, statement=None),
                  _write(CHANGED, offset=5), _write(K.ColumnKey(LOG, "changed"))):  # fmt: skip
        assert L.Born(_pin(other), "status").of(_row(dict.fromkeys(other.columns, AT - HOUR))) == AT


def test_a_row_has_one_id_where_one_column_tells_it() -> None:
    assert _row().id == "7" and _row(values=(None,)).id is None and _row(values=(7, 8)).id is None
    assert L.table_of(_row()) == T and L.table_of(_row(table=None)) is None


class Face:
    """The parts a ByLines uses, each telling what it was handed; *got*: what the lines are read as."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, got: Any = "no line", why: Optional[str] = None, stands_from: datetime.datetime = AT - 9 * DAY) -> None:
        self.asked: list[Any] = []
        self.read: list[Any] = []
        self.reading: Any = None
        self.missing: Any = None

        def of(*handed: Any) -> Any:
            *self.reading, self.missing = handed
            return got

        def stay_asks(pin: Any, wanted: Any, row: str, start: Any, end: Any) -> Any:
            self.asked.append((wanted, row, start, end))
            return SimpleNamespace(answered=lambda read: {k: v for k, v in read.items() if k.startswith(wanted[:4])},
                                   covered=lambda read: f"covered by {sorted(read)}")

        def held(pin: Any, records: Any, identity: Any, values: Any, until: Any) -> Any:
            self.read.append((dict(records), until))
            return SimpleNamespace(lines=list(records))

        written = SimpleNamespace(pin="pin", why=why, looked_for=lambda cannot: f"rows but {sorted(cannot)}", of=of,
                                  ends_looked_for=lambda lines, since: f"ends of {sorted(lines.lines)}")  # fmt: skip
        monkeypatch.setattr(L, "WrittenLines", lambda pin, attribute: written)
        monkeypatch.setattr(L, "stay_asks", stay_asks)
        monkeypatch.setattr(L, "HeldLines", held)
        self.way = L.ByLines(_pin(_write(BORN)), "frozen", L.Born(_pin(_write(BORN)), "status"), SKEW, stands_from)


READ: Any = {"rows-1": "a write", "ends-1": "an end", "else": "of another"}


def test_the_lines_are_asked_for_from_before_the_row_was_made_and_then_how_they_ended(monkeypatch: pytest.MonkeyPatch) -> None:
    face = Face(monkeypatch)
    asks: Any = face.way.asks(_row(), NEVER)
    assert face.asked == [("rows but ['never done']", "7", AT - DAY, END)] and asks.covered({}) == "covered by []"
    face.way.more(_row(), READ, NEVER)
    assert face.asked[-1] == ("ends of ['rows-1']", "", AT - DAY, END) and face.read == [({"rows-1": "a write"}, END)]


@pytest.mark.parametrize("face, row, why", [
    ({"why": "no print"}, {}, "no print"), ({}, {"history": ()}, L.NOT_KNOWN_WHEN), ({"stands_from": AT - HOUR}, {}, L.BEFORE_THE_CODE),
    ({}, {"values": (None,)}, L.NO_ID),
])  # fmt: skip
def test_what_cannot_be_asked_is_told_in_each_step(monkeypatch: pytest.MonkeyPatch, face: Any, row: Any, why: str) -> None:
    way = Face(monkeypatch, **face).way
    assert way.asks(_row(**row), NEVER) == way.more(_row(**row), READ, NEVER) == way.of(_row(**row), READ, NEVER) == why


def test_what_the_lines_name_is_told_with_all_it_rests_on(monkeypatch: pytest.MonkeyPatch) -> None:
    statement: Any = "the statement"
    face = Face(monkeypatch, Wrote(statement, 2, (("the print", "assumed"),)))
    got = face.way.of(_row(), READ, NEVER)
    assert isinstance(got, L.NamedByLines) and (got.statement, got.lines, got.since) == (statement, 2, AT - DAY)
    assert got.rests == tuple(dict.fromkeys((("the print", "assumed"), *KEYS, *BESIDE)))
    value, lines, since, table, until, skew, cannot = face.reading
    assert (value, lines.lines, since, table, until, skew, cannot) == ("done", ["rows-1", "ends-1"], Since(AT), T, AT + HOUR, SKEW, {"never done": ()})
    # why a line may be missing is asked of the time from before the row was made, by what the first round covers
    monkeypatch.setattr(L, "gaps_of", lambda pin, prints, covered, span: (prints, covered, span))
    assert face.missing("prints", AT) == ("prints", "covered by ['else', 'ends-1', 'rows-1']", (AT - DAY, AT))


@pytest.mark.parametrize("said", ["no line", Unnamed("two may have", frozenset({"a", "b"}))], ids=["no-line", "two"])  # type: ignore[arg-type]
def test_what_names_none_is_told_as_it_is(monkeypatch: pytest.MonkeyPatch, said: Any) -> None:
    got: Any = Face(monkeypatch, said).way.of(_row(), {"rows-1": READ["rows-1"]}, NEVER)
    assert (got.written, got.statement, got.rests, got.lines) == (said, None, (), 1)


def test_a_print_whose_files_are_not_known_or_not_covered_may_lack_a_line(monkeypatch: pytest.MonkeyPatch) -> None:
    span = AT, AT + HOUR
    said = {"known": (("a gap", "a gap"), ()), "whole": ((), (("kept", "assumed"),))}

    def of_print(site: Any, landing: str, covered: Any, how: Any) -> Any:
        assert (covered, how) == ("covered", "how")
        return SimpleNamespace(left_none=lambda asked: said[landing] if asked == span else None)

    def site(name: str, line: int) -> Any:
        return SimpleNamespace(name=name, span=SimpleNamespace(module=SimpleNamespace(path="m.py"), line=line, col=0))

    monkeypatch.setattr(L, "landing_of", lambda pin, one: None if one.name == "none" else (one.name, "how"))
    monkeypatch.setattr(L, "Expected", SimpleNamespace(of_print=of_print))
    pin: Any = None
    prints: Any = [site("whole", 1), site("known", 2), site("none", 3)]
    assert L.gaps_of(pin, prints, "covered", span) == (("a gap", f"{L.FILES_HOW}: none"), [("kept", "assumed")])  # type: ignore[arg-type]
    assert L.gaps_of(pin, prints[:1], "covered", span)[0] == ()  # type: ignore[arg-type]
