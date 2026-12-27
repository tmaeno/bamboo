"""The asks of a stay and what their answers searched (bamboo.querier.stayask, design 3.15.143), over faces of the prints;
the answers are read by the real reader of records."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import Module, SiteKey, Span
from bamboo.querier import ran as R
from bamboo.querier import stayask as S
from bamboo.querier.assumed import ID_DIGITS
from bamboo.querier.logrecords import read_records
from bamboo.querier.targetholds import Wanted
from bamboo.scripts.panda.fieldtest import record as H
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")
T0, T1 = datetime.datetime(2026, 12, 1, 9, 0, 0, 5), datetime.datetime(2026, 12, 1, 12)
WINDOW = ["2026-12-01 09:00:00", "2026-12-01 12:00:00"]
ID, OTHER = E.Hole(E.Constant(1, "int")), E.Hole(E.Constant(2, "int"))
HOLDS: Any = "the value"


def _site(line: int) -> SiteKey:
    return SiteKey(Span(M, line, 0, line, 1), "call")


ONE, TWO, THREE, FOUR = (_site(n) for n in range(1, 5))


def _said(*parts: Any, prefix: Any = ()) -> Any:
    """A record of a log call: its message's *parts*, texts and holes, and its logger's *prefix*."""
    def read(each: Any) -> tuple[Any, ...]:
        return tuple(E.Literal(one) if isinstance(one, str) else one for one in each)

    return SimpleNamespace(template=E.Template("fstring", read(parts), None, read(prefix)))


START = _said("start", prefix=("f < id=", ID, " > "))


@pytest.fixture
def pin(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Prints by site, each in one file for each of two names its logger may have."""
    records = {ONE: [START], TWO: [_said("done ", OTHER, prefix=("g < id=", ID, " > "))], THREE: [_said("id=", ID)],
               FOUR: [_said(OTHER)]}  # fmt: skip
    files: dict[SiteKey, Any] = {site: ({"a": (SimpleNamespace(file="a.log"),), "b": (SimpleNamespace(file="b.log"),)}, ())
                                 for site in records}  # fmt: skip
    monkeypatch.setattr(S, "landing_of", lambda pin, site: files[site])
    monkeypatch.setattr(S, "value_holes", lambda one, holds, column: [
        part for part in (*one.template.prefix, *one.template.parts) if part is ID])  # fmt: skip
    return SimpleNamespace(logs=SimpleNamespace(records=records), files=files)


def _want(*sites: SiteKey, needed: bool = True, binds: Optional[dict[SiteKey, tuple[str, ...]]] = None) -> Wanted:
    return Wanted(dict.fromkeys(sites, (HOLDS,)), binds or {}, needed)


def _asks(pin: Any, *wanted: Wanted) -> S.StayAsks:
    return S.stay_asks(pin, wanted, "7", T0, T1)


def test_each_text_has_an_ask_of_its_own_in_each_file_the_line_may_be_in(pin: Any, tmp_path: Path) -> None:
    got = _asks(pin, _want(ONE, TWO))
    assert got.texts == {ONE: ("f < id=7",), TWO: ("g < id=7",)} and got.not_asked == ()
    assert got.files == dict.fromkeys((ONE, TWO), ("a.log", "b.log"))
    assert set(got.asks) == {(text, file) for text in ("f < id=7", "g < id=7") for file in ("a.log", "b.log")}
    assert got.asks["f < id=7", "b.log"] == {
        "name": "b.log", "service": "unsettled", "machine": None, "strings": ["f < id=7"], "window": WINDOW,
        "whole_records": True}  # fmt: skip
    # as the harness reads them
    path = tmp_path / "asks.jsonl"
    path.write_text("".join(json.dumps({"ask": body, "step": "s", "why": "w"}) + "\n" for body in got.asks.values()))
    assert [one["ask"] for one in H.read_asks(path)] == list(got.asks.values())


def test_a_print_that_shows_a_statements_binds_is_asked_for_by_the_id_under_its_bind(pin: Any) -> None:
    got = _asks(pin, _want(binds={FOUR: (":id",)}), _want(ONE, FOUR))
    assert got.texts == {FOUR: ("':id': 7", "':id': '7"), ONE: ("f < id=7",)}
    both = _asks(pin, _want(ONE, binds={ONE: (":id", ":key")}))
    assert both.texts == {ONE: ("':id': 7", "':id': '7", "':key': 7", "':key': '7", "f < id=7")}


def test_a_print_with_no_text_of_the_row_or_no_known_files_is_not_asked_for(pin: Any) -> None:
    pin.files[ONE] = None
    pin.logs.records[TWO].append(_said("done"))  # through another logger its line shows no id
    got = _asks(pin, _want(ONE, TWO, THREE, FOUR))
    assert got.not_asked == (ONE, TWO, FOUR) and set(got.texts) == {THREE} == set(got.files)


def test_a_text_that_stands_within_anothers_is_asked_by_only_where_it_is_needed(pin: Any) -> None:
    """_check_task_with_unprocessed_inputs: "jediTaskID=<id>" stands in the lines of nearly every def."""
    got = _asks(pin, _want(ONE), _want(TWO, THREE, needed=False))
    assert got.not_asked == (TWO, THREE) and set(got.texts) == {ONE}  # its other prints go with it
    assert set(_asks(pin, _want(ONE), _want(THREE)).texts) == {ONE, THREE}
    assert set(_asks(pin, _want(ONE), _want(TWO, needed=False)).texts) == {ONE, TWO}
    # one that another reading needs is asked for
    kept = _asks(pin, _want(ONE, TWO), _want(TWO, THREE, needed=False))
    assert set(kept.texts) == {ONE, TWO} and kept.not_asked == (THREE,)


def _answer(at: Path, asks: S.StayAsks, silent: Any = (), left_out: Any = (), short: Any = ()) -> Any:
    """A round's records of *asks*: one machine whose file covers the window; *silent*, *left_out*, *short*: the texts for
    which no machine speaks, that have no record, and whose file ends early."""
    lines = []
    for (text, _file), body in asks.asks.items():
        ends = "2026-12-01 10:00:00" if text in short else "2026-12-01 13:00:00"
        file = {"file": body["name"], "status": "answered", "truncated": False, "covers": ["2026-12-01 08:00:00", ends],
                "covers_from": "mtime", "covers_to": "rotation",
                "records": [{"offset": 1, "lines": [f"2026-12-01 09:30:00,000 x: DEBUG    {text}"], "cut": False}]}
        machines = {} if text in silent else {"m1": {"status": "listed", "files": [file]}}
        if text not in left_out:
            lines.append(json.dumps({"ask": body, "round": 1, "machines": machines}))
    at.mkdir()
    (at / "records-r1.jsonl").write_text("\n".join([*lines, json.dumps({"ask": {"name": "z.log"}, "round": 1})]) + "\n")
    return read_records(at)


def test_what_was_searched_is_told_print_by_print_of_all_its_texts(pin: Any, tmp_path: Path) -> None:
    asks = _asks(pin, _want(ONE, TWO, binds={ONE: (":id",)}))
    read = _answer(tmp_path / "whole", asks)
    whole = asks.covered(read)
    assert set(whole) == {ONE, TWO} and set(whole[ONE]) == {"a.log", "b.log"}
    assert [one.string for one in whole[ONE]["a.log"]] == ["':id': 7", "':id': '7", "f < id=7"]
    assert all(one.premises == ("host-clocks-in-step", S.LOG_CLOCK, ID_DIGITS) for one in whole[ONE]["a.log"])
    assert len(asks.answered(read)) == len(asks.asks) == len(read) - 1  # another ask's record is none of them

    def gaps(**more: Any) -> dict[SiteKey, tuple[str, ...]]:
        covered = asks.covered(_answer(tmp_path / next(iter(more)), asks, **more))
        files = {"a": (SimpleNamespace(file="a.log", landing=()),)}
        return {site: R.Expected.of_print(site, files, covered, ()).left_none((T0, T1))[0] for site in (ONE, TWO)}

    # what one text lacks is told of the prints that have it, and of no other
    assert gaps(left_out=["':id': '7"]) == {ONE: (f"{R.NOT_ASKED}: a.log",), TWO: ()}
    assert gaps(silent=["':id': '7"]) == {ONE: (f"a.log: {R.NO_MACHINE}",), TWO: ()}
    short = gaps(short=["g < id=7"])
    assert short[ONE] == () and short[TWO] and all(one.startswith("a.log: m1: ") for one in short[TWO])


def test_a_print_that_names_no_row_is_asked_for_by_the_text_it_begins_with(pin: Any) -> None:
    pin.logs.records[THREE], pin.logs.records[FOUR] = [_said("failed to tell: ", OTHER)], [_said(OTHER, " failed")]
    got = _asks(pin, _want(ONE), Wanted({}, {}, plain=frozenset({THREE, FOUR})))
    assert got.texts == {ONE: ("f < id=7",), THREE: ("failed to tell:",)} and got.not_asked == (FOUR,)
    # two texts of one print: neither is on every line of it
    pin.logs.records[THREE] += [_said("other")]
    assert THREE in _asks(pin, Wanted({}, {}, plain=frozenset({THREE}))).not_asked


def test_a_reading_may_give_more_texts_a_line_holds_in_place_of_the_id(pin: Any) -> None:
    got = _asks(pin, Wanted({ONE: (HOLDS,)}, {}, texts={ONE: ("f:m.py:7",), FOUR: ("of all rows",)}))
    assert got.texts == {ONE: ("f < id=7", "f:m.py:7"), FOUR: ("of all rows",)} and got.not_asked == ()
    assert {file for text, file in got.asks if text == "of all rows"} == {"a.log", "b.log"}
