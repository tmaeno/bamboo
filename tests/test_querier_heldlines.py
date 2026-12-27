"""A case's held lines, placed and tied (design 3.15.132, (c)): on the map's real print, Logger and line-form records
cut from a dump, through the pin's views as the run will ask them."""

from __future__ import annotations

import datetime
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core import census as C
from bamboo.codemap.core.instancestores import NONE as NO_INSTANCES
from bamboo.codemap.core.models import KEYS_SCHEMA, MapFragment
from bamboo.codemap.panda import censusbuild as CB
from bamboo.codemap.sql.keys import ColumnKey, TableKey
from bamboo.querier import logrecords as L
from bamboo.querier import place as P
from bamboo.querier import ran as R
from bamboo.querier.heldlines import HeldLines
from bamboo.querier.laidrows import KeyValues
from bamboo.querier.pinviews import PinViews

REAL = json.loads((Path(__file__).parent / "fixtures" / "querier_wiring_std13s.json").read_text())
LOG = "panda-DBProxy.log"
ID = ColumnKey(TableKey("jedi_tasks"), "jeditaskid")


@pytest.fixture(scope="module")
def pin() -> PinViews:
    stamps = CB.stamps((), (), True, (), (), (), (), (), (), (), nonlocal_stores=(), level_names=(),
                       instances=NO_INSTANCES, write_premises=(), handlers=None, sources=None)  # fmt: skip
    return PinViews(MapFragment(map_id="panda", derived_from="source-root:/pin", keys_schema=KEYS_SCHEMA,
                                censuses=[C.census_json(one) for one in stamps], print_sites=REAL["print_sites"],
                                loggers=REAL["loggers"], handed_loggers=REAL["handed_loggers"],
                                hand_ins=REAL["hand_ins"]), Path("/pin"))  # fmt: skip


def _head(second: int, message: str) -> str:
    return f"2026-12-19 17:13:{second:02d},183 panda.log.DBProxy: INFO     {message}"


def _ask(*records: tuple[int, list[str]], machine: str = "m1", cut: bool = False, string: str = "x") -> L.RecordLine:
    """One ask's record: each of *records* an offset and its lines."""
    ask = {"machine": None, "name": LOG, "service": "server", "strings": [string], "whole_records": True,
           "window": ["2026-12-19 17:00:00", "2026-12-19 18:00:00"]}  # fmt: skip
    files = [{"file": LOG, "status": "answered", "truncated": False, "fragments": 0,
              "records": [{"offset": at, "head": True, "lines": lines, "cut": cut} for at, lines in records]}]
    return L.RecordLine(L.Token("q0", 1, "records-r1.jsonl", 1),
                        {"ask": ask, "round": 1, "machines": {machine: {"status": "listed", "files": files}}})


def _laid(value: Any) -> KeyValues:
    return KeyValues({} if value is None else {ID: SimpleNamespace(value=value)})  # type: ignore[dict-item]


def _held(pin: PinViews, *asks: L.RecordLine, value: Any = 7) -> HeldLines:
    return HeldLines(pin, {str(number): one for number, one in enumerate(asks)}, [ID], _laid(value))


def _heads(records: Any) -> list[str]:
    return [one.head.split("     ", 1)[1] for one in records]


# --- which lines are asked about --------------------------------------------------------------------------------------


def test_a_line_is_asked_about_where_its_text_holds_the_id(pin: PinViews) -> None:
    got = _held(pin, _ask((1, [_head(1, "<jediTaskID=7> done")]), (2, [_head(2, "<jediTaskID=8> done")]),
                          (3, [_head(3, "start"), "  File x", "KeyError: 7"])))  # fmt: skip
    assert _heads(got.lines) == ["<jediTaskID=7> done", "start"]
    assert _heads(got.without_id) == ["<jediTaskID=8> done"] and got.no_time == 0  # its stamp has a 7: not printed


def test_an_id_inside_a_longer_number_is_kept_here_and_refused_by_the_tie(pin: PinViews) -> None:
    """R1823 1: the filter is implied by the tie's own rule, which compares what a hole printed, whole."""
    got = _held(pin, _ask((1, [_head(1, "<jediTaskID=17> done")])))
    (one,) = got.held()
    assert _heads(got.lines) == ["<jediTaskID=17> done"] and one.placed != ()

    def tied(value: Any) -> P.Tie:
        return P.tie(one.record, one.placed, [ID], _laid(value), lambda *_: (), key_premises=())

    assert (tied(7).tied, tied(7).why) == (False, P.NOT_COVERED) and tied(17).tied


@pytest.mark.parametrize("value", [True, 7.0, None])
def test_an_id_no_prints_text_is_known_for_drops_no_line(pin: PinViews, value: Any) -> None:
    got = _held(pin, _ask((1, [_head(1, "<jediTaskID=7> done")]), (2, [_head(2, "other")])), value=value)
    assert len(got.lines) == 2 and got.without_id == ()


def test_a_record_brought_back_twice_is_read_once_whole_where_it_can_be(pin: PinViews) -> None:
    whole, short = [_head(1, "7 a"), "more"], [_head(1, "7 a")]
    for asks in ((_ask((1, short), cut=True), _ask((1, whole), string="y")),
                 (_ask((1, whole), string="y"), _ask((1, short), cut=True))):  # fmt: skip
        (one,) = _held(pin, *asks).lines
        assert one.continuation == ("more",) and not one.cut
    # another machine's file of the name, or another offset, is another record
    assert len(_held(pin, _ask((1, whole)), _ask((1, whole), machine="m2")).lines) == 2
    assert len(_held(pin, _ask((1, whole), (90, whole))).lines) == 2


def test_a_line_printed_after_the_row_was_fetched_is_as_if_no_ask_had_brought_it(pin: PinViews) -> None:
    """A round reads each log ten minutes past the end of its windows."""
    asks = {"0": _ask((1, [_head(1, "7 a")]), (2, [_head(3, "7 b")]), (3, [_head(4, "7 c")]), (4, [_head(5, "8 d")]), (5, ["7 e"]))}
    until = datetime.datetime(2026, 12, 19, 17, 13, 3, 183_000)
    got = HeldLines(pin, asks, [ID], _laid(7), until)
    assert _heads(got.lines) == ["7 a", "7 b"] and got.without_id == () and got.no_time == 1
    every = HeldLines(pin, asks, [ID], _laid(7))
    assert _heads(every.lines) == ["7 a", "7 b", "7 c"] and _heads(every.without_id) == ["8 d"]


def test_a_record_with_no_time_is_counted_and_not_read(pin: PinViews) -> None:
    got = _held(pin, _ask((1, ["7 with no stamp"]), (2, [_head(2, "7 b")])))
    assert (_heads(got.lines), got.without_id, got.no_time) == (["7 b"], (), 1)


# --- placed once, at every print it may come from ---------------------------------------------------------------------


def test_a_line_is_placed_once_with_what_the_other_prints_removal_rests_on(
        pin: PinViews, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    from bamboo.querier import heldlines

    monkeypatch.setattr(HeldLines, "_not_named_otherwise", lambda self, found, removed: (
        removed.append(("name", None)), found)[1])

    calls: list[Any] = []

    def placings(record: L.Record, found: Any, *args: Any, **more: Any) -> tuple[()]:
        calls.append((record.offset, sorted(more)))
        more["removed"].append(("late", None))
        return ()

    def candidates(record: L.Record, prints: Any, *args: Any, **more: Any) -> tuple[()]:
        more["removed"] += [("named", None), ("filed", None)]
        return ()

    monkeypatch.setattr(heldlines, "placings", placings)
    monkeypatch.setattr(heldlines, "candidates", candidates)
    monkeypatch.setattr(P.PrintIndex, "removed", lambda self, record: [("pooled", "holds"), ("named", None)])
    got = _held(pin, _ask((1, [_head(1, "7")])))
    first, again = list(got.held()), list(got.held())
    assert first == again and [offset for offset, _ in calls] == [1]
    assert first[0].removed == (("pooled", "holds"), ("named", None), ("filed", None), ("name", None), ("late", None))
    assert calls[0][1] == ["handed_of", "logger_of", "logger_premises", "names_of_logger", "removed", "sole"]


def test_the_lines_of_a_few_prints_are_those_of_every_print_and_no_other_is_placed(
        pin: PinViews, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    texts = ["<jediTaskID=7> done", "7", "<jediTaskID=7> start", "7 of no print's text", "<jediTaskID=17> done"]
    asks = _ask(*((n, [_head(n, text)]) for n, text in enumerate(texts, 1)))
    every = {one.record.offset: one.sites for one in _held(pin, asks).held()}
    assert every[1] and not every[4]
    for sites in ([site] for site in pin.logs.records):
        got = _held(pin, asks)
        assert [(one.record.offset, one.sites) for one in got.at(sites)] == [
            (offset, held) for offset, held in every.items() if held & set(sites)]  # fmt: skip
        assert [got.lines[number].offset for number in got._placed] == [
            offset for offset, held in every.items() if held & set(sites)]  # fmt: skip
    # one placed already, for another print, is not given for this one
    got = _held(pin, asks)
    placed, (first,) = list(got.held()), every[1] - every[4]
    monkeypatch.setattr(got, "_among", None)  # nor is it set against any print again
    assert got.at([first]) == [one for one in placed if first in one.sites] and got.at([]) == []
    # and those of the same prints are found once
    again = _held(pin, asks)
    found = again.at([first])
    monkeypatch.setattr(again, "_among", None)
    assert again.at({first}) == found == got.at([first]) and again.at([first]) is not found


def test_a_print_no_logger_of_the_lines_name_comes_to_is_dropped(pin: PinViews) -> None:
    """R1823 2: by the map's surely_not, which it can say of a print whose names it does not list."""
    got = _held(pin, _ask((1, [_head(1, "7")])))
    cut, other = ("panda.log.DBProxy", "INFO", "7"), ("panda.mon.x", "INFO", "7")
    said = {"no list": None, "may be": SimpleNamespace(surely_not=lambda name: False, premises=(("seen", "holds"),)),
            "monitor": SimpleNamespace(surely_not=lambda name: name == cut[0], premises=(("seen", "holds"),))}
    got.pin = SimpleNamespace(logger_names_of=said.__getitem__)  # type: ignore[assignment]

    def left(site: str, *cuts: tuple[str, str, str]) -> tuple[list[Any], list[Any]]:
        removed: list[Any] = [("before", None)]
        found = P.Candidate(SimpleNamespace(key=SimpleNamespace(site=site)), cuts, (), ())  # type: ignore[arg-type]
        return [one.cuts for one in got._not_named_otherwise([found], removed)], removed

    assert left("no list", cut) == ([(cut,)], [("before", None)]) == left("may be", cut)
    assert left("monitor", cut) == ([], [("before", None), ("seen", "holds")])
    # one reading of the head is ruled out, the other stands; a head with no reading names nothing
    assert left("monitor", cut, other) == ([(other,)], [("before", None), ("seen", "holds")])
    assert left("monitor") == ([()], [("before", None)])


def test_a_line_keeps_the_prints_whose_statement_its_text_may_be(pin: PinViews) -> None:
    """3.15.141: of the prints of one form.  Were none left, what they are taken to show would be wrong: all stay."""
    got = _held(pin, _ask((1, [_head(1, "7")])))
    record: Any = SimpleNamespace()
    one, two, three = (SimpleNamespace(site=site) for site in "abc")

    def left(*placed: Any, no_line_of: str = "") -> list[str]:
        asked: list[Any] = []

        def not_of(of: Any, at: Any) -> bool:
            asked.append(of)
            return at.site in no_line_of

        got.pin = SimpleNamespace(own_lines=SimpleNamespace(not_of=not_of))  # type: ignore[assignment]
        kept: Any = got._by_text(record, placed)
        assert all(of is record for of in asked) and (asked or len(placed) < 2)
        return [at.site for at in kept]

    assert left(one, two, three, no_line_of="b") == ["a", "c"] and left(one, two, no_line_of="ab") == ["a", "b"]
    assert left(one, two) == ["a", "b"] and left(one, no_line_of="a") == ["a"] and left() == []


# --- as RAN takes them ------------------------------------------------------------------------------------------------


def _for_ran(pin: PinViews, at: dict[int, set[str]], sites: set[str], *extra: tuple[int, list[str]],
             row: Optional[str] = None) -> tuple[list[tuple[str, int, str]], list[int]]:  # fmt: skip
    """for_ran's lists over lines at offsets, each standing at the prints *at* gives it."""
    got = _held(pin, _ask(*((n, [_head(n, "7")]) for n in at), *extra))
    def line(number: int) -> Any:
        return SimpleNamespace(record=got.lines[number], sites=frozenset(at[got.lines[number].offset]))

    got._line = line  # type: ignore[method-assign]
    placed, unplaced = got.for_ran(sites, lambda one: (row or f"row {one.record.offset}", None))  # type: ignore
    assert all(one.place == (LOG, one.evidence[-1]) for one in placed)
    return [(one.site, one.at.second, one.row) for one in placed], [one.at.second for one in unplaced]


def test_a_line_at_one_print_looked_for_is_placed_and_one_at_several_is_not(pin: PinViews) -> None:
    at = {5: {"before"}, 2: {"after"}, 3: {"before", "after"}, 4: {"before", "elsewhere"}, 1: {"elsewhere"}, 6: set(),
          7: {"elsewhere", "another"}}  # fmt: skip
    placed, unplaced = _for_ran(pin, at, {"before", "after"})
    assert placed == [("after", 2, "row 2"), ("before", 5, "row 5")]
    # at two prints, or at none: it may be the one looked for.  At another print alone, or at two others, it is theirs
    assert unplaced == [3, 4, 6]


def test_a_line_without_the_id_lets_no_absence_be_read(pin: PinViews) -> None:
    """It may come from a print of the def that names no row, so it is not said to be another row's."""
    placed, unplaced = _for_ran(pin, {5: {"before"}}, {"before"}, (9, [_head(9, "start")]), (1, [_head(1, "start")]))
    assert [second for _, second, _ in placed] == [5] and unplaced == [1, 9]
    span = (datetime.datetime(2026, 12, 19, 17), datetime.datetime(2026, 12, 19, 18))
    lost = [R.Unplaced(datetime.datetime(2026, 12, 19, 17, 13, second)) for second in unplaced]
    said = R.ran(span, since=R.Since(span[0], span[0]), may_create=False, before=["before"], reached_by=[], placed=[],
                 unplaced=lost, expected=(), free=())  # fmt: skip
    assert (said.answer, said.reasons) == (R.UNKNOWN, (R.UNPLACED_IN_SPAN,))


def test_whose_row_a_line_is_by_the_class_of_what_it_prints(pin: PinViews) -> None:
    got = _held(pin, _ask((1, [_head(1, "<jediTaskID=7> done")])))
    (one,) = got.held()
    by_class = (("by-class", "holds"),)
    views: Any = SimpleNamespace(tie_holds=lambda placed, hole, column: by_class if column == ID else None)
    got.pin = views
    one = replace(one, removed=(("dropped", None),))
    row, tie = got.by_class((("unique", "assumed"),))(one)
    assert row == R.THIS_ROW and tie.tied and {"by-class", "unique", "dropped"} <= set(tie.premises)
    views.tie_holds = lambda placed, hole, column: None
    row, tie = got.by_class(())(one)
    assert row == P.NOT_COVERED and not tie.tied


def test_each_line_is_tied_once_and_each_by_itself(pin: PinViews) -> None:
    got = _held(pin, _ask((1, [_head(1, "<jediTaskID=7> done")]), (2, [_head(2, "7 of no print's text")])))
    asked: list[Any] = []
    first, second = got.held()

    def tie_holds(_placed: Any, hole: Any, _column: Any) -> tuple[()]:
        asked.append(hole)
        return ()

    views: Any = SimpleNamespace(tie_holds=tie_holds)
    got.pin = views
    whose = got.by_class(())
    assert [whose(first)[0], whose(second)[0], whose(first)[0]] == [R.THIS_ROW, P.NOT_PLACED, R.THIS_ROW]
    assert len(asked) == 1


def test_how_many_prints_the_loggers_name_drops_is_kept_of_a_line(pin: PinViews) -> None:
    got = _held(pin, _ask((1, [_head(1, "<jediTaskID=7> done")])))
    (one,) = got.held()
    assert one.unnamed == 0 and one.placed != () and got.placed == (one,)
    got = _held(pin, _ask((1, [_head(1, "<jediTaskID=7> done")])))
    never = SimpleNamespace(surely_not=lambda name: True, premises=(("seen", "holds"),))
    views: Any = SimpleNamespace(**{name: getattr(pin, name) for name in (
        "pool", "files_of", "line_names", "logger_premises", "handed_of", "logs", "line_names_of_logger")},
        logger_names_of=lambda site: never)  # fmt: skip
    got.pin = views
    (one,) = got.held()
    assert one.unnamed > 0 and one.placed == () and ("seen", "holds") in one.removed


def test_the_records_that_may_stand_at_a_print_are_given_with_the_id_or_without(pin: PinViews) -> None:
    got = _held(pin, _ask((1, [_head(1, "<jediTaskID=7> done")]), (2, [_head(2, "<jediTaskID=8> done")])))
    sites = {site: _heads(got.standing([site])) for site in pin.logs.records}
    assert ["<jediTaskID=7> done"] in ([one for one in each if "7" in one] for each in sites.values())
    for site, each in sites.items():
        assert set(each) >= {one.record.head.split("     ", 1)[1] for one in got.at([site])}
        assert ("<jediTaskID=7> done" in each) == ("<jediTaskID=8> done" in each)
    assert got.standing(()) == []


def test_a_line_without_the_id_is_given_where_it_may_stand_at_a_print(pin: PinViews) -> None:
    got = _held(pin, _ask((1, [_head(1, "<jediTaskID=7> done")]), (2, [_head(2, "<jediTaskID=8> done")]), (3, [_head(3, "of no print")])))
    (one,) = got.held()
    (beside,) = got.beside(one.sites)
    assert beside.record.offset == 2 and beside.sites == one.sites and got.beside(set(one.sites)) == [beside]
    assert got.beside([]) == []
