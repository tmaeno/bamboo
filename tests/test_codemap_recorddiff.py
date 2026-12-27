"""Two builds' records held to each other by the definitions they stand in (bamboo.codemap.core.recorddiff), and the gate
that every key a record names is one the map holds (M9 stage 4b)."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from bamboo.codemap.core import diff, gates, recorddiff
from bamboo.codemap.core.models import MapFragment

MODULE = {"corpus": {"system": "s", "distribution": "d"}, "path": "pkg/m.py"}


def _span(line: int, end: int = 0, col: int = 4) -> dict[str, Any]:
    return {"module": MODULE, "line": line, "col": col, "end_line": end or line, "end_col": 40}


def _site(line: int) -> dict[str, Any]:
    return {"span": _span(line), "kind": "call"}


def _def(name: str, first: int, last: int) -> dict[str, Any]:
    return {"key": {"module": MODULE, "qualname": name, "ordinal": 0}, "kind": "function", "span": _span(first, last, 0)}


def _write(line: int, value: str, name: str = "x", scope: str = "f") -> dict[str, Any]:
    return {"site": _span(line), "scope": {"module": MODULE, "qualname": scope, "ordinal": 0}, "attribute": None,
            "name": name, "columns": [], "kind": "assign", "value": value}  # fmt: skip


def _fragment(at: int = 0, **parts: Any) -> MapFragment:
    """Two defs, ``f`` with ``f.inner`` in it and ``g``, everything *at* lines lower."""
    defs = [_def("f", 1 + at, 20 + at), _def("f.inner", 5 + at, 8 + at), _def("g", 30 + at, 40 + at)]
    return MapFragment(**{"map_id": "m", "derived_from": "v", "defs": defs, **parts})


def _part(old: MapFragment, new: MapFragment, part: str) -> recorddiff.PartDiff:
    (found,) = recorddiff.compare(old, new, [part])
    return found


def test_a_record_that_moved_with_its_def_is_unchanged() -> None:
    old, new = _fragment(writes=[_write(2, "a"), _write(3, "b")]), _fragment(9, writes=[_write(11, "a"), _write(12, "b")])
    result = diff.compare(old, new)
    assert result.identical and _part(old, new, "writes").unchanged == 2 and _part(old, new, "defs").unchanged == 3


def test_a_record_that_says_something_else_is_told_with_the_fields_that_do() -> None:
    old, new = _fragment(writes=[_write(2, "a"), _write(3, "z", "y")]), _fragment(writes=[_write(2, "b"), _write(3, "z", "y")])
    found = _part(old, new, "writes")
    assert found.unchanged == 1 and [one.fields for one in found.changed] == [{"value": ('"a"', '"b"')}]
    assert not found.added and not found.removed and not diff.compare(old, new).identical


def test_the_innermost_def_is_the_place() -> None:
    for line, same in ((3, True), (12, True), (6, False), (25, False), (35, False)):
        old, new = _fragment(fills=[{"site": _site(2), "object": "o"}]), _fragment(fills=[{"site": _site(line), "object": "o"}])
        assert _part(old, new, "fills").identical is same, line


def test_records_of_one_identity_that_nothing_pairs_are_told_as_gone_and_come() -> None:
    old = _fragment(writes=[_write(2, "a"), _write(3, "b"), _write(4, "c")])
    new = _fragment(writes=[_write(2, "a"), _write(3, "d"), _write(4, "e")])
    found = _part(old, new, "writes")
    assert (found.unchanged, len(found.changed), len(found.removed), len(found.added)) == (1, 0, 2, 2)


def test_how_many_say_the_same_counts() -> None:
    found = _part(_fragment(writes=[_write(2, "a"), _write(3, "a")]), _fragment(writes=[_write(2, "a")]), "writes")
    assert (found.unchanged, len(found.removed), found.added, found.changed) == (1, 1, [], [])
    two, three = _fragment(writes=[_write(2, "a"), _write(3, "a")]), _fragment(writes=[_write(2, "b"), _write(3, "b"), _write(4, "b")])
    assert _part(two, two, "writes").unchanged == 2
    assert [len(one) for one in (_part(two, three, "writes").removed, _part(two, three, "writes").added)] == [2, 3]


def test_the_lines_of_a_move_s_transaction_are_not_told_and_what_else_it_says_is() -> None:
    move = {"owner": "o", "class": "C", "begin": 3, "ends": [9, 11], "closed": False,
            "open": [["identity", 4], ["all-or-nothing", 9]]}  # fmt: skip
    lower = {**move, "begin": 13, "ends": [19, 21], "open": [["identity", 14], ["all-or-nothing", 19]]}
    assert _part(_fragment(moves=[move]), _fragment(moves=[lower]), "moves").identical
    for name, said in (("closed", True), ("ends", [19]), ("begin", None), ("open", [["identity", 14]]),
                       ("open", [["order", 14], ["all-or-nothing", 19]])):  # fmt: skip
        found = _part(_fragment(moves=[move]), _fragment(moves=[{**lower, name: said}]), "moves")
        assert [list(one.fields) for one in found.changed] == ([[name]] if name != "begin" else []), name


def _whole(**parts: Any) -> MapFragment:
    statement = {"site": _site(2), "text": "abc"}
    held: dict[str, Any] = {name: [{"site": _site(2)}] for name in gates.REFERRING_RECORDS if name != "defs"}
    held |= {"statements": [{"key": statement}], "statement_runs": [{"site": _site(2), "statements": [statement]}, {"site": _site(3), "statements": []}],
             "call_sites": [{"site": _site(3), "outcomes": []}], "print_sites": [{"site": _site(3)}], "writes": [_write(4, "a")]}  # fmt: skip
    return _fragment(**{**held, **copy.deepcopy(parts)})


def test_a_map_whose_records_name_what_it_holds_passes() -> None:
    result = gates.record_references_resolve(_whole())
    assert result.passed, result.failures
    assert result.checked == 3 + 3 + len(gates.REFERRING_RECORDS) - 2  # the defs, the runs' three, one of each other
    assert result.unit == "references (1 run(s) at a place that is no call)"


@pytest.mark.parametrize(("parts", "asked"), [
    ({"keys_schema": "0.45.57"}, True), ({"writes": [_write(4, "a")]}, True), ({"statements": [{"key": {"site": _site(2), "text": "a"}}]}, True),
    ({}, False)])  # fmt: skip
def test_the_gate_looks_at_every_map_built_with_these_records(parts: dict[str, Any], asked: bool) -> None:
    ran = {one.gate: one.passed for one in gates.run_all(_fragment(**parts))}
    assert ran.get("record-references-resolve") is (False if asked else None)


def test_a_copy_in_a_file_the_build_walks_past_names_no_call_the_map_would_hold() -> None:
    past = _site(9)
    past["span"]["module"] = {**MODULE, "path": "past/m.py"}
    assert gates.record_references_resolve(_whole(copies_unread=[{"site": past}])).passed
    assert not gates.record_references_resolve(_whole(copies_unread=[{"site": _site(9)}])).passed
    assert not gates.record_references_resolve(_whole(fills=[{"site": past}])).passed


@pytest.mark.parametrize(("parts", "what"), [
    ({"writes": [_write(4, "a", scope="gone")]}, "writes: a definition"),
    ({"fills": [{"site": _site(9)}]}, "fills: a call site"),
    ({"new_rows": [{"statement": {"site": _site(2), "text": "other"}}]}, "new_rows: a statement"),
    ({"histories": [{"recorded": [{"deep": [_site(9)]}]}]}, "histories: a call site"),
    ({"move_strays": [_site(9)]}, "move_strays: a call site"),
])  # fmt: skip
def test_a_record_that_names_what_the_map_does_not_hold_fails(parts: dict[str, Any], what: str) -> None:
    result = gates.record_references_resolve(_whole(**parts))
    assert not result.passed and [one[: len(what)] for one in result.failures] == [what]


@pytest.mark.parametrize("name", gates.REFERRING_RECORDS)
def test_a_kind_of_record_missing_whole_fails_and_the_strays_may_be_none(name: str) -> None:
    result = gates.record_references_resolve(_whole(**{name: []}))
    assert f"no {name} recorded" in result.failures
    assert gates.record_references_resolve(_whole(move_strays=[])).passed
