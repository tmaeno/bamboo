"""RECORDS (bamboo.querier.logrecords), increment R-a: the records files read, one record per ask, with Tokens.

The design is B.3 and records-build-note.d3.md (R1119).  The records files here are made in the test: no real
record, machine or name.
"""

from __future__ import annotations

import datetime
import json
import re
from pathlib import Path
from typing import Any

import pytest

from bamboo.querier import logrecords as L

HASH = "0123456789abcdef0123456789abcdef"


def _ask(name: str = "panda-x.log", strings: tuple[str, ...] = ("key=1",)) -> dict[str, Any]:
    return {"machine": None, "name": name, "service": "server", "strings": list(strings), "whole_records": True,
            "window": ["2026-12-01 10:00:00", "2026-12-01 11:00:00"]}


def _record(ask: dict[str, Any], round_: int, **more: Any) -> dict[str, Any]:
    return {"ask": ask, "round": round_, "machines": {}, "list_logs": {}, "requests": [], "ignored": [], **more}


def _write(root: Path, round_: int, records: list[dict[str, Any]]) -> Path:
    path = root / f"records-r{round_}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def test_key_is_the_ask_with_sorted_keys():
    a = _ask()
    b = dict(reversed(list(a.items())))
    assert L.key_of(a) == L.key_of(b) == json.dumps(a, sort_keys=True)


def test_one_record_per_ask_with_its_token(tmp_path: Path):
    _write(tmp_path, 1, [_record(_ask("panda-a.log"), 1), _record(_ask("panda-b.log"), 1)])
    got = L.read_records(tmp_path, HASH)
    assert set(got) == {L.key_of(_ask("panda-a.log")), L.key_of(_ask("panda-b.log"))}
    tokens = sorted((r.token for r in got.values()), key=lambda t: t.at)
    assert [t.at for t in tokens] == [1, 2]
    assert {(t.question, t.round, t.file) for t in tokens} == {(HASH, 1, "records-r1.jsonl")}


def test_token_is_the_contracts_records_token(tmp_path: Path):
    _write(tmp_path, 3, [_record(_ask(), 3)])
    (line,) = L.read_records(tmp_path).values()
    token = line.token.to_json()
    # the output contract's $defs/Token for source "records": these keys, question q0 or a hash, file relative,
    # at a line number as a string
    assert set(token) == {"source", "question", "round", "file", "at"}
    assert token["source"] == "records" and re.fullmatch(r"q0|[0-9a-f]{32}", token["question"])
    assert not token["file"].startswith("/") and token["at"] == "1" and token["round"] == 3


def test_blank_lines_are_skipped_and_numbered_past(tmp_path: Path):
    path = tmp_path / "records-r1.jsonl"
    path.write_text("\n" + json.dumps(_record(_ask(), 1)) + "\n")
    (line,) = L.read_records(tmp_path).values()
    assert line.token.at == 2


def test_files_are_read_by_round_not_by_spelling(tmp_path: Path):
    for n in (1, 2, 10):
        _write(tmp_path, n, [])
    (tmp_path / "notes.txt").write_text("not a records file")
    assert [p.name for p in L.records_files(tmp_path)] == ["records-r1.jsonl", "records-r2.jsonl", "records-r10.jsonl"]


@pytest.mark.parametrize("other_first", [True, False])
def test_a_record_replacing_a_round_is_read_instead_whatever_the_order_in_its_file(tmp_path: Path, other_first):
    ask, other = _ask(), _ask("panda-y.log")
    _write(tmp_path, 1, [_record(ask, 1), _record(other, 1)])
    later = [_record(other, 2, replaces=1), _record(ask, 2, replaces=1)]
    _write(tmp_path, 2, later if other_first else later[::-1])
    got = L.read_records(tmp_path)
    assert {line.record["round"] for line in got.values()} == {2}
    assert got[L.key_of(ask)].record["replaces"] == 1 and got[L.key_of(ask)].token.file == "records-r2.jsonl"


def test_a_chain_of_replacements_reads_its_last(tmp_path: Path):
    ask = _ask()
    _write(tmp_path, 1, [_record(ask, 1)])
    _write(tmp_path, 2, [_record(ask, 2, replaces=1)])
    _write(tmp_path, 3, [_record(ask, 3, replaces=2)])
    (line,) = L.read_records(tmp_path).values()
    assert line.token.round == 3


def test_a_second_record_of_an_ask_stops(tmp_path: Path):
    ask = _ask()
    _write(tmp_path, 1, [_record(ask, 1)])
    _write(tmp_path, 2, [_record(ask, 2)])
    with pytest.raises(L.RecordsError, match="a second record for one ask"):
        L.read_records(tmp_path)


def test_two_records_replacing_one_round_stop(tmp_path: Path):
    ask = _ask()
    _write(tmp_path, 1, [_record(ask, 1)])
    _write(tmp_path, 2, [_record(ask, 2, replaces=1)])
    _write(tmp_path, 3, [_record(ask, 3, replaces=1)])
    with pytest.raises(L.RecordsError, match="a second record replacing round 1"):
        L.read_records(tmp_path)


def test_a_replacement_of_a_round_with_two_records_stops(tmp_path: Path):
    ask = _ask()
    _write(tmp_path, 1, [_record(ask, 1), _record(ask, 1)])  # A and A', both round 1
    _write(tmp_path, 2, [_record(ask, 2, replaces=1)])
    with pytest.raises(L.RecordsError, match="holds 2 records"):
        L.read_records(tmp_path)


def test_a_replacement_of_a_round_with_no_record_stops(tmp_path: Path):
    ask = _ask()
    _write(tmp_path, 1, [_record(ask, 1)])
    _write(tmp_path, 2, [_record(ask, 2)])
    _write(tmp_path, 3, [_record(ask, 3, replaces=7)])
    with pytest.raises(L.RecordsError, match="holds 0 records"):
        L.read_records(tmp_path)


def test_a_record_of_another_round_than_its_file_stops(tmp_path: Path):
    _write(tmp_path, 1, [_record(_ask(), 2)])
    with pytest.raises(L.RecordsError, match=r"records-r1\.jsonl:1: round 2 in the file of round 1"):
        L.read_records(tmp_path)


def test_a_line_that_is_not_json_stops_with_its_place(tmp_path: Path):
    path = _write(tmp_path, 1, [_record(_ask(), 1)])
    path.write_text(path.read_text() + "{not json\n")
    with pytest.raises(L.RecordsError, match=r"records-r1\.jsonl:2: not a JSON line"):
        L.read_records(tmp_path)


@pytest.mark.parametrize("drop", ["ask", "round"])
def test_a_record_without_its_ask_or_round_stops_with_its_place(tmp_path: Path, drop):
    record = _record(_ask(), 1)
    del record[drop]
    _write(tmp_path, 1, [record])
    with pytest.raises(L.RecordsError, match=r"records-r1\.jsonl:1: a record without its ask or its round"):
        L.read_records(tmp_path)


def test_a_line_separator_inside_a_message_does_not_split_the_record(tmp_path: Path):
    # LINE SEPARATOR (U+2028) and NEXT LINE (U+0085), raw inside a JSON string (ensure_ascii=False), as a log text
    # may hold them; str.splitlines would split the line at each (R1122 1)
    message = "before" + chr(0x2028) + "middle" + chr(0x85) + "after"
    first = _record(_ask("panda-a.log"), 1)
    second = _record(_ask("panda-b.log"), 1, note=message)
    path = tmp_path / "records-r1.jsonl"
    path.write_text(json.dumps(first) + "\n" + json.dumps(second, ensure_ascii=False) + "\n", encoding="utf-8")
    got = L.read_records(tmp_path)
    line = got[L.key_of(_ask("panda-b.log"))]
    assert line.token.at == 2 and line.record["note"] == message


def test_a_file_is_read_alone_with_its_name_as_the_tokens_file(tmp_path: Path):
    path = _write(tmp_path, 4, [_record(_ask(), 4)])
    (line,) = L.read_records(path).values()
    assert line.token.file == "records-r4.jsonl"


def test_a_file_read_alone_needs_a_records_file_name(tmp_path: Path):
    path = tmp_path / "answers.jsonl"
    path.write_text(json.dumps(_record(_ask(), 1)) + "\n")
    with pytest.raises(L.RecordsError, match="not a records file name"):
        L.read_records(path)


def test_a_question_that_is_not_q0_or_a_hash_stops(tmp_path: Path):
    _write(tmp_path, 1, [_record(_ask(), 1)])
    with pytest.raises(L.RecordsError):
        L.read_records(tmp_path, "Q1")


# R-c: tracebacks as CPython prints them; the frames are read, not placed

TB = [
    "Traceback (most recent call last):",
    '  File "/opt/pkg/things/mod.py", line 12, in handler',
    "    value = table[key]",
    "            ~~~~~^^^^^",
    '  File "/opt/pkg/things/other.py", line 40, in lookup',
    "    return rows[0]",
    "KeyError: 'k'",
]


def test_a_traceback_gives_its_frames_and_exception():
    (chain,) = L.chains("2026-12-01 10:00:00,000 x: ERROR    failed", TB)
    assert [(f.path, f.line, f.func, f.source) for f in chain.frames] == [
        ("/opt/pkg/things/mod.py", 12, "handler", "value = table[key]"),
        ("/opt/pkg/things/other.py", 40, "lookup", "return rows[0]"),
    ]
    assert (chain.exc_type, chain.exc_message) == ("KeyError", "'k'")


def test_a_header_glued_to_the_message_starts_a_block():
    (chain,) = L.chains("execute() : boom Traceback (most recent call last):", TB[1:])
    assert len(chain.frames) == 2 and chain.exc_type == "KeyError"


def test_a_frame_without_its_source_line_does_not_take_the_next_line():
    lines = ["Traceback (most recent call last):", '  File "<string>", line 1, in <module>', "ValueError: bad"]
    (chain,) = L.chains("m", lines)
    assert chain.frames == (L.Frame("<string>", 1, "<module>", ""),)
    assert (chain.exc_type, chain.exc_message) == ("ValueError", "bad")


def test_chained_exceptions_are_blocks_of_their_own():
    lines = [*TB, "", "During handling of the above exception, another exception occurred:", "", *TB[:3],
             "RuntimeError: wrapped", "second line of the message"]
    first, second = L.chains("m", lines)
    assert first.exc_type == "KeyError" and second.exc_type == "RuntimeError"
    assert second.exc_message == "wrapped\nsecond line of the message"


def test_an_exception_without_a_message():
    (chain,) = L.chains("m", ["Traceback (most recent call last):", *TB[1:3], "KeyboardInterrupt"])
    assert (chain.exc_type, chain.exc_message) == ("KeyboardInterrupt", "")


def test_a_cut_record_gives_no_traceback():
    assert L.chains("m", TB, cut=True) == ()


def test_a_record_without_a_traceback_gives_none():
    assert L.chains("m", ["a plain continuation line"]) == ()


def test_a_recursions_repeat_line_does_not_end_the_frames():
    lines = ["Traceback (most recent call last):", *TB[1:3], '  File "/opt/pkg/things/mod.py", line 20, in walk',
             "    return walk(n - 1)", "  [Previous line repeated 996 more times]",
             "RecursionError: maximum recursion depth exceeded"]
    (chain,) = L.chains("m", lines)
    assert [f.line for f in chain.frames] == [12, 20]
    assert chain.exc_type == "RecursionError"


def test_a_header_ending_a_continuation_line_starts_a_block():
    (chain,) = L.chains("m", ["error at step 2: Traceback (most recent call last):", *TB[1:]])
    assert len(chain.frames) == 2 and chain.exc_type == "KeyError"


def test_a_header_glued_on_and_printed_again_is_one_block():
    (chain,) = L.chains("execute() : boom Traceback (most recent call last):", TB)
    assert len(chain.frames) == 2 and chain.exc_type == "KeyError"


def test_a_header_ending_a_line_right_after_an_exception_starts_the_next_block():
    lines = ["Traceback (most recent call last):", *TB[1:3], "ValueError: first",
             "retry failed: Traceback (most recent call last):", *TB[1:]]
    first, second = L.chains("m", lines)
    assert (first.exc_type, first.exc_message) == ("ValueError", "first")
    assert second.exc_type == "KeyError" and len(second.frames) == 2


# R-d1: each file entry's bounds with their clocks, and why a file is not searched

def _line(machines: dict[str, Any]) -> L.RecordLine:
    return L.RecordLine(L.Token("q0", 1, "records-r1.jsonl", 1), _record(_ask(), 1, machines=machines))


def _file(**more: Any) -> dict[str, Any]:
    entry = {"file": "panda-x.log", "status": "answered", "truncated": False, "records": [], "fragments": 0}
    entry.update(more)
    return entry


def test_a_rotated_files_bounds_are_mtimes_resting_on_the_host_clocks():
    f = _file(file="panda-x.log-20261201.gz", covers=["2026-11-30 06:40:00", "2026-12-01 06:41:00"],
              covers_from="mtime", covers_to="rotation", margin_s=600)
    (got,) = L.searched(_line({"m1": {"status": "listed", "files": [f]}}))
    assert got.unsearched is None and [b.clock for b in got.covers] == ["mtime", "mtime"]
    assert got.covers[0].premises == ("host-clocks-in-step",)


@pytest.mark.parametrize("covers_from, covers_to, clocks", [
    ("first_stamp", "end_stamp", ["log", "log"]),
    ("first_stamp", "asked", ["log", "recorder"]),
    ("rotation", "end_stamp", ["mtime", "log"]),
    ("unstamped", "asked", ["mtime", "recorder"]),
])
def test_a_current_files_bounds_take_their_clocks(covers_from, covers_to, clocks):
    f = _file(covers=["2026-12-01 06:41:00", "2026-12-01 12:00:00"], covers_from=covers_from, covers_to=covers_to)
    (got,) = L.searched(_line({"m1": {"status": "listed", "files": [f]}}))
    assert [b.clock for b in got.covers] == clocks
    assert [bool(b.premises) for b in got.covers] == [c in ("mtime", "recorder") for c in clocks]


@pytest.mark.parametrize("entry, why", [
    (_file(covers=["2026-12-01 06:41:00", "2026-12-01 12:00:00"], covers_from="list", covers_to="list"), "not-read"),
    (_file(covers=None, covers_from="first_stamp"), "covers-unknown"),
    (_file(covers=[None, "2026-12-01 06:41:00"], covers_from="mtime", covers_to="rotation"), "covers-start-unknown"),
    (_file(status="failed", covers=["2026-12-01 06:41:00", "2026-12-01 12:00:00"], covers_from="mtime"),
     "file-status failed"),
])
def test_a_file_not_searched_says_why(entry, why):
    (got,) = L.searched(_line({"m1": {"status": "listed", "files": [entry]}}))
    assert got.unsearched == why


def test_no_such_log_is_nothing_to_search_not_a_hole():
    (got,) = L.searched(_line({"m1": {"status": "no such log", "files": []}}))
    assert got.no_such_log and got.unsearched is None


@pytest.mark.parametrize(
    "status, files, why", [("listed", [], "not-covered"), ("list cut", [], "machine-status list cut")]
)
def test_a_machine_with_no_file_read_is_not_searched(status, files, why):
    (got,) = L.searched(_line({"m1": {"status": status, "files": files}}))
    assert got.unsearched == why and not got.no_such_log


def test_a_truncated_files_stretches_keep_a_covers_bounds_clock_else_log():
    f = _file(covers=["2026-12-01 06:41:00", "2026-12-01 12:00:00"], covers_from="rotation", covers_to="asked",
              truncated=True, read={"key=1": [["2026-12-01 06:41:00", "2026-12-01 09:00:00"]]})
    (got,) = L.searched(_line({"m1": {"status": "listed", "files": [f]}}))
    ((lo, hi),) = got.read["key=1"]
    assert (lo.clock, hi.clock) == ("mtime", "log") and hi.at.hour == 9


@pytest.mark.parametrize("covers_from, end_clock", [
    ("mtime", "mtime"), ("unstamped", "recorder"), ("rotation", "log-or-recorder"), ("first_stamp", "log-or-recorder"),
])
def test_a_record_before_covers_to_takes_the_end_its_covers_from_implies(covers_from, end_clock):
    f = _file(covers=["2026-12-01 06:41:00", "2026-12-01 12:00:00"], covers_from=covers_from)  # no covers_to
    (got,) = L.searched(_line({"m1": {"status": "listed", "files": [f]}}))
    assert got.covers[1].clock == end_clock


def test_an_end_the_record_does_not_tell_rests_on_the_host_clocks_too():
    f = _file(covers=["2026-12-01 06:41:00", "2026-12-01 12:00:00"], covers_from="first_stamp")  # no covers_to
    (got,) = L.searched(_line({"m1": {"status": "listed", "files": [f]}}))
    assert got.covers[1].premises == ("host-clocks-in-step",) and got.covers[0].premises == ()


def test_a_record_before_covers_to_with_another_covers_from_is_covers_unknown():
    f = _file(covers=["2026-12-01 06:41:00", "2026-12-01 12:00:00"], covers_from="list-old")  # no covers_to
    (got,) = L.searched(_line({"m1": {"status": "listed", "files": [f]}}))
    assert got.unsearched == "covers-unknown"


# R-d2: coverage over the ask's window, in DB time, by each bound's clock

W = ["2026-12-01 10:00:00", "2026-12-01 11:00:00"]


def _cov_line(files: list[dict[str, Any]], status: str = "listed", strings=("key=1",)) -> L.RecordLine:
    ask = {**_ask(strings=strings), "window": W}
    record = _record(ask, 1, machines={"m1": {"status": status, "files": files}})
    return L.RecordLine(L.Token("q0", 1, "records-r1.jsonl", 3), record)


def _head(t: str, text: str = "x") -> dict[str, Any]:
    return {"offset": 0, "head": True, "lines": [f"{t},000 panda.log.x: INFO     {text}"], "cut": False}


def test_an_mtime_file_over_the_window_is_searched_on_the_host_clocks():
    f = _file(covers=["2026-12-01 06:00:00", "2026-12-01 12:00:00"], covers_from="mtime", covers_to="rotation")
    (c,) = L.coverage(_cov_line([f]))
    assert c.unsearched == () and c.premises == ("host-clocks-in-step",)
    assert c.searched == ((L._at(W[0]), L._at(W[1])),)


def test_a_log_bound_without_the_clock_key_is_clock_unknown_and_with_it_names_the_key():
    f = _file(covers=["2026-12-01 09:00:00", "2026-12-01 12:00:00"], covers_from="first_stamp", covers_to="end_stamp")
    (c,) = L.coverage(_cov_line([f]))
    assert c.searched == () and c.unsearched[0][2] == "clock-unknown"
    (c,) = L.coverage(_cov_line([f]), {"m1": "server-log-clock"})
    assert c.unsearched == () and c.premises == ("server-log-clock",)


def test_absent_is_read_up_to_a_second_before_the_right_end():
    f = _file(covers=["2026-12-01 06:00:00", "2026-12-01 10:30:00"], covers_from="mtime", covers_to="rotation")
    (c,) = L.coverage(_cov_line([f]))
    assert c.searched == ((L._at(W[0]), L._at("2026-12-01 10:29:59")),)
    assert [(a, b) for a, b, _ in c.unsearched] == [(L._at("2026-12-01 10:30:00"), L._at(W[1]))]


def test_a_read_begun_at_a_line_s_stamp_holds_that_second_in_part():
    """Of a cut file's own rows only the first may begin so: the others are closed, in whole seconds (record.py)."""
    log = {"m1": "server-log-clock"}
    f = _file(covers=["2026-12-01 10:10:00", "2026-12-01 12:00:00"], covers_from="first_stamp", covers_to="asked")
    (c,) = L.coverage(_cov_line([f]), log)
    assert c.searched == ((L._at("2026-12-01 10:10:01"), L._at(W[1])),)
    assert [(a, b) for a, b, _ in c.unsearched] == [(L._at(W[0]), L._at("2026-12-01 10:10:00"))]
    rows = [["2026-12-01 10:10:00", "2026-12-01 10:20:00"], ["2026-12-01 10:30:00", "2026-12-01 12:00:00"]]
    (c,) = L.coverage(_cov_line([{**f, "truncated": True, "read": {"key=1": rows}}]), log)
    assert [a for a, _ in c.searched] == [L._at("2026-12-01 10:10:01"), L._at("2026-12-01 10:30:00")]
    (c,) = L.coverage(_cov_line([{**f, "covers_from": "rotation"}]), log)
    assert c.searched[0][0] == L._at("2026-12-01 10:10:00")  # from the file's first byte


def test_a_rotated_files_absence_ends_at_its_mtime_not_its_covers_end():
    # covers end = mtime + margin_s (the recording step wrote the margin in); a record stamped inside the margin is
    # in the next file, so absence here ends a second before the mtime (R1142 1 / 2)
    f = _file(covers=["2026-12-01 06:00:00", "2026-12-01 10:40:00"], covers_from="mtime", covers_to="rotation",
              margin_s=600)
    (c,) = L.coverage(_cov_line([f]))
    assert c.searched[0][1] == L._at("2026-12-01 10:29:59")


def test_a_truncated_rotated_files_rows_stop_at_its_mtime_too():
    # a read row ending at the covers end (mtime + margin) is cut at the mtime as the whole file is (R1144)
    f = _file(covers=["2026-12-01 09:00:00", "2026-12-01 10:40:00"], covers_from="mtime", covers_to="rotation",
              margin_s=600, truncated=True, read={"key=1": [["2026-12-01 09:00:00", "2026-12-01 10:40:00"]]})
    (c,) = L.coverage(_cov_line([f]))
    assert c.searched[0][1] == L._at("2026-12-01 10:29:59")


def test_the_last_returned_record_is_the_one_at_the_largest_offset_not_the_largest_stamp():
    later_stamp_first = {**_head("2026-12-01 10:20:00"), "offset": 100}
    earlier_stamp_last = {**_head("2026-12-01 10:15:00"), "offset": 200}
    f = _file(covers=["2026-12-01 06:00:00", "2026-12-01 12:00:00"], covers_from="mtime", covers_to="rotation",
              truncated=True, records=[later_stamp_first, earlier_stamp_last])
    (c,) = L.coverage(_cov_line([f], strings=("absent=1",)), {"m1": "server-log-clock"})
    assert c.searched[0][1] == L._at("2026-12-01 10:14:59")


def test_a_truncated_file_without_read_is_never_searched_to_its_covers_end():
    f = _file(covers=["2026-12-01 06:00:00", "2026-12-01 12:00:00"], covers_from="mtime", covers_to="rotation",
              truncated=True, records=[_head("2026-12-01 10:15:00")])
    (c,) = L.coverage(_cov_line([f], strings=("absent=1",)), {"m1": "server-log-clock"})
    assert c.searched[0][1] == L._at("2026-12-01 10:14:59")  # up to the last returned record, not 12:00
    (c,) = L.coverage(_cov_line([f], strings=("absent=1",)))
    assert c.searched == () and "clock-unknown" in c.unsearched[0][2]  # the last record's stamp is a log time


def test_a_file_holding_a_hit_without_the_clock_is_unsearched_for_that_string():
    f = _file(covers=["2026-12-01 06:00:00", "2026-12-01 12:00:00"], covers_from="mtime", covers_to="rotation",
              records=[_head("2026-12-01 10:15:00", "key=1 done")])
    (c,) = L.coverage(_cov_line([f]))
    assert c.searched == () and c.unsearched[0][2] == "clock-unknown"
    (c,) = L.coverage(_cov_line([f]), {"m1": "server-log-clock"})
    assert c.unsearched == ()


def test_no_such_log_is_nothing_to_search():
    (c,) = L.coverage(_cov_line([], status="no such log"))
    assert c.nothing_to_search and c.unsearched == ()


def test_a_time_of_another_shape_stops_with_the_records_place():
    f = _file(covers=["2026/12/01 06:00", "2026-12-01 12:00:00"], covers_from="mtime", covers_to="rotation")
    with pytest.raises(L.RecordsError, match=r"records-r1\.jsonl:3: a time of another shape"):
        L.coverage(_cov_line([f]))


# R-b: heads cut by the map's line form, handed in (DRIVER wires panda.view); a fixture of the map's own shapes
# (core.texts.Cut: every field a text; panda.logfiles.LineFormAnswer), typed so mypy holds it to R-b's Protocols

from dataclasses import dataclass as _dataclass  # noqa: E402
from typing import NamedTuple, Sequence  # noqa: E402


class FixtureCut(NamedTuple):
    time: str
    name: str
    level: str
    message: str


@_dataclass(frozen=True)
class FixtureAnswer:
    form: Any
    premises: Sequence[tuple[str, str | None]]
    reason: str | None
    sources: Sequence[str]


def _answer(form: Any = "FORM",
            premises: Sequence[tuple[str, str | None]] = (("pandalogger-line-form", "holds"),
                                                          ("standard-level-names", "holds")),
            reason: str | None = None, sources: Sequence[str] = ()) -> FixtureAnswer:
    return FixtureAnswer(form, premises, reason, sources)


def _cut_two_ways(form: Any, head: str) -> list[FixtureCut]:
    # a fixture: a head "T N: LEVEL M" whose message holds ": INFO" splits two ways, as an unknown name may
    if not head[:19].replace("-", "").replace(":", "").replace(" ", "").isdigit():
        return []
    time, rest = head[:23], head[24:]
    out = []
    at = rest.find(": ")
    while at >= 0:
        name, tail = rest[:at], rest[at + 2:]
        level, _, msg = tail.partition(" ")
        if level in ("INFO", "ERROR"):
            out.append(FixtureCut(time, name, level, msg.lstrip()))
        at = rest.find(": ", at + 1)
    return out


def _rb_line(records, name="panda-x.log"):
    files = [{"file": name, "status": "answered", "truncated": False, "records": records, "fragments": 0}]
    return L.RecordLine(L.Token("q0", 1, "records-r1.jsonl", 2),
                        _record(_ask(name), 1, machines={"m1": {"status": "listed", "files": files}}))


def _rec(head, *rest, offset=10):
    return {"offset": offset, "head": True, "lines": [head, *rest], "cut": False}


def test_a_head_keeps_every_cut_and_fixes_no_logger():
    head = "2026-12-01 10:00:00,123 a.b: INFO     x: INFO     y"
    (rec,) = L.records(_rb_line([_rec(head)]), lambda n: _answer(), _cut_two_ways)
    assert rec.kind == "formed" and rec.time_text == "2026-12-01 10:00:00,123"
    assert rec.time == L._at("2026-12-01 10:00:00") + datetime.timedelta(milliseconds=123)
    assert [c[0] for c in rec.cuts] == ["a.b", "a.b: INFO     x"]
    assert rec.premises == (("pandalogger-line-form", "holds"), ("standard-level-names", "holds"))
    assert rec.token.at == 2


def test_a_head_with_no_cut_is_a_message_only_record_counted_by_file():
    recs = L.records(_rb_line([_rec("not stamped at all"), _rec("also not", offset=20)]), lambda n: _answer(),
                     _cut_two_ways)
    assert {r.kind for r in recs} == {"no-cut"} and all(r.time is None and r.cuts == () for r in recs)
    assert L.no_cut_counts(recs) == {"panda-x.log": 2}


def test_a_stream_file_has_no_form_and_names_its_premise():
    answer = _answer(form=None, premises=(("stream-process", "assumed"),), reason="stream file",
                     sources=("templates/panda_daemon.service:12",))
    (rec,) = L.records(_rb_line([_rec("2026-12-01 10:00:00 plain print")], "panda_daemon_stdout.log"),
                       lambda n: answer, _cut_two_ways)
    assert (rec.kind, rec.reason, rec.premises) == ("stream", "stream file", (("stream-process", "assumed"),))
    assert rec.sources == ("templates/panda_daemon.service:12",)
    assert rec.time is None and rec.cuts == ()


def test_a_form_whose_premise_does_not_hold_names_it():
    answer = _answer(form=None, premises=(("pandalogger-line-form", "fails"),), reason="premise not holding")
    (rec,) = L.records(_rb_line([_rec("2026-12-01 10:00:00,000 a: INFO     m")]), lambda n: answer, _cut_two_ways)
    assert rec.kind == "no-form" and rec.reason == "premise not holding"


def test_the_continuation_is_kept_and_never_split_again():
    head = "2026-12-01 10:00:00,000 a: ERROR    failed"
    (rec,) = L.records(_rb_line([_rec(head, "Traceback (most recent call last):", "2026-12-01 10:00:01 x")]),
                       lambda n: _answer(), _cut_two_ways)
    assert rec.continuation == ("Traceback (most recent call last):", "2026-12-01 10:00:01 x")


def test_the_line_form_is_asked_by_the_asks_log_name():
    asked = []
    L.records(_rb_line([_rec("x")], "panda-y.log"), lambda n: asked.append(n) or _answer(), _cut_two_ways)
    assert asked == ["panda-y.log"]


def test_a_record_with_no_lines_stops_with_its_place():
    with pytest.raises(L.RecordsError, match=r"records-r1\.jsonl:2: a record with no lines"):
        L.records(_rb_line([{"offset": 5, "head": True, "lines": [], "cut": False}]), lambda n: _answer(),
                  _cut_two_ways)


def test_a_verdict_not_recorded_stays_none_never_the_text_none():
    answer = _answer(premises=(("pandalogger-line-form", None),))
    (rec,) = L.records(_rb_line([_rec("x")]), lambda n: answer, _cut_two_ways)
    assert rec.premises == (("pandalogger-line-form", None),)


def test_a_cut_time_of_another_shape_stops_with_its_place():
    def cut_bad(form: Any, head: str) -> list[FixtureCut]:
        return [FixtureCut("2026/12/01 10:00", "a", "INFO", "m")]
    with pytest.raises(L.RecordsError, match="a cut time of another shape"):
        L.records(_rb_line([_rec("2026-12-01 10:00:00,000 a: INFO     m")]), lambda n: _answer(), cut_bad)
