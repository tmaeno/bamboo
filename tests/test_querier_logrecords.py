"""RECORDS (bamboo.querier.logrecords), increment R-a: the records files read, one record per ask, with Tokens.

The design is B.3 and records-build-note.d3.md (R1119).  The records files here are made in the test: no real
record, machine or name.
"""

from __future__ import annotations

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
