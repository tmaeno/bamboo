"""RECORDS (design B.3), increment R-a: the records files read, one record per ask, each line with its Token.

The recording step writes one file per round (``records-r<n>.jsonl``), one JSON line per ask: the ask as the asker
wrote it, the round, the machines searched and their files, and the requests made (format: stage2-record-format.md,
with the fields the recording step added since).  This module reads those lines and nothing else: it reads no log
and asks no API (the querier never calls the API, tmaeno 2026-10-14).

A record is keyed by its ask, compared as JSON with sorted keys (:func:`key_of`).  A later round may write an ask's
record again with ``replaces: n``: that record is read instead of the ask's one record of round n, in any order; a
chain (r2 replaces 1, r3 replaces 2) reads its last.  Any other second record of an ask stops the read
(:class:`RecordsError`): which to read is not RECORDS' choice.  So does a replacement that does not replace exactly
one record (none of round n, or two), two records replacing one round, a record whose ``round`` is not its file's
number, a file not named ``records-r<n>.jsonl``, a line that is not JSON, and a record without ``ask`` or ``round``
-- each an input error, named by file and line (R1122).

Lines are the file's UTF-8 text split at "\\n" only: a record's text may hold U+2028, U+0085 and the other characters
``str.splitlines`` also splits at, raw inside a JSON string (R1122 1).

Each record line has a Token, the output contract's ``Token`` for ``source: "records"``: the question it was read
for (``q0`` or a hop's Question hash), the round, the file relative to the records directory, and ``at``, the line
number.  The value itself is never copied into a Token.

Later increments (the build note, records-build-note.d3.md): R-b the head cut by the map's line form, R-c frames,
R-d what was searched with each bound's clock.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

#: a records file's name: its round is the number
RECORDS_FILE = re.compile(r"records-r(\d+)\.jsonl")
#: the output contract's Token.question: q0, or a hop's Question hash
QUESTION = re.compile(r"q0|[0-9a-f]{32}")


class RecordsError(ValueError):
    """The records cannot be read as one record per ask: an input error, not an answer."""


def key_of(ask: Mapping[str, Any]) -> str:
    """The key a record is held by: its ask as JSON with sorted keys (the recording step copies the ask unchanged)."""
    return json.dumps(ask, sort_keys=True)


@dataclass(frozen=True)
class Token:
    """Where a record line was read (the output contract's Token, ``source: "records"``)."""

    question: str
    round: int
    file: str
    at: int

    def to_json(self) -> dict[str, Any]:
        return {"source": "records", "question": self.question, "round": self.round, "file": self.file,
                "at": str(self.at)}


@dataclass(frozen=True)
class RecordLine:
    """One ask's record as the recording step wrote it, with its Token."""

    token: Token
    record: Mapping[str, Any]

    @property
    def ask(self) -> Mapping[str, Any]:
        ask: Mapping[str, Any] = self.record["ask"]
        return ask


def _round_of(path: Path) -> int:
    named = RECORDS_FILE.fullmatch(path.name)
    return int(named.group(1)) if named else -1


def records_files(root: Path) -> list[Path]:
    """The records files of a directory, by round (r10 after r9); a file given itself is read alone, and must be
    named ``records-r<n>.jsonl`` (its round is checked against its records)."""
    if not root.is_dir():
        if not RECORDS_FILE.fullmatch(root.name):
            raise RecordsError(f"{root.name}: not a records file name (records-r<n>.jsonl)")
        return [root]
    return sorted((p for p in root.iterdir() if RECORDS_FILE.fullmatch(p.name)), key=_round_of)


def _where(token: Token) -> str:
    return f"{token.file}:{token.at}"


def _lines(path: Path, base: Path, question: str) -> Iterable[RecordLine]:
    rel = path.relative_to(base).as_posix()
    file_round = _round_of(path)
    for n, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as e:
            raise RecordsError(f"{rel}:{n}: not a JSON line ({e.msg})") from None
        if not isinstance(record, dict) or "ask" not in record or not isinstance(record.get("round"), int):
            raise RecordsError(f"{rel}:{n}: a record without its ask or its round")
        if record["round"] != file_round:
            raise RecordsError(f"{rel}:{n}: round {record['round']} in the file of round {file_round}")
        yield RecordLine(Token(question, record["round"], rel, n), record)


def _one_of(got: list[RecordLine]) -> RecordLine:
    """The one record of an ask to read: each replacement drops the one record of the round it names."""
    dropped: list[RecordLine] = []
    replaced_rounds: set[int] = set()
    for r in got:
        if "replaces" not in r.record:
            continue
        n = r.record["replaces"]
        if n in replaced_rounds:
            raise RecordsError(f"{_where(r.token)}: a second record replacing round {n} of one ask")
        replaced_rounds.add(n)
        targets = [o for o in got if o is not r and o.record["round"] == n]
        if len(targets) != 1:
            raise RecordsError(f"{_where(r.token)}: replaces round {n}, which holds {len(targets)} records of the "
                               "ask, not one")
        dropped.append(targets[0])
    left = [r for r in got if not any(r is d for d in dropped)]
    if len(left) != 1:
        raise RecordsError(f"{_where((left or got)[-1].token)}: a second record for one ask: which to read is not "
                           "RECORDS' choice")
    return left[0]


def read_records(root: Path, question: str = "q0") -> dict[str, RecordLine]:
    """Every ask's one record in the records directory (or file) *root*, keyed by :func:`key_of`, read for
    *question*.  A record another record of the same ask replaces is not read; every input error (the module's
    docstring) stops the read with its file and line."""
    if not QUESTION.fullmatch(question):
        raise RecordsError(f"{question!r} is not q0 or a Question hash")
    base = root if root.is_dir() else root.parent
    by_ask: dict[str, list[RecordLine]] = {}
    for path in records_files(root):
        for line in _lines(path, base, question):
            by_ask.setdefault(key_of(line.ask), []).append(line)
    return {key: _one_of(got) for key, got in by_ask.items()}
