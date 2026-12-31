"""What a def writes to the rows before its own SELECT.

The rows were read before the run.  By the time the SELECT is sent, an UPDATE on an earlier line of the same def may
have changed them, so a SELECT leaves a row out for sure only where it leaves it out as it is now and as each of those
UPDATEs may leave it.  Whether an UPDATE ran is not known; which rows its own WHERE keeps it from is worked out.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple, Optional

from .conditions import CHANGED, Rows, worked
from .statement import NOW, Reader
from .values import literal

#: States of the rows worked out one by one; past them the columns written are not known.
MOST_STATES = 32

_CLOCK = re.compile(r"(?i)CURRENT_DATE|SYSDATE")
_BIND = re.compile(r":(\w+)")
_WORD = re.compile(r"\w+")
_WHERE = re.compile(r"(?i)\bWHERE\b")


class Write(NamedTuple):
    """One text of an UPDATE, with the values the map knows for it."""

    at: str
    table: str
    #: column -> the text it is set to
    sets: Mapping[str, str]
    #: a SELECT of the rows it takes; None where it takes them all
    takes: Optional[str]
    known: Mapping[str, Any]
    #: the entity whose id fixes its rows, and the SELECTs of the same def that are all the id comes from
    by: Optional[tuple[str, tuple[str, ...]]] = None

    def cut(self, sets: Mapping[str, str]) -> Write:
        """The same with these columns alone, and the values they and the rows it takes need."""
        used = {
            b.lower()
            for b in _BIND.findall(" ".join([*sets.values(), self.takes or ""]))
        }
        return self._replace(
            sets=sets, known={k: v for k, v in self.known.items() if k in used}
        )


def write_of(at: str, statement: Any, known: Mapping[str, Any]) -> Optional[Write]:
    """statement: the map's record of an UPDATE of one table"""
    text, tables = statement["text"], statement["tables"]
    sets = [s for s in statement["sets"] or () if s.get("column")]
    if len(tables) != 1 or not sets:
        return None
    table = tables[0]["table"]["name"].lower()
    said = {
        s["column"]["column"].lower(): _of(text, s.get("value")) or "(not read)"
        for s in sets
    }
    ends = [s["value"]["end"] for s in sets if s.get("value")]
    where = _WHERE.search(text, max(ends, default=0))
    takes = f"SELECT 1 FROM {table} WHERE {text[where.end() :]}" if where else None
    return Write(at, table, said, takes, known).cut(said)


def _of(text: str, span: Optional[Mapping[str, int]]) -> str:
    return text[span["start"] : span["end"]].strip() if span else ""


def states(rows: Rows, writes: Sequence[Write], reader: Reader) -> list[Rows]:
    """The rows as they are now, first, and in each way the writes may leave them, in whatever order they run."""
    held = [rows]
    seen = {_key(rows)}
    for state in held:  # grows while it is gone through
        for write in writes:
            if write.table not in rows.given:
                continue
            for made in _written(state, write, reader):
                if _key(made) not in seen:
                    seen.add(_key(made))
                    held.append(made)
                if len(held) > MOST_STATES:
                    return [rows, _all_changed(rows, writes)]
    return held


def changed(held: Sequence[Rows]) -> list[str]:
    """``table.column`` of what differs between the states"""
    now = held[0].given
    return sorted(
        {
            f"{table}.{column}"
            for state in held[1:]
            for table, found in state.given.items()
            for row, was in zip(found, now[table], strict=True)
            for column, value in row.items()
            if column not in was or repr(value) != repr(was[column])
        }
    )


def _key(rows: Rows) -> str:
    return repr(sorted(rows.given.items()))


def _written(rows: Rows, write: Write, reader: Reader) -> Iterator[Rows]:
    """The rows after the write, once for each group of them it may take on its own.  Rows that are alike in every
    column its WHERE names are taken together or not at all."""
    held = rows.given[write.table]
    asked = set(_WORD.findall((write.takes or "").lower()))
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(held):
        alike = repr(sorted((c, v) for c, v in row.items() if c in asked))
        groups.setdefault(alike, []).append(i)
    for taken in groups.values():
        if write.takes is not None:
            alone = Rows({**rows.given, write.table: [held[taken[0]]]})
            state = worked(reader, write.takes, write.known, alone).state
            if state in ("not", "empty"):
                continue
        out = list(held)
        for i in taken:
            out[i] = held[i] | {
                c: _value(t, held[i], c, write) for c, t in write.sets.items()
            }
        yield Rows({**rows.given, write.table: out})


def _all_changed(rows: Rows, writes: Iterable[Write]) -> Rows:
    given: dict[str, list[dict[str, Any]]] = dict(rows.given)
    for write in writes:
        if write.table in given:
            given[write.table] = [
                {**row, **dict.fromkeys(write.sets, CHANGED)}
                for row in given[write.table]
            ]
    return Rows(given)


def _value(text: str, row: Mapping[str, Any], column: str, write: Write) -> Any:
    """What the row holds in the column after the write; CHANGED where that is not known."""
    if _CLOCK.fullmatch(text):
        return {"ago": 0}
    if text.upper() == "NULL":
        return None
    if bind := _BIND.fullmatch(text):
        value = write.known.get(bind[1].lower(), CHANGED)
        if isinstance(value, float):  # a time is a day of the clock
            was = row.get(column)
            if not (isinstance(was, dict) and "ago" in was):
                return CHANGED
            return {"ago": (NOW - value) * 1440}
        return value
    if re.fullmatch(r"\w+", text) and text.lower() in row:
        return row[text.lower()]
    if re.fullmatch(r"'[^']*'|\d+", text):
        return literal(text)
    return CHANGED
