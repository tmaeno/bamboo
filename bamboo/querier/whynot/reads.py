"""Which rows a question needs, asked as PanDA's table reads (``submit_db_read_request``), and their answers laid out
as a :class:`~.answer.Question`.

The entity's own rows are read first, as some tables are read by what they hold; then the others, in as many requests
as they take, each of which reads the own rows' status and times again.  Where those differ nothing can be said, as the
rows are not of one moment.

A table that was not read whole is left out of the question, which says so of each SELECT on it: it is never taken for
an empty one.  Nothing here calls PanDA.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from .answer import Question
from .book import ANY, Book
from .entity import (
    AS_TEXT,
    CHANGES,
    ENTITIES,
    LINKED,
    NEVER_READ,
    TASK,
    Entity,
)

#: The most queries PanDA takes in one request.
MOST_QUERIES = 10

#: What became of a table.
WHOLE, CUT, NOT_ALLOWED, NOT_READ = "whole", "cut", "not-allowed", "not-read"

_FROM = re.compile(r"(?i)\bFROM\b")
_WORD = re.compile(r"\w+")

Query = dict[str, Any]
Row = Mapping[str, Any]


@dataclass
class Table:
    """What became of one table, and why where it was not read whole."""

    name: str
    state: str
    rows: int = 0
    why: str = ""


@dataclass
class Laid:
    """The rows read.  *question* is None where the entity's own rows changed between the requests, or there are none."""

    question: Optional[Question]
    tables: list[Table]
    as_of: list[str]
    changed: bool
    statuses: list[str]  #: what the entity's own rows held in the first reading
    own_read: bool  #: whether every live table its own row may stand in was read whole


class Reading:
    """The rows of one question being read: :meth:`requests` gives one request after the other, and :meth:`took` must
    be given the answer to each before the next is asked for."""

    def __init__(self, book: Book, entity: str, key: int, to: str):
        self.book, self.entity, self.key, self.to = book, ENTITIES[entity], key, to
        self._needs = needs(book, self.entity, to)
        own = (*self.entity.tables, *self.entity.old_tables)
        self._own = [t for t in own if t in self._needs]
        self._rows: dict[str, list[Row]] = {}  # of the tables read whole
        self._tables: dict[str, Table] = {}
        self._as_of: list[datetime.datetime] = []
        self._changed = False
        self._asked: list[tuple[str, Query]] = []

    def requests(self) -> Iterator[list[Query]]:
        left = set(self._needs) - set(self._own)
        yield self._request([(t, self._read(t, *self._by_id(t))) for t in self._own])
        while left:
            ready = {t: by for t in sorted(left) if (by := self._by(t)) is not None}
            asked = []
            for name, (column, values) in ready.items():
                if values:
                    asked.append((name, self._read(name, column, values)))
                else:  # nothing to ask by, so no row is joined
                    self._rows[name] = []
                    self._tables[name] = Table(name, WHOLE)
            # what hangs on a table not read cannot be asked for
            for name in left - set(ready) if not ready else ():
                why = "never read" if name in NEVER_READ else "nothing to read it by"
                self._tables[name] = Table(name, NOT_READ, why=why)
            left = left - set(ready) if ready else set()
            held = [t for t in self._own if t in self._rows]
            room = MOST_QUERIES - len(held)
            for start in range(0, len(asked), room):
                again = [("", self._again(t)) for t in held]
                yield self._request(again + asked[start : start + room])

    def _request(self, asked: list[tuple[str, Query]]) -> list[Query]:
        self._asked = asked
        return [query for _, query in asked]

    def took(self, data: Optional[Mapping[str, Any]]) -> None:
        """data: the ``data`` of the answer, None where the request failed as a whole"""
        answers = data["answers"] if data else [None] * len(self._asked)
        if data:
            self._as_of.append(_time(data["as_of"]))
        for (name, query), answer in zip(self._asked, answers, strict=True):
            table = name or query["tables"][0]
            said, rows = _said(table, answer)
            if name:
                self._tables[name] = said
                if said.state == WHOLE:
                    self._rows[name] = rows
            elif said.state != WHOLE or self._marks(rows) != self._marks(
                self._rows[table]
            ):  # one that could not be read again may have changed
                self._changed = True

    def laid(self) -> Laid:
        tables = [self._tables[t] for t in sorted(self._tables)]
        as_of = [f"{at:%Y-%m-%d %H:%M:%S}" for at in self._as_of]
        own = [row for t in self._own for row in self._rows.get(t, ())]
        said = {str(row[self.entity.column]) for row in own}
        held = sorted(said), all(
            t in self._rows for t in self._own if t in self.entity.tables
        )
        if self._changed or not own:
            return Laid(None, tables, as_of, self._changed, *held)
        now = self._as_of[-1]
        rows = {t: [_plain(row, now) for row in held] for t, held in self._rows.items()}
        asked = frozenset((t, self._asked_by(t)) for t in rows)
        question = Question(self.entity.name, self.to, rows, asked)
        return Laid(question, tables, as_of, False, *held)

    # --------------------------------------------------------------------------------- what a table is read by

    def _own_id(self, table: str) -> Optional[str]:
        """The column of the table that holds the entity's own id."""
        columns = self.book.schema.get(table, ())
        return next((c for c in _ids(self.entity) if c in columns), None)

    def _asked_by(self, table: str) -> str:
        """The entity whose rows in the table were asked for."""
        return self.entity.name if self._own_id(table) else TASK.name

    def _by_id(self, table: str) -> tuple[str, list[Any]]:
        column = self._own_id(table)
        assert column is not None
        return column, [self.key]

    def _by(self, table: str) -> Optional[tuple[str, list[Any]]]:
        """The column and the values the table is read by; None where they are not known (yet)."""
        if table in NEVER_READ:
            return None
        if link := LINKED.get(table):
            if link.statuses:
                known = set(self.book.ways[TASK.name]) - {ANY}
                return link.column, sorted(known | self._statuses())
            if link.id_of:
                values = self._id_of(link.id_of)
            else:
                values = self._held(link.of)
            if values and (table, link.column) in AS_TEXT:
                values = [str(v) for v in values]
            return None if values is None else (link.column, values)
        if self._own_id(table):
            return self._by_id(table)
        columns = self.book.schema.get(table, ())
        column = next((c for c in _ids(TASK) if c in columns), None)
        values = self._id_of(TASK.name)
        return None if column is None or values is None else (column, values)

    def _id_of(self, entity: str) -> Optional[list[Any]]:
        """The entity's id, its own or the one of the task a job is of."""
        if entity == self.entity.name:
            return [self.key]
        return self._held([(t, ENTITIES[entity].id.lower()) for t in self._own])

    def _held(self, of: Iterable[tuple[str, str]]) -> Optional[list[Any]]:
        """What the rows read hold in the columns; None where a table with them was not read, or holds no row while
        another of them was not read."""
        found, lacks = set(), False
        for table, column in of:
            if table in self._rows:
                found |= {row.get(column) for row in self._rows[table]}
            elif table in self.book.schema:
                lacks = True
        if lacks and not found:
            return None
        return sorted(found - {None})

    def _statuses(self) -> set[str]:
        rows = [r for t in TASK.tables for r in self._rows.get(t, ())]
        return {r[TASK.column] for r in rows if r.get(TASK.column)}

    # ------------------------------------------------------------------------------------------------ the queries

    def _read(self, table: str, column: str, values: Sequence[Any]) -> Query:
        by = [column, "=", values[0]] if len(values) == 1 else [column, "in", [*values]]
        columns = sorted(self._needs[table] | {column})
        return {"tables": [table], "where": [by], "columns": columns}

    def _again(self, table: str) -> Query:
        """The own row's status, and what tells that it was changed."""
        column, values = self._by_id(table)
        columns = [c for c in (self.entity.column, *CHANGES) if self._has(table, c)]
        return {
            "tables": [table],
            "where": [[column, "=", values[0]]],
            "columns": sorted({column, *columns}),
        }

    def _has(self, table: str, column: str) -> bool:
        return column in self.book.schema[table]

    def _marks(self, rows: Iterable[Row]) -> list[str]:
        kept = (self.entity.column, *CHANGES)
        return sorted(repr([(c, row.get(c)) for c in kept]) for row in rows)


def needs(book: Book, entity: Entity, to: str) -> dict[str, set[str]]:
    """The tables, with the columns, that the SELECTs on the ways to the status read, and those the ids they take come
    from.  The entity's own tables always, and every table others of them are read by.
    """
    ways = book.ways[entity.name]
    ends = {
        e["why"]
        for e in ways.get(to) or ways[ANY]
        if e["end"] in ("select", "by id") and e["why"] in book.forms
    }
    for end in [*ends]:
        for source in book.earlier.get(end, {}).values():
            ends |= {at for at in source["select"] if at in book.forms}
    for end in [*ends]:
        for write in book.own_writes.get(end, ()):
            ends |= {*write.by[1]} if write.by else set()
    out: dict[str, set[str]] = {}
    for end in ends:
        # what stands before the first FROM only comes back
        texts = {_FROM.split(form.text, maxsplit=1)[-1] for form in book.forms[end]}
        writes = book.own_writes.get(end, ())
        texts |= {t for w in writes for t in (w.takes or "", *w.sets, *w.sets.values())}
        words = {w.lower() for text in texts for w in _WORD.findall(text)}
        # a SELECT whose tables the map does not list names them in its text
        for table in book.reads.get(end, {}).get("tables") or words & set(book.schema):
            out.setdefault(table, set()).update(words & set(book.schema.get(table, ())))
    for table in (*entity.tables, *entity.old_tables):
        if table in book.schema:
            out.setdefault(table, set())
    todo = [*out]
    for table in todo:  # grows while it is gone through
        for of, column in _hangs_on(table, book, entity):
            if of in book.schema and of not in out:
                todo.append(of)
            if of in book.schema:
                out.setdefault(of, set()).add(column)
    for table, columns in out.items():
        own = next(
            (e for e in ENTITIES.values() if table in e.tables + e.old_tables), None
        )
        if own:
            wanted = {own.column, *own.ids, *CHANGES}
            columns |= wanted & set(book.schema[table])
    return out


def _hangs_on(table: str, book: Book, entity: Entity) -> Iterable[tuple[str, str]]:
    """The columns of other tables the table is read by."""
    if link := LINKED.get(table):
        if link.of:
            return link.of
        by_task = bool(link.id_of)
    else:
        by_task = not entity.ids & set(book.schema.get(table, ()))
    if by_task and entity is not TASK:
        return [(t, TASK.id.lower()) for t in (*entity.tables, *entity.old_tables)]
    return ()


def _ids(entity: Entity) -> list[str]:
    """The names of its id, the usual one first."""
    usual = entity.id.lower()
    return [usual, *sorted(entity.ids - {usual})]


def _said(name: str, answer: Optional[Mapping[str, Any]]) -> tuple[Table, list[Row]]:
    if answer is None:
        return Table(name, NOT_READ, why="the request failed"), []
    if answer["status"] != "done":
        why = answer.get("rule") or answer.get("code") or answer["status"]
        state = NOT_ALLOWED if why == "unknown_table" else NOT_READ
        return Table(name, state, why=why), []
    rows: list[Row] = [
        {column.lower(): value for column, value in row.items()}
        for table in answer["tables"]
        for row in table["rows"]
    ]
    if answer["truncated"] or not answer["tables"]:
        return Table(name, CUT, len(rows), "cut at the limit"), []
    return Table(name, WHOLE, len(rows)), rows


def _time(value: Any) -> datetime.datetime:
    """A time as the API writes it, on the database's clock, which is UTC."""
    if isinstance(value, dict):
        value = value["__datetime__"]
    found = datetime.datetime.fromisoformat(value)
    if found.tzinfo is not None:
        found = found.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return found


def _plain(row: Row, now: datetime.datetime) -> dict[str, Any]:
    """The row with each time as minutes before *now*."""
    return {
        column: (
            {"ago": round((now - _time(value)).total_seconds() / 60, 3)}
            if isinstance(value, dict) and "__datetime__" in value
            else value
        )
        for column, value in row.items()
    }
