"""Which INSERTs make a row under an id that a sequence gives (M9 stage 1c).

A row made so is of an object that was not there before: no sequence gives one id twice.  A reader who asks whether a
statement may have made the row it looks at sets such an INSERT aside where the row's id is older than the run.

One record per INSERT text and run, every one of them (:class:`NewRow`): the columns of the table's identity (its
primary key less the dated ones) that a sequence fills there, or why none is said to be.  Two things say it:

- the text's own ``X.nextval``, standing alone for the column (``ATLAS_PANDAMETA.USERS_ID_SEQ.nextval``);
- a hole in which a spec class's ``bindValuesExpression``, or its ``columnNames`` for an INSERT ... SELECT
  (duplicateFilesForReuse_JEDI), writes the sequence of its ``_seqAttrMap``
  (:data:`bamboo.codemap.panda.columnmethods.DB_ASSIGNED`): the rendering of the text says so of the hole.  On mysql
  the same body writes NULL there, for a column that counts up by itself: a new id as well.

One such column is enough: a row with a new value in one column of its identity is a new row.  What is not read: an id
fetched from a sequence before and handed over by a bind (the ``fileID`` of insertFilesForDataset_JEDI's bulk INSERT).  The
record says that a bind gives it, no more.  A MERGE is no INSERT here.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Collection, Iterable, Mapping, Optional

from bamboo.codemap.panda.columnmethods import DB_ASSIGNED
from bamboo.codemap.sql import keys as sql_keys
from bamboo.codemap.sql.keys import ColumnKey, StatementKey, TableKey
from bamboo.codemap.sql.statement import Statement, TextSpan

#: Why no column is said to be a sequence's (closed, in this order: the first that holds of a column of the identity).
MAY_BE_LEFT_OUT = "a sequence gives it, in a part that a run may leave out"
BY_BIND = "a bind gives it"
BY_HOLE = "the code fills it"
BY_OTHER = "the text gives it another value"
NOT_NAMED = "the text does not name it"
NO_IDENTITY = "the table has no key read"
NO_TABLE = "the text's table or columns are not read"
WHYS = (MAY_BE_LEFT_OUT, BY_BIND, BY_HOLE, BY_OTHER, NOT_NAMED, NO_IDENTITY, NO_TABLE)

#: The keys-schema versions whose dumps hold the records: an older one's silence says nothing.
NEW_ROW_KEYS = ("0.45.51", "0.45.52", "0.45.53", "0.45.54", "0.45.55", "0.45.56", "0.45.57")

_NEXT = re.compile(r"(?:[\w{}$#]+\.)+nextval", re.I)


class NewRowsMissing(ValueError):
    """A dump older than :data:`NEW_ROW_KEYS`."""


@dataclass(frozen=True, slots=True)
class NewRow:
    """What an INSERT gives the identity of the row it makes: *by_sequence*, the columns of it that a sequence fills;
    where there is none, *why* (:data:`WHYS`).  *table* is None where the text's is not read."""

    statement: StatementKey
    table: Optional[TableKey]
    by_sequence: tuple[ColumnKey, ...] = ()
    why: Optional[str] = None

    def __post_init__(self) -> None:
        if bool(self.by_sequence) == (self.why is not None) or self.why not in (None, *WHYS):
            raise ValueError(f"a new row says its columns or why none: {self}")


def new_rows(statements: Iterable[Statement], whys: Mapping[StatementKey, Mapping[TextSpan, str]],
             identity_of: Callable[[str], Collection[str]]) -> list[NewRow]:  # fmt: skip
    """The record of each INSERT of *statements*, in their order.  *whys*: why the code fills each hole of a text
    (:func:`bamboo.codemap.panda.sqlruns.statement_records`); *identity_of*: a table's identity, by its name."""
    return [_read(one, whys.get(one.key, {}), identity_of) for one in statements if one.op == "insert"]


def _read(statement: Statement, whys: Mapping[TextSpan, str], identity_of: Callable[[str], Collection[str]]) -> NewRow:
    tables = {one.column.table for one in statement.sets}
    if len(tables) != 1:
        return NewRow(statement.key, None, why=NO_TABLE)
    (table,) = tables
    identity = sorted(one.lower() for one in identity_of(table.name))
    if not identity:
        return NewRow(statement.key, table, why=NO_IDENTITY)
    given = {one.column.column.lower(): one for one in statement.sets}
    found: list[ColumnKey] = []
    met: set[str] = set()
    for name in identity:
        one = given.get(name)
        if one is None or one.value is None:
            met.add(NOT_NAMED if one is None else BY_OTHER)
            continue
        text = statement.text[one.value.start : one.value.end]
        sequence = one.kind != "literal" and _NEXT.fullmatch(text.strip()) or whys.get(one.value) == DB_ASSIGNED
        if sequence and not one.may:
            found.append(one.column)
        else:
            met.add(MAY_BE_LEFT_OUT if sequence else BY_BIND if one.kind == "bind" else BY_HOLE if text == "{}" else BY_OTHER)
    if found:
        return NewRow(statement.key, table, tuple(found))
    return NewRow(statement.key, table, why=next(why for why in WHYS if why in met))


def counts_of(rows: Iterable[NewRow]) -> dict[str, int]:
    return dict(sorted(Counter(one.why or "by a sequence" for one in rows).items()))


def new_row_json(one: NewRow) -> dict[str, Any]:
    return {"statement": sql_keys.to_json(one.statement),
            "table": sql_keys.to_json(one.table) if one.table is not None else None,
            "by_sequence": [sql_keys.to_json(column) for column in one.by_sequence], "why": one.why}  # fmt: skip


def new_rows_of(fragment: Any) -> dict[StatementKey, NewRow]:
    """The fragment's records, by the INSERT."""
    version = getattr(fragment, "keys_schema", None)
    if version not in NEW_ROW_KEYS:
        raise NewRowsMissing(f"keys schema {version!r} says of no INSERT what gives its row's id ({NEW_ROW_KEYS})")
    found: dict[StatementKey, NewRow] = {}
    for one in fragment.new_rows:
        key = sql_keys.from_json(one["statement"], "StatementKey")
        table = sql_keys.from_json(one["table"], "TableKey") if one["table"] is not None else None
        columns = tuple(sql_keys.from_json(column, "ColumnKey") for column in one["by_sequence"])
        assert isinstance(key, StatementKey) and (table is None or isinstance(table, TableKey))
        found[key] = NewRow(key, table, tuple(one for one in columns if isinstance(one, ColumnKey)), one["why"])
    return found
