"""ROWS (design B.2), part R0 (PLACE's build note, R1155): the laid row's identity value, the one value every
family table holding the row shares.

The rows file lays a class's row (``rows[<class>][<laid column>] = {value, source, as_of, clock}``, with
``classes[<class>]`` its spec class) without naming which of the family's tables held it: that is INTAKE's (B.1,
M2b; history M3).  So R0 answers ``Env.value(ColumnKey(t, c))`` only where

- t is a table whose TableRecord.rows_of is the laid class (not spec_class: a side table such as jobparamstable
  carries spec_class JobSpec but holds no JobSpec row), and
- c is one of t's TableRecord.identity columns (the key less a dated partition column; key would hand out a laid
  modificationtime as a key value), matched to a laid column by an identity_attrs attribute whose lowered name is the
  column, else by the lowered name -- never by position (R1157).

Every other column, a class no table's rows_of names, a table with no identity, or an identity column the rows file
does not lay, is not known: :meth:`KeyValues.why` says which.  The table and the column come from the map's
TableRecords; the only spelling rule here is the lowering ColumnKey itself requires.  No map module beyond the
public sql.keys is imported; the TableRecords are handed in (DRIVER reads them from the dump).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Protocol, Sequence

from bamboo.codemap.sql.keys import ColumnKey, TableKey


class TableRecordLike(Protocol):
    """What R0 reads of the map's TableRecord."""

    @property
    def name(self) -> str: ...
    @property
    def rows_of(self) -> str: ...
    @property
    def identity(self) -> Sequence[str]: ...
    @property
    def identity_attrs(self) -> Sequence[str]: ...


@dataclass(frozen=True)
class RowsToken:
    """Where a laid value was read (the output contract's Token, ``source: "rows"``)."""

    round: int
    file: str
    at: str

    def to_json(self) -> dict[str, Any]:
        return {"source": "rows", "round": self.round, "file": self.file, "at": self.at}


@dataclass(frozen=True)
class Laid:
    value: Any
    token: RowsToken


@dataclass
class KeyValues:
    """The identity values R0 answers, by ColumnKey, and why the rest is not known."""

    values: dict[ColumnKey, Laid] = field(default_factory=dict)
    not_known: list[str] = field(default_factory=list)

    def value(self, key: ColumnKey) -> Laid | None:
        return self.values.get(key)

    def why(self) -> list[str]:
        return list(self.not_known)


def _pointer(*parts: str) -> str:
    """A JSON Pointer (RFC 6901) to the laid entry."""
    return "".join("/" + p.replace("~", "~0").replace("/", "~1") for p in parts)


def identity_column(table: TableRecordLike, attr: str) -> str | None:
    """The identity column of *table* an attribute named *attr* holds, by R0's one pairing rule: the column whose
    lowered name is the attribute's lowered name (identity_attrs spells the attribute; never paired by position,
    R1157).  P-d2's condition (1) reads the same rule (tieholds)."""
    for column in table.identity:
        if column.lower() == attr.lower():
            return column
    return None


def key_values(rows: Mapping[str, Any], tables: Iterable[TableRecordLike], round_: int, file: str) -> KeyValues:
    """The laid rows' identity values, per table holding that class's rows."""
    out = KeyValues()
    tables = list(tables)
    classes = rows.get("classes") or {}
    for laid_class, columns in sorted((rows.get("rows") or {}).items()):
        spec = classes.get(laid_class)
        holders = [t for t in tables if spec and t.rows_of == spec]
        if not holders:
            out.not_known.append(f"{laid_class}: no table's rows_of names {spec!r}")
            continue
        by_lower = {str(c).lower(): str(c) for c in columns}
        for t in holders:
            if not t.identity:
                out.not_known.append(f"{laid_class}: {t.name} has no identity")
                continue
            # an attribute names a column only where its lowered name is the column: identity_attrs is never paired
            # with identity by position, whose order the record does not promise (R1157)
            attrs: dict[str, str] = {}
            for spelled in t.identity_attrs:
                if "." in spelled:
                    attr = spelled.split(".", 1)[1]
                    paired = identity_column(t, attr)
                    if paired is not None:
                        attrs[paired] = attr
            for column in t.identity:
                name = attrs.get(column)
                laid = name if name is not None and name in columns else by_lower.get(column.lower())
                if laid is None:
                    out.not_known.append(f"{laid_class}: {t.name}.{column} is not laid")
                    continue
                entry = columns[laid]
                out.values[ColumnKey(TableKey(t.name.lower()), column.lower())] = Laid(
                    entry.get("value") if isinstance(entry, Mapping) else entry,
                    RowsToken(round_, file, _pointer("rows", laid_class, laid, "value")))
    return out
