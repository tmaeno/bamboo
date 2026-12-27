"""The columns a spec attribute lives in (spec 1.4 ``SpecColumn``) and the name a question gives it by (spec 1.3
``attribute_named``): M3 row 1, plan_row1 d2 (the auditor's R1617 - R1619).

One record per (attribute, column), built from the DDL and the corpus's spec classes, with the *role* the column has:

- ``row``: the table holds the class's rows -- every attribute the class declares is one of its columns
  (:func:`bamboo.codemap.panda.recognizers.tables.rows_of`: ``jobsActive4`` for ``JobSpec``) --, and the corpus or
  the archive's jobs use it (:func:`held`): ``GLOBAL_SHARES_AUDIT`` has every column of ``Share`` and holds what a
  trigger notes of it, and ``jobsWaiting4`` is a table nothing reads or writes any more (R1718 2);
- ``side``: a table keyed by a row of the class holds this attribute's value for it -- a table the build learned the
  class by (an ``INSERT`` or a ``SELECT`` of its object), and an attribute the class's ``valuesMap`` leaves out of its
  own rows (``JobSpec._suppAttrs``: ``jobParameters`` in ``jobParamsTable``, ``metadata`` in ``metaTable``; R814 1 (b));
- ``key``: such a side table's identity column.  It names the class's row and is no column of it: a condition on it ties
  the side table's row to that row, and a write of it writes no attribute.

A side table's other columns are its own row's: ``metaTable.modificationTime`` is when that row was written, not
``JobSpec.modificationTime``, though the names agree.

A table the DDL does not declare is read by the learned class alone, every attribute a ``row`` one: with no columns to
compare, a side table cannot be told from the class's own.

The readings -- :meth:`SpecColumns.attribute_of`, :meth:`SpecColumns.columns_of`, :meth:`SpecColumns.tables_of`,
:func:`attribute_named` -- read the records alone, a build's or a dump's.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Optional

from bamboo.codemap.core.keys import AttributeKey, DefKey, KeyFormError, ModuleTable
from bamboo.codemap.core.keys import from_json as key_from_json
from bamboo.codemap.core.keys import to_json as key_json
from bamboo.codemap.sql import keys as sql_keys
from bamboo.codemap.sql.keys import ColumnKey, TableKey

ROW = "row"
SIDE = "side"
KEY = "key"
ROLES = (ROW, SIDE, KEY)

#: The keys-schema versions whose fragments carry the SpecColumn records in this meaning.
SPEC_COLUMN_KEYS = ("0.45.26", "0.45.27", "0.45.28", "0.45.29", "0.45.30", "0.45.31", "0.45.32",
                    "0.45.33", "0.45.34", "0.45.35", "0.45.36", "0.45.37", "0.45.38",
                    "0.45.39", "0.45.41", "0.45.42", "0.45.43", "0.45.45", "0.45.46",
                    "0.45.47", "0.45.48", "0.45.49", "0.45.50", "0.45.51", "0.45.52", "0.45.53", "0.45.54", "0.45.55", "0.45.56", "0.45.57")  # fmt: skip


@dataclass(frozen=True)
class SpecColumn:
    """The *column* a spec *attribute* lives in, and how (:data:`ROLES`; the module)."""

    attribute: AttributeKey
    column: ColumnKey
    role: str

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise KeyFormError(f"a SpecColumn's role is one of {ROLES}, not {self.role!r}")


class SpecColumnsMissing(LookupError):
    """The fragment's keys schema carries no SpecColumn records in this meaning (an older or unstamped dump)."""


def build(
    declared: Mapping[str, Iterable[str]],
    owners: Mapping[str, Iterable[DefKey]],
    schema: Mapping[str, frozenset[str]],
    learned: Callable[[str], Iterable[str]],
    identity: Callable[[str], Iterable[str]],
    overridden: Callable[[DefKey], Iterable[str]],
) -> list[SpecColumn]:
    """The records.  *declared*: each spec class's attributes, by its name; *owners*: the definitions of that name (each
    gets its records, so a name of two definitions settles on neither); *schema*: the DDL's columns by table, lowered;
    *learned*: the tables the corpus showed holding a class, by its name (``SpecAttributor.tables_of``); *identity*: a
    table's identity columns, lowered; *overridden*: the attributes a class's ``valuesMap`` leaves out of its rows."""
    from bamboo.codemap.panda.recognizers.tables import rows_of

    lowered = {cls: frozenset(name.lower() for name in names) for cls, names in declared.items()}
    rows: dict[str, set[str]] = {}
    for table, columns in schema.items():
        cls = rows_of(columns, lowered)
        if cls:
            rows.setdefault(cls, set()).add(table.lower())
    found: dict[tuple[AttributeKey, ColumnKey], str] = {}
    for cls, names in declared.items():
        sides = {table.rsplit(".", 1)[-1].lower() for table in learned(cls)} - rows.get(cls, set())
        unseen = {table for table in sides if table not in schema}
        for owner in owners.get(cls, ()):
            kept = frozenset(overridden(owner))
            for name in names:
                attribute, column = AttributeKey(owner, name), name.lower()
                for table in rows.get(cls, set()) | unseen:
                    found[attribute, ColumnKey(TableKey(table), column)] = ROW
                for table in sides - unseen:
                    if column not in schema[table]:
                        continue
                    if name in kept:
                        found[attribute, ColumnKey(TableKey(table), column)] = SIDE
                    elif column in identity(table):
                        found[attribute, ColumnKey(TableKey(table), column)] = KEY
    return sorted((SpecColumn(a, c, role) for (a, c), role in found.items()), key=_order)


def held(records: Iterable[SpecColumn], named: Iterable[str],
         archived: Optional[Mapping[str, Any]]) -> list[SpecColumn]:  # fmt: skip
    """The *records* but the ``row`` ones of a table no statement of the corpus names (*named*: the statements' tables)
    and no archive fact of *archived* copies into: its columns are a class's by their names alone.  A statement whose
    table is not read names none; writers_of has its own cause for a write by one."""
    used = {_bare(one) for one in named} | {_bare(str(one["target"])) for one in (archived or {}).get("tables", ())}
    return [one for one in records if one.role != ROW or _bare(one.column.table.name) in used]


def _bare(table: str) -> str:
    return table.rsplit(".", 1)[-1].lower()


def _order(one: SpecColumn) -> tuple[Any, ...]:
    owner = one.attribute.owner
    module = getattr(getattr(owner, "module", None), "path", "")
    return (getattr(owner, "qualname", ""), module, getattr(owner, "ordinal", 0), one.attribute.name,
            one.column.table.name, one.column.column)  # fmt: skip


class SpecColumns:
    """The records, read by column, by attribute and by class."""

    def __init__(self, records: Iterable[SpecColumn]) -> None:
        self.records: tuple[SpecColumn, ...] = tuple(records)
        self._by_column: dict[ColumnKey, list[SpecColumn]] = {}
        self._by_attribute: dict[AttributeKey, list[SpecColumn]] = {}
        self._rows: dict[str, set[str]] = {}
        self._sides: dict[tuple[str, str], set[str]] = {}
        for one in self.records:
            self._by_column.setdefault(one.column, []).append(one)
            self._by_attribute.setdefault(one.attribute, []).append(one)
            cls = _class_name(one.attribute.owner)
            if one.role == ROW:
                self._rows.setdefault(cls, set()).add(one.column.table.name)
            elif one.role == SIDE:
                self._sides.setdefault((cls, one.attribute.name), set()).add(one.column.table.name)

    @classmethod
    def of_fragment(cls, fragment: Any) -> SpecColumns:
        """The records *fragment* carries, a build's or a dump's.  Raises :class:`SpecColumnsMissing` on one whose keys
        schema does not carry them, rather than answer that no column holds anything."""
        version = getattr(fragment, "keys_schema", None)
        if version not in SPEC_COLUMN_KEYS:
            raise SpecColumnsMissing(f"keys schema {version!r} carries no SpecColumn records ({SPEC_COLUMN_KEYS})")
        return cls(spec_column_from_json(one) for one in fragment.spec_columns)

    def attribute_of(self, column: ColumnKey, written: bool = False) -> Optional[AttributeKey]:
        """The attribute *column* holds: read in a condition, or *written* -- where a ``key`` column holds none, since
        what is written there names a row and changes no attribute of it.  None where no record names the column, and
        where two attributes claim it (a class name of two definitions, two names differing by case only)."""
        held = {one.attribute for one in self._by_column.get(_folded(column), ()) if not (written and one.role == KEY)}
        return next(iter(held)) if len(held) == 1 else None

    def columns_of(self, attribute: AttributeKey, keys: bool = False) -> tuple[ColumnKey, ...]:
        """The columns *attribute* lives in, its ``key`` ones only with *keys*."""
        return tuple(one.column for one in self._by_attribute.get(attribute, ()) if keys or one.role != KEY)

    def tables_of(self, classes: Iterable[Any], attribute: str) -> set[str]:
        """The tables (lowered) a write of *attribute* on an object of one of *classes* reaches: those holding the rows
        of any of them, and the side tables keeping this attribute's value."""
        found: set[str] = set()
        for name in {_class_name(one) for one in classes}:
            found |= self._rows.get(name, set()) | self._sides.get((name, attribute), set())
        return found


def _class_name(owner: Any) -> str:
    name = getattr(owner, "qualname", owner if isinstance(owner, str) else "")
    return str(name).rsplit(".", 1)[-1]


def _folded(column: ColumnKey) -> ColumnKey:
    return ColumnKey(TableKey(column.table.name.rsplit(".", 1)[-1].lower()), column.column.lower())


@dataclass(frozen=True)
class Named:
    """:func:`attribute_named`'s answer: the *attribute* where the text settles on one; else None, the *candidates*
    there are, and the *reason*."""

    attribute: Optional[AttributeKey]
    candidates: tuple[AttributeKey, ...] = ()
    reason: str = ""


#: :class:`Named` reasons, closed.
NOT_CLASS_DOT_ATTRIBUTE = "not of the form Class.attribute"
CLASS_NOT_HELD = "no spec class of that name has a table"
ATTRIBUTE_NOT_HELD = "the class declares no such attribute"
SPELLED_OTHERWISE = "only a name differing by case"
TWO_DEFINITIONS = "the class name has more than one definition"
NAMED_REASONS = (NOT_CLASS_DOT_ATTRIBUTE, CLASS_NOT_HELD, ATTRIBUTE_NOT_HELD, SPELLED_OTHERWISE, TWO_DEFINITIONS)


def attribute_named(columns: SpecColumns, text: str) -> Named:
    """The attribute ``Class.attribute`` names, as a run's question spells it (``JobSpec.jobStatus``).  Settles only on
    the exact spelling of one definition's attribute; anything else is None with its reason and the candidates."""
    cls, dot, name = text.partition(".")
    if not dot or not cls or not name or "." in name:
        return Named(None, (), NOT_CLASS_DOT_ATTRIBUTE)
    of_class = [a for a in columns._by_attribute if _class_name(a.owner) == cls]
    if not of_class:
        return Named(None, (), CLASS_NOT_HELD)
    exact = tuple(a for a in of_class if a.name == name)
    if len(exact) == 1 and len({a.owner for a in of_class}) == 1:
        return Named(exact[0])
    if exact:
        return Named(None, exact, TWO_DEFINITIONS)
    near = tuple(a for a in of_class if a.name.lower() == name.lower())
    return Named(None, near, SPELLED_OTHERWISE if near else ATTRIBUTE_NOT_HELD)


# --- JSON ---


def spec_column_json(one: SpecColumn, table: Optional[ModuleTable] = None) -> dict[str, Any]:
    return {"attribute": key_json(one.attribute, table), "column": sql_keys.to_json(one.column), "role": one.role}


def spec_column_from_json(value: Mapping[str, Any], table: Optional[ModuleTable] = None) -> SpecColumn:
    if set(value) != {"attribute", "column", "role"}:
        raise KeyFormError(f"a SpecColumn's fields are attribute, column and role, not {sorted(value)}")
    attribute = key_from_json(value["attribute"], "AttributeKey", table)
    column = sql_keys.from_json(value["column"], "ColumnKey")
    assert isinstance(attribute, AttributeKey) and isinstance(column, ColumnKey)
    return SpecColumn(attribute, column, value["role"])
