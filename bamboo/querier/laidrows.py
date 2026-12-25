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

import datetime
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


# --- R1: the value reading (design 3.15.102; the auditor's R1580 - R1582) ---------------------------------------------
#
# Env.value for any laid column of the subject's row.  The rows file does not name which table held the row, so where
# the laid class's tables have an archive a value may be an ARCH-only copy's, stale in the columns updated after the
# copy (3.15.95 / 3.15.98).  The archive's rule per spec class is handed in (DRIVER takes it from the map's archive
# part): free (no archive: jedi_tasks), the time rule (jobsArchived4's family, whose partition key the corpus never
# updates after the copy), or withhold (filesTable4 and the others, whose modificationtime is updated).  Under the time
# rule a row fetched at R with partition-key value m read its live copy where R < trunc(m) + 1 day (the partition's
# name, its upper bound) + the copy's days + the drop's days - a day's margin (the database tests its own local clock,
# m is naive UTC; R1581), so trunc(m) + 3 days with the facts' 1 and 2.  Outside the bound, or where m or R is not laid,
# every column withholds: the columns that may differ are the map's to list, and no view publishes them yet, so R1
# withholds them all (stricter than 3.15.102's ten).  A value read under the time rule rests on archive-as-stamped-ddl
# and identity-names-one-object, both assumed.  The pair rule over a task's job rows is group_by_identity.

FREE, TIME_RULE, WITHHOLD = "free", "time rule", "withhold"
ARCHIVE_KEY, IDENTITY_KEY, ASSUMED = "archive-as-stamped-ddl", "identity-names-one-object", "assumed"
NOT_LAID, MAY_BE_ARCH_ONLY, NO_TIME = "not laid", "may be ARCH-only", "the partition key or the fetch time not laid"
NO_TABLE = "no table's rows_of names the laid class"
MARGIN = datetime.timedelta(days=1)


class ArchiveRuleLike(Protocol):
    """The archive's rule per spec class, from the map's archive part (step 10's facts): FREE, TIME_RULE or WITHHOLD,
    and the facts' days (copy when TRUNC(sysdate - name) >= copy_days; drop at least drop_days after the copy).

    DRIVER's lock (R1583 3): where life_of's ``archive_read`` is False -- no archive facts stamped, "not read", never
    "nothing archived" -- rule_of gives WITHHOLD for every class held in more than one table.  Only with archive_read
    True may a class be FREE (no archived table) or TIME_RULE; an empty archive part never makes one FREE."""

    def rule_of(self, spec_class: str) -> str: ...
    @property
    def copy_days(self) -> int: ...
    @property
    def drop_days(self) -> int: ...


class RowsTableLike(TableRecordLike, Protocol):
    """R1 also reads the TableRecord's partition key as the rows_of class's attribute (``JobSpec.modificationTime``)."""

    @property
    def partitioned_by_attrs(self) -> Sequence[str]: ...


@dataclass(frozen=True)
class ValueAnswer:
    """Env.value's answer: the laid value with the premises it rests on, or None and why."""

    laid: Laid | None
    premises: tuple[tuple[str, str], ...] = ()
    why: str | None = None


def live_bound(m: datetime.datetime, archive: ArchiveRuleLike) -> datetime.datetime:
    """The fetch time before which a row of partition-key value *m* still had its live copy (module comment)."""
    day = datetime.datetime.combine(m.date(), datetime.time())
    return day + datetime.timedelta(days=1 + archive.copy_days + archive.drop_days) - MARGIN


def when(text: Any) -> datetime.datetime | None:
    """A laid time as naive UTC (R1583 2): an ISO text with a zone converted to UTC, one with none taken as UTC."""
    if not text:
        return None
    try:
        at = datetime.datetime.fromisoformat(str(text).strip())
    except ValueError:
        return None
    if at.tzinfo is not None:
        at = at.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return at


def value(rows: Mapping[str, Any], tables: Iterable[RowsTableLike], key: ColumnKey, archive: ArchiveRuleLike,
          round_: int, file: str) -> ValueAnswer:
    """The laid value of *key*'s column for the subject row of the class *key*'s table holds (module comment)."""
    tables = list(tables)
    classes = rows.get("classes") or {}
    for laid_class, columns in sorted((rows.get("rows") or {}).items()):
        spec = classes.get(laid_class)
        holders = [t for t in tables if spec and t.rows_of == spec and t.name.lower() == key.table.name]
        if not holders:
            continue
        by_lower = {str(c).lower(): str(c) for c in columns}
        laid = by_lower.get(key.column)
        if laid is None:
            return ValueAnswer(None, why=f"{NOT_LAID}: {laid_class}.{key.column}")
        entry = columns[laid]
        got = Laid(entry.get("value") if isinstance(entry, Mapping) else entry,
                   RowsToken(round_, file, _pointer("rows", laid_class, laid, "value")))
        rule = archive.rule_of(str(spec))
        if rule == FREE:
            return ValueAnswer(got)
        if rule == TIME_RULE:
            # the partition attribute of the class's archived tables (R1583 1), whatever table the key names: a live
            # jobsactive4 row is not ARCH-only at all, and a jobsArchived4 copy's modificationtime is its partition key
            parts = {a.split(".", 1)[1] for t in tables if t.rows_of == spec
                     for a in t.partitioned_by_attrs if "." in a}
            part = next(iter(parts)) if len(parts) == 1 else None
            stamp = columns.get(by_lower.get(part.lower(), "")) if part else None
            m = when(stamp.get("value") if isinstance(stamp, Mapping) else None)
            fetched = when(entry.get("as_of") if isinstance(entry, Mapping) else None)
            if m is None or fetched is None:
                return ValueAnswer(None, why=NO_TIME)
            if fetched < live_bound(m, archive):
                return ValueAnswer(got, ((ARCHIVE_KEY, ASSUMED), (IDENTITY_KEY, ASSUMED)))
        return ValueAnswer(None, why=MAY_BE_ARCH_ONLY)
    return ValueAnswer(None, why=NO_TABLE)


def group_by_identity(rows: Iterable[Mapping[str, Any]], identity: str, read: Sequence[str]
                      ) -> tuple[dict[Any, Mapping[str, Any]], tuple[tuple[Any, str], ...]]:
    """A task's job rows as objects (3.15.95 / 3.15.98): rows sharing *identity*'s value are copies of one object, the
    first kept; a pair that differs in a column of *read* breaks identity-names-one-object for that pair, named as
    (identity value, column) -- the reading resting on it stops.  A count counts the objects."""
    objects: dict[Any, Mapping[str, Any]] = {}
    broken: list[tuple[Any, str]] = []
    for row in rows:
        one = row.get(identity)
        if one in objects:
            broken.extend((one, column) for column in read if objects[one].get(column) != row.get(column))
        else:
            objects[one] = row
    return objects, tuple(dict.fromkeys(broken))


# --- R2: the raw laid value and the history rows (designs 3.15.104 and 3.15.105) --------------------------------------
#
# The rows file lays the asked row's status log as ``statuslog.states``, each state under the file's own names, not the
# table's: ``status`` (the followed attribute's value), ``time_extended`` (the finest clock the table has; the partition
# time where that is NULL), ``time`` (the partition time cut to its second), and the other columns by their names.  So
# the followed attribute is read from ``status`` and any other by its lowered name.  Rows are ordered by the fine time.
# A time with no fraction is a whole second (the file cannot say which clock it came from), and two rows of one second
# whose order it cannot settle are refused where their values differ: an order guessed there would be a stay invented.
# ``host`` is the row's modificationHost, the machine of the run that wrote it.  No row is missing between the section's
# ``retained_from`` (older partitions are dropped, or were not asked for) and its ``as_of``.

NO_HISTORY_LAID, NO_ROW_TIME = "no status log laid for the class", "a history row with no time"
NO_SUCH_STATE, UNORDERED = "the history rows lay no such column", "two rows of one second have no order"
STATES, STATE_VALUE, STATE_TIME, STATE_HOST = "states", "status", "time_extended", "host"
LOG_READ, LOG_KEPT = "as_of", "retained_from"


class HistoryLike(Protocol):
    """What R2 and INTAKE read of the map's HistoryOf: the attribute, and *followed* -- the key of the premise that
    makes the table the attribute's status log, empty or None where it only holds the attribute's value at times."""

    @property
    def attribute(self) -> Any: ...
    @property
    def followed(self) -> str | None: ...


@dataclass(frozen=True)
class HistoryRow:
    value: Any
    time: datetime.datetime
    token: RowsToken
    host: str | None = None


@dataclass(frozen=True)
class HistoryRows:
    """The laid history rows of one attribute in time order, or none and why; no row is missing from *kept_from* to
    *read_at* (None: the file does not say)."""

    rows: tuple[HistoryRow, ...]
    why: str | None = None
    read_at: datetime.datetime | None = None
    kept_from: datetime.datetime | None = None


@dataclass(frozen=True)
class RawValue:
    """A laid value as the file holds it, with its fetch time and that time's clock: what the file says, before R1
    judges whether the copy it came from was the live one."""

    laid: Laid
    as_of: str | None
    clock: str | None
    #: the one table the row was read from, None where the file does not say
    table: str | None = None


def raw_value(rows: Mapping[str, Any], spec_class: str, column: str, round_: int, file: str) -> RawValue | None:
    """The laid value of *column* (lowered) in the row of *spec_class*; None where the row or the column is not laid."""
    classes = rows.get("classes") or {}
    for laid_class, columns in sorted((rows.get("rows") or {}).items()):
        if classes.get(laid_class) != spec_class:
            continue
        name = {str(c).lower(): str(c) for c in columns}.get(column.lower())
        if name is None:
            return None
        entry = columns[name]
        held = entry if isinstance(entry, Mapping) else {"value": entry}
        return RawValue(Laid(held.get("value"), RowsToken(round_, file, _pointer("rows", laid_class, name, "value"))),
                        held.get("as_of"), held.get("clock"), held.get("table"))
    return None


def history_rows(rows: Mapping[str, Any], spec_class: str, history: HistoryLike, round_: int, file: str) -> HistoryRows:
    """The laid history rows of *history*'s attribute for the asked row of *spec_class*, in time order (above)."""
    section = rows.get("statuslog")
    section = section if isinstance(section, Mapping) else {}
    states = section.get(STATES)
    if not states or spec_class not in (rows.get("classes") or {}).values():
        return HistoryRows((), NO_HISTORY_LAID)
    wanted = STATE_VALUE if history.followed else str(history.attribute.name).lower()
    out: list[HistoryRow] = []
    for n, state in enumerate(states):
        name = {str(c).lower(): str(c) for c in state}.get(wanted)
        if name is None:
            return HistoryRows((), f"{NO_SUCH_STATE}: {wanted}")
        at = when(state.get(STATE_TIME))
        if at is None:
            return HistoryRows((), NO_ROW_TIME)
        out.append(HistoryRow(state[name], at, RowsToken(round_, file, _pointer("statuslog", STATES, str(n), name)),
                              state.get(STATE_HOST) or None))
    out.sort(key=lambda one: one.time)
    for a, b in zip(out, out[1:], strict=False):
        whole = not a.time.microsecond or not b.time.microsecond
        same = a.time.replace(microsecond=0) == b.time.replace(microsecond=0)
        if a.value != b.value and (a.time == b.time or (same and whole)):
            return HistoryRows((), f"{UNORDERED}: {a.time.replace(microsecond=0).isoformat(sep=' ')}")
    return HistoryRows(tuple(out), None, when(section.get(LOG_READ)), when(section.get(LOG_KEPT)))
