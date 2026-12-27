"""``life_of(class)``: where a class's rows are born, moved, deleted and archived, read off a fragment's records (M2b
step 10, design_life d2; the auditor's R1546 - R1564).  A build's fragment or a dump's: the answer reads only the
records the dump holds -- the SQL Writes, the TableRecords, the transactions, ``moves`` / ``move_strays`` (panda.moves)
and ``archive`` (panda.archive) -- so a dump reader gets what the build would.

The parts, each with the premises it rests on (R1546 1: a reader of one part never rests on another's):

- ``tables``: the class's family (panda.moves.families), each with its identity, key and identity_unique;
- ``births``: every family INSERT run no candidate move holds -- its tables, site (the WriterKey), the columns its
  Writes set, and its function's transaction begins and ends, with the calls that may end it below them; on
  schema-is-stamped-ddl;
- ``moves``: the closed candidates, each with its own premises (schema-is-stamped-ddl, identity-names-one-object);
- ``open``: each candidate M1 - M3 left open, with the rules it failed, and each stray DELETE run (on a path to a
  family INSERT whose identity did not match, R1559 1); and each INSERT or DELETE run on a table the stamped DDL does
  not create, which may keep the class's rows: every DELETE, an INSERT that writes an identity column of the family or
  whose columns are not all read.  No premises -- nothing is shown of them, so births and deletions are not surely all;
- ``deletions``: every family DELETE run in no candidate and no stray; on schema-is-stamped-ddl;
- ``archive``: each family table the stamped DDL archives -- the copy's and the drop's jobs, their schedule and their
  delays in days, lower bounds only (a reader may say both copies exist at least until the copy plus the drop delay,
  never that the live copy is gone by then) -- and the columns a corpus UPDATE sets on it, may-set (a run-time SET
  counts every column it may name), the partition key flagged; on archive-as-stamped-ddl and, for the overlap,
  identity-names-one-object, and, for a value read in a row left in the archive, archive-copies-keep-values too.

``sources`` / ``targets`` / ``tables`` of more than one table mean one of them per run, never all (R1564 2).  The
read covers every DELETE and INSERT run the build attributed to a family table; a run whose table the build did not
read is in no part, and ``unattributed`` counts those over the corpus (they cannot be given a class).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Optional

from bamboo.codemap.core.census import ASSUMED
from bamboo.codemap.core.keys import SiteKey
from bamboo.codemap.core.models import ThroughEnd
from bamboo.codemap.panda import archive as archive_mod
from bamboo.codemap.panda import ddlwriters
from bamboo.codemap.panda import moves as moves_mod
from bamboo.codemap.panda.movers import (
    IDENTITY_NAMES_ONE_OBJECT,
    SCHEMA_IS_STAMPED_DDL,
    identity_unique,
)
from bamboo.codemap.panda.transactions import through_of, transactions_of

#: The keys-schema versions whose fragments carry the moves and archive records in this meaning.  Those of 0.45.25 -
#: 0.45.36 close a move by its function's own transaction ends alone, not a call that may end it, those of 0.45.37
#: name one kind of end where both are open, and those of 0.45.38 - 0.45.41 read none that code with no call written may
#: make: refused.
LIFE_KEYS = ("0.45.42", "0.45.43", "0.45.45", "0.45.46", "0.45.47", "0.45.48", "0.45.49", "0.45.50", "0.45.51", "0.45.52", "0.45.53", "0.45.54", "0.45.55", "0.45.56", "0.45.57")
#: What births and deletions rest on: the DDL's tables, the runs read on them.
RUN_PREMISES = ((SCHEMA_IS_STAMPED_DDL, ASSUMED),)
#: What the archive part rests on: the copy and drop as the DDL defines them, and a copy being the same object.
ARCHIVE_PREMISES = ((archive_mod.ARCHIVE_AS_STAMPED_DDL, ASSUMED), (IDENTITY_NAMES_ONE_OBJECT, ASSUMED))
#: What a value read across the copy rests on besides (v0.45.32); when a row is copied rests on the ones above alone.
ARCHIVE_VALUES_PREMISES = ((archive_mod.ARCHIVE_COPIES_KEEP_VALUES, ASSUMED),)
#: The reason an open record of a stray DELETE run gives.
STRAY = "on a path to a family INSERT, identity not matched"
#: The reason an open record of a run on a table the stamped DDL does not create gives.
UNDECLARED = "on a table the stamped DDL does not create"
_UPDATES = ("update", "merge")


class LifeRecordsMissing(LookupError):
    """The fragment's keys schema carries no moves records in this meaning (an older or unstamped dump)."""


@dataclass(frozen=True)
class FamilyTable:
    """A table of the family: its identity columns, its DDL key and identity_unique (None: no key in the DDL)."""

    name: str
    identity: tuple[str, ...]
    key: tuple[str, ...]
    identity_unique: Optional[bool]


@dataclass(frozen=True)
class Birth:
    """A family INSERT run no candidate holds: its function, tables, site, the columns its Writes set, and its
    function's transaction begins and ends (commits and rollbacks), by line; *through*: the calls that may end it
    besides (panda.hiddenends), None where the fragment does not say: any call may."""

    owner: str
    tables: tuple[str, ...]
    insert: SiteKey
    columns: tuple[str, ...]
    begins: tuple[int, ...]
    ends: tuple[int, ...]
    through: Optional[tuple[ThroughEnd, ...]]


@dataclass(frozen=True)
class Deletion:
    """A family DELETE run in no candidate and no stray, with its function's transaction begins, ends and *through*, as
    a :class:`Birth`'s."""

    owner: str
    tables: tuple[str, ...]
    delete: SiteKey
    begins: tuple[int, ...]
    ends: tuple[int, ...]
    through: Optional[tuple[ThroughEnd, ...]]


@dataclass(frozen=True)
class OpenRuns:
    """DELETE and INSERT runs nothing is shown of: a candidate M1 - M3 left open (*rules* its failures), or a stray
    DELETE run (*rules* empty, *reason* :data:`STRAY`, *inserts* the INSERT runs it has a path to), or a run of either
    on a table the stamped DDL does not create (*rules* empty, *reason* :data:`UNDECLARED`)."""

    owner: str
    deletes: tuple[SiteKey, ...]
    inserts: tuple[SiteKey, ...]
    rules: tuple[tuple[str, int], ...]
    reason: str


@dataclass(frozen=True)
class ArchiveCopy:
    """A family table the stamped DDL archives: *source* and *target* as the DDL spells them, the partition key, the
    copy's job and schedule and the least age in days of a row it copies, the drop's job and the least days after the
    copy it drops one, and the columns a corpus UPDATE may set on the source (sorted; *partition_key_updated* where
    the partition key is among them: the row moves to a newer partition, copied again)."""

    source: str
    target: str
    partition_key: str
    copy_job: str
    copy_schedule: str
    copy_age_days_at_least: int
    drop_job: str
    drop_days_at_least: int
    updated_after_copy: tuple[str, ...]
    partition_key_updated: bool
    #: the UPDATE and MERGE Writes that may set any column of the table: those on it with no column read, and those with
    #: no table read.  Not 0: :attr:`updated_after_copy` is not every one, and no value is read across the copy
    updates_unread: int = 0


@dataclass(frozen=True)
class Life:
    """``life_of(cls)``'s answer (module docstring): each part with its premises; *archive_read* False where the
    fragment holds no archive facts (not read -- never "nothing archived"); *unattributed* the corpus's DELETE and
    INSERT Writes with no table read."""

    cls: str
    tables: tuple[FamilyTable, ...]
    births: tuple[Birth, ...]
    births_premises: tuple[tuple[str, str], ...]
    moves: tuple[moves_mod.Move, ...]
    open: tuple[OpenRuns, ...]
    deletions: tuple[Deletion, ...]
    deletions_premises: tuple[tuple[str, str], ...]
    archive: tuple[ArchiveCopy, ...]
    archive_premises: tuple[tuple[str, str], ...]
    archive_read: bool
    unattributed: int
    #: the windows of the class's tables (ddlwriters.Window, each with its premises): a deletion no corpus run makes.
    #: None: the fragment holds no such facts, never "no window"
    windows: Optional[tuple[ddlwriters.Window, ...]] = None
    #: what a value read in a row left in the archive rests on besides :attr:`archive_premises`; a column of the copy's
    #: ``updated_after_copy`` is not read so at all
    archive_values_premises: tuple[tuple[str, str], ...] = ARCHIVE_VALUES_PREMISES


def _key(site: SiteKey) -> tuple[str, int, int]:
    return site.span.module.path, site.span.line, site.span.col


def _write_key(write: Mapping[str, Any]) -> Optional[tuple[str, int, int, str]]:
    span = (write.get("site") or {}).get("span") or {}
    module = span.get("module") or {}
    if not span or not module:
        return None
    return str(module.get("path", "")), int(span["line"]), int(span["col"]), str(write.get("kind"))


def _columns_set(writes: Iterable[Mapping[str, Any]]) -> tuple[dict[tuple[str, int, int, str], set[str]],
                                                                dict[str, set[str]], int]:  # fmt: skip
    """Each run's columns (by site and kind), each table's columns an UPDATE or MERGE may set, and the DELETE and
    INSERT Writes with no table read."""
    by_run: dict[tuple[str, int, int, str], set[str]] = {}
    updated: dict[str, set[str]] = {}
    unattributed = 0
    for write in writes:
        kind = str(write.get("kind"))
        columns = write.get("columns") or ()
        if kind in (*moves_mod.DELETE_KINDS, *moves_mod.INSERT_KINDS) and not moves_mod._write_table(write):
            unattributed += 1
        held = _write_key(write)
        if held is not None and kind in moves_mod.INSERT_KINDS:
            by_run.setdefault(held, set()).update(str(one.get("column") or "").lower() for one in columns)
        if kind in _UPDATES:
            for one in columns:
                table = str((one.get("table") or {}).get("name") or (write.get("table") or {}).get("name") or "")
                if table:
                    updated.setdefault(table.lower(), set()).add(str(one.get("column") or "").lower())
    return by_run, updated, unattributed


def _updates_unread(writes: Iterable[Mapping[str, Any]]) -> Counter[str]:
    """The UPDATE and MERGE Writes with no column read, by table (lowered); by "" those with no table read."""
    found: Counter[str] = Counter()
    for one in writes:
        if str(one.get("kind")) in _UPDATES:
            table = str((one.get("table") or {}).get("name") or "").lower()
            if not table or not one.get("columns"):
                found[table] += 1
    return found


def _archive(stamp: Mapping[str, Any], family: Iterable[str], updated: Mapping[str, set[str]],
             unread: Mapping[str, int]) -> list[ArchiveCopy]:  # fmt: skip
    out = []
    copy, drop = stamp.get("copy") or {}, stamp.get("drop") or {}
    for name in family:
        held = archive_mod.table_of(dict(stamp), name)
        if held is None:
            continue
        key = str(held.get("partition_key", "")).lower()
        columns = tuple(sorted(one for one in updated.get(name, ()) if one))
        out.append(ArchiveCopy(
            source=str(held["source"]), target=str(held["target"]), partition_key=key,
            copy_job=str((copy.get("job") or {}).get("name", "")),
            copy_schedule=str((copy.get("job") or {}).get("repeat_interval", "")),
            copy_age_days_at_least=int((copy.get("age") or {}).get("rows_age_at_copy_days_at_least", 0)),
            drop_job=str((drop.get("job") or {}).get("name", "")),
            drop_days_at_least=int(held.get("drop_days_at_least", 0)),
            updated_after_copy=columns, partition_key_updated=bool(key) and key in columns,
            updates_unread=unread.get(name, 0) + unread.get("", 0),
        ))  # fmt: skip
    return out


def _undeclared(writes: Iterable[Mapping[str, Any]], records: Iterable[Any], cls: str,
                family: Iterable[FamilyTable]) -> list[OpenRuns]:  # fmt: skip
    """The INSERT and DELETE runs that may make or end a row of *cls*, whose tables are *family*, on another table that
    none of *records*, the TableRecords, says the DDL creates."""
    writes, family = list(writes), list(family)
    identity = {name for one in family for name in (one.identity or one.key)}
    known = ddlwriters.declared(records) | {one.name for one in family}
    named = {moves_mod._write_table(one) for one in writes} - {""} - known
    unread = {_write_key(one) for one in writes if not one.get("columns")}
    columns = _columns_set(writes)[0]
    found = []
    for run in moves_mod.runs_of(writes, dict.fromkeys(named, cls)):
        key = (run.path, run.line, run.col, run.kind)
        if run.kind in moves_mod.DELETE_KINDS:
            found.append(OpenRuns(run.owner, (run.site,), (), (), UNDECLARED))
        elif key in unread or columns.get(key, set()) & identity:
            found.append(OpenRuns(run.owner, (), (run.site,), (), UNDECLARED))
    return found


def life_of(fragment: Any, cls: str) -> Life:
    """Where *cls*'s rows are born, moved, deleted and archived (module docstring), read off *fragment* -- a build's
    or a dump's.  Raises :class:`LifeRecordsMissing` on a fragment of another keys schema."""
    stamp = getattr(fragment, "keys_schema", "")
    if stamp not in LIFE_KEYS:
        raise LifeRecordsMissing(f"a fragment of keys schema {stamp or 'none'!r} carries no moves records in "
                                 f"{LIFE_KEYS}'s meaning: build it again")  # fmt: skip
    records = list(fragment.tables)
    table_class = moves_mod.families(records)
    family = sorted(name for name, one in table_class.items() if one == cls)
    by_name = {str(one.name).lower(): one for one in records}
    tables = tuple(
        FamilyTable(name, tuple(getattr(by_name.get(name), "identity", ()) or ()),
                    tuple(getattr(by_name.get(name), "key", ()) or ()), identity_unique(by_name.get(name)))
        for name in family
    )  # fmt: skip
    runs = [one for one in moves_mod.runs_of(fragment.writes, table_class) if one.cls == cls]
    candidates = [moves_mod.move_from_json(one) for one in fragment.moves if one.get("class") == cls]
    strays = [moves_mod.stray_from_json(one) for one in fragment.move_strays if one.get("class") == cls]
    held_sites = {_key(site) for one in candidates for site in (*one.deletes, one.insert)}
    stray_sites = {_key(one.delete) for one in strays}
    columns, updated, unattributed = _columns_set(fragment.writes)

    def span(owner: str) -> tuple[tuple[int, ...], tuple[int, ...], Optional[tuple[ThroughEnd, ...]]]:
        held, through = transactions_of(fragment, owner), through_of(fragment, owner)
        if held is None:
            return (), (), through
        return tuple(held.begins), tuple(sorted({*held.commits, *held.rollbacks})), through

    births = tuple(
        Birth(one.owner, one.tables, one.site,
              tuple(sorted(x for x in columns.get((one.path, one.line, one.col, one.kind), ()) if x)), *span(one.owner))
        for one in runs if one.kind in moves_mod.INSERT_KINDS and _key(one.site) not in held_sites
    )  # fmt: skip
    deletions = tuple(
        Deletion(one.owner, one.tables, one.site, *span(one.owner))
        for one in runs
        if one.kind in moves_mod.DELETE_KINDS and _key(one.site) not in held_sites | stray_sites
    )  # fmt: skip
    opened = [OpenRuns(one.owner, one.deletes, (one.insert,), one.open, "rules")
              for one in candidates if not one.closed]  # fmt: skip
    opened.extend(OpenRuns(one.owner, (one.delete,), one.inserts, (), STRAY) for one in strays)
    opened.extend(_undeclared(fragment.writes, records, cls, tables))
    stamp_held = dict(getattr(fragment, "archive", None) or {})
    facts = getattr(fragment, "ddl_writers", None)
    return Life(
        cls=cls, tables=tables, births=births, births_premises=RUN_PREMISES,
        moves=tuple(one for one in candidates if one.closed), open=tuple(opened),
        deletions=deletions, deletions_premises=RUN_PREMISES,
        archive=tuple(_archive(stamp_held, family, updated, _updates_unread(fragment.writes))) if stamp_held else (),
        archive_premises=ARCHIVE_PREMISES, archive_read=bool(stamp_held), unattributed=unattributed,
        windows=ddlwriters.windows_of(facts, family) if facts else None,
    )  # fmt: skip
