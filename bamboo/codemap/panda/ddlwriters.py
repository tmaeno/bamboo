"""What writes the rows the map reads besides the corpus's own SQL (design_dbwriters d1; the auditor's R1666 - R1668).

- **The database's own jobs** drop the old partitions of a table (:class:`Window`), and its triggers set a column.
  ddl.py reads tables, keys and partitions, not procedures, so these are a stated input, ``ddl_writers.json`` beside
  this module, each fact with its DDL file and line, held to the schema the build reads as the archive facts are
  (:func:`bamboo.codemap.panda.archive.check_files`).  It lists every window, those of tables no spec class keeps too.
- **Some other client**: a table that keeps a class's rows, that no corpus statement inserts into, that is no archive
  target, and that some corpus statement names, is written from outside (:func:`written_outside`).  Of a row in one the
  corpus's statements are not the writers.  A table no statement names is not one: the corpus reads no row of it.

What neither shows, that no other client writes the rest, is the assumed key :data:`ROWS_WRITTEN_BY_CORPUS`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from bamboo.codemap.core.census import ASSUMED
from bamboo.codemap.panda import archive

#: The premise the statement list and a window's answer rest on beyond the DDL text (R1668 3, R1669, R1670 3), assumed;
#: its one text.
ROWS_WRITTEN_BY_CORPUS = "rows-written-by-corpus"
#: The same of the status-log tables, for a reader who names the statement that wrote a history row; assumed, its
#: text as approved on 2026-12-23, carried by no answer of the map's own.
HISTORY_ROWS_WRITTEN_BY_CORPUS = "history-rows-written-by-corpus"
PREMISE_TEXTS = {
    ROWS_WRITTEN_BY_CORPUS:
        "the rows of the tables that keep a spec class's columns are written by the corpus's own statements alone, "
        "besides what the stamped DDL shows.  The production database's triggers, procedures and scheduler jobs are "
        "those of the stamped DDL: the triggers that set JEDI_TASKS's REALMODIFICATIONTIME and AMIFLAG and the one "
        "that fills GLOBAL_SHARES_AUDIT, the archive's copies and drops, and the windows that drop old partitions of "
        "DATASETS, HARVESTER_WORKERS and HARVESTER_METRICS.  No other database client adds a row to these tables, "
        "changes one or removes one, and no script run by hand does: the scripts under pandaserver/test, which the "
        "corpus leaves out, and a DBA's hand SQL included.  It says nothing of a table whose rows no corpus statement"
        " inserts and some corpus statement reads (GLOBAL_SHARES, JEDI_WORK_QUEUE, RESOURCE_TYPES).  JOBSWAITING4, "
        "which keeps JobSpec's columns and which no corpus statement names, holds no row",
    HISTORY_ROWS_WRITTEN_BY_CORPUS:
        "No client but the corpus's own statements adds a row to JOBS_STATUSLOG or TASKS_STATUSLOG, the tables "
        "that keep the history of a job's and a task's status, changes one or removes one: no other database "
        "client and no script run by hand does, a DBA's hand SQL included. The stamped DDL has no trigger or "
        "procedure that does, but for the two that drop the tables' old partitions (ddl_writers.json).",
}  # fmt: skip
#: The stated input, read by hand from the DDL at schema commit cbc79221f7.
FACTS_PATH = Path(__file__).with_name("ddl_writers.json")
#: How far the database host's SYSDATE may run ahead of the UTC the date columns are kept in.
CLOCK_MARGIN = timedelta(days=1)
_INSERTS = ("insert", "copy", "merge")


def check(schema_root: Optional[Path], path: Path = FACTS_PATH) -> Optional[dict[str, Any]]:
    """The facts as the dump's stamp holds them, held to *schema_root*'s DDL (archive.check_files); None where it holds
    none of the files they cite."""
    held: dict[str, Any] = json.loads(Path(path).read_text())
    return {**held, "premise": ROWS_WRITTEN_BY_CORPUS} if archive.check_files(schema_root, held, "ddl writer") else None


@dataclass(frozen=True)
class Window:
    """A job of the database drops the old partitions of *table*: each whose newest *date_column* is over
    *days_at_least* days old and that has *newer_partitions_at_least* newer ones.  Both bound the drop from below only:
    the job (*job*, run by *schedule*) may be late, and a stopped one keeps the rows."""

    table: str
    date_column: str
    days_at_least: int
    newer_partitions_at_least: int
    job: str
    schedule: str
    #: what an answer of it rests on, as (key, verdict) pairs: production runs the jobs of the DDL and no other
    premises: tuple[tuple[str, str], ...] = ((ROWS_WRITTEN_BY_CORPUS, ASSUMED),)

    def may_have_dropped(self, date: datetime, at: datetime) -> Optional[bool]:
        """Whether the row dated *date* may have been dropped by the time *at*: False where it surely was not, else
        None -- never True: an old row may still be there.  *date* is the row's own :attr:`date_column` as it stands at
        *at*; a value read earlier bounds nothing where the row was updated since.  A row's date is no later than its
        partition's newest, so a dropped partition held only rows over the days old."""
        return False if at - date < timedelta(days=self.days_at_least) - CLOCK_MARGIN else None


def _bare(table: str) -> str:
    return table.rsplit(".", 1)[-1].lower()


def windows_of(stamp: Optional[Mapping[str, Any]], tables: Iterable[str]) -> tuple[Window, ...]:
    """The windows of *tables* (bare names) the stamp records, by table name."""
    asked = {_bare(one) for one in tables}
    return tuple(sorted(
        (Window(_bare(one["table"]), str(one["date_column"]).lower(), int(one["days_at_least"]),
                int(one["newer_partitions_at_least"]), str(one["job"]["name"]), str(one["job"]["repeat_interval"]))
         for one in (stamp or {}).get("windows", ()) if _bare(one["table"]) in asked),
        key=lambda one: one.table))  # fmt: skip


def triggered(stamp: Optional[Mapping[str, Any]], columns: Any) -> list[str]:
    """The spec columns an enabled trigger of the stamp sets, as ``table.column``."""
    kept = {(_bare(one.column.table.name), str(one.column.column).lower()) for one in columns.records}
    held = {(_bare(one["table"]), str(one["column"]).lower())
            for one in (stamp or {}).get("triggers", ()) if one["enabled"]}  # fmt: skip
    return sorted(".".join(one) for one in kept & held)


class TriggeredColumns(ValueError):
    """A trigger of the database sets a column a spec attribute lives in: a writer no Write shows."""


def refuse_triggered(stamp: Optional[Mapping[str, Any]], columns: Any) -> None:
    """Refuse the build where :func:`triggered` names a column (R1718 1): writers_of would call such an attribute's
    writers complete without the trigger.  None on the DDL the facts were read off; one of another DDL needs its own
    Write or cause first."""
    found = triggered(stamp, columns)
    if found:
        raise TriggeredColumns(f"spec columns a trigger of the database sets, which no Write shows: {found}")


class WritingFunction(ValueError):
    """The database defines a function that may write, so that a SELECT which calls it may."""


def refuse_writing_functions(functions: Mapping[str, tuple[str, ...]]) -> None:
    """Refuse the build where one of *functions* (``ddl.read_functions``) may write (R1841, R1846): every SELECT is
    read as one that writes nothing, a run whose texts are not read among them, and the name of the function may stand
    in a part of a text the code fills.  None on the DDL the facts were read off, which the build holds to its files;
    one of another DDL needs its own writer or cause first, as a trigger does (:func:`refuse_triggered`)."""
    found = {name: words for name, words in functions.items() if words}
    if found:
        raise WritingFunction(f"functions of the database that may write, by what their bodies hold: {found}")


@dataclass(frozen=True)
class Outside:
    """The tables (bare, lowered) keeping a class's rows whose rows the corpus does not make: *tables*, written from
    outside; *unknown*, those of a fragment with no archive facts: the archive's jobs may make them, or some client.
    *undeclared*: the tables of any use the corpus writes that the stamped DDL does not create.  Which class's rows such
    a one keeps is not known, for that is read off its columns (TASKS_COMMANDLOG, of a schema newer than the stamp)."""

    tables: frozenset[str] = frozenset()
    unknown: frozenset[str] = frozenset()
    undeclared: frozenset[str] = frozenset()


def declared(records: Iterable[Any]) -> frozenset[str]:
    """The tables (bare, lowered) of *records*, a fragment's TableRecords, that the stamped DDL creates."""
    return frozenset(_bare(str(one.name)) for one in records if one.schema_names)


def written_outside(writes: Iterable[Any], statements: Iterable[Any], columns: Any,
                    archived: Optional[Mapping[str, Any]], records: Iterable[Any]) -> Outside:  # fmt: skip
    """The tables keeping a class's rows, or one of its attributes' values in rows of their own (a side table; not one
    that holds the class's key alone), that no SQL Write of *writes* inserts into, that no archive fact of *archived*
    copies into, and that a Statement of *statements* names (:class:`Outside`).  An INSERT whose table is not read
    counts for none.  And every table of *writes* that none of *records*, the TableRecords, says the DDL creates."""
    writes = [one for one in writes if one.statement is not None and getattr(one.table, "name", None)]
    undeclared = frozenset(_bare(one.table.name) for one in writes) - declared(records)
    rows = {_bare(one.column.table.name) for one in columns.records if one.role != "key"}
    made = {_bare(one.table.name) for one in writes if one.kind in _INSERTS}
    made |= {_bare(str(one["target"])) for one in (archived or {}).get("tables", ())}
    named = {_bare(used.table.name) for one in statements for used in one.tables}
    found = frozenset((rows & named) - made)
    return Outside(found, undeclared=undeclared) if archived else Outside(unknown=found, undeclared=undeclared)
