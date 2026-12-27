"""The tables keeping an attribute's past values (spec 1.4 ``HistoryOf``): M3 row 1, plan_row1 d2 (the auditor's R1617 -
R1627, the querier's fd35810d).

A history table is found by its writes, with no list of names: only ``INSERT`` s write it, and each sets a whole
identity of one spec class's rows, a database clock, and at least one column named as an attribute of that class whose
value is read as that attribute.  One record per such attribute, with how each ``INSERT`` came by the value
(*derivations*):

- ``copied``: the ``INSERT ... SELECT`` takes the column off the class's own row, so the row held the value as the
  writing transaction saw it (``record_task_status_change``);
- ``parameter``: the recorder's parameter of the column's name, every caller of which writes that attribute on a row of
  the class (``record_job_status_change``'s ``jobStatus``);
- ``spec-object``: the attribute of a parameter annotated as the class (``jobInfo.cloud``);
- ``handed-dict``: a parameter's entry under the column's name (``infoMap["cloud"]``); *open_at* names the calls handing
  one, whose values the build does not read back.

For every one but ``copied`` a row says that a caller handed the value over as the attribute's, in the transaction of
its own write; not that the write matched a row, and a NULL says nothing was handed over.

What a record does not say.  A row is not a change: two rows in a run may hold one value (``kickChildTasks_JEDI``,
``activateJob``).  No row is not "no change": the jobs recorder writes only where the node's configuration has
``record_statuschange``.  :meth:`Histories.of` returning nothing means that no table was found by this rule, never that
no history is kept.

*followed* is the key of the premise that lets a reader take the last row for the row's value after every commit
(:data:`STATUS_LOG_RECORDS_COMMITS`), on the attributes it names; None on the others, whose values are known at the
rows' times and at no other.  A recorder that opens a transaction of its own (panda-server before b142dc89) is outside
the premise: None there too.  *recorded* says where a followed attribute is written and the history may not say so
(:mod:`panda.recorded`): there the premise is not to be taken.

The clocks are the database's, in the session's time zone, which ``WrappedCursor.initialize`` sets to UTC on connecting.
"""

from __future__ import annotations

import ast
import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional

from bamboo.codemap.core.keys import (
    AttributeKey,
    DefKey,
    KeyFormError,
    ModuleTable,
    SiteKey,
    Span,
)
from bamboo.codemap.core.keys import from_json as key_from_json
from bamboo.codemap.core.keys import to_json as key_json
from bamboo.codemap.panda import ddlwriters
from bamboo.codemap.panda import recorded as recorded_mod
from bamboo.codemap.panda.recorded import Recorded, recorded_from_json, recorded_json
from bamboo.codemap.panda.speccolumns import KEY, ROW, SpecColumns
from bamboo.codemap.sql import keys as sql_keys
from bamboo.codemap.sql.keys import ColumnKey, TableKey

COPIED, PARAMETER, SPEC_OBJECT, HANDED_DICT = "copied", "parameter", "spec-object", "handed-dict"
DERIVATIONS = (COPIED, PARAMETER, SPEC_OBJECT, HANDED_DICT)

#: The premise *followed* names: assumed (R1627), listed by the output contract since v0.10.11.
STATUS_LOG_RECORDS_COMMITS = "status-log-records-commits"
#: The columns the premise covers, by (table, column): the status-log premise (2026-12-17), its words settled in R1627
#: and narrowed by the *recorded* parts on 2026-12-23.  The build stops where a table here is written and its pair is
#: not among the records found.
FOLLOWED: dict[tuple[str, str], str] = {
    ("jobs_statuslog", "jobstatus"): "JobSpec.jobStatus",
    ("tasks_statuslog", "status"): "JediTaskSpec.status",
}
PREMISE_TEXTS = {
    STATUS_LOG_RECORDS_COMMITS: (
        "after every commit, the status a row holds is the one its last history row records: jobs_statuslog.jobstatus "
        "for JobSpec.jobStatus, tasks_statuslog.status for JediTaskSpec.status.  It speaks of the live row, not of its "
        "archive copy, and of the history still kept: the schema's sliding windows drop old partitions of both "
        "tables.  "
        "Every node that runs a writer of a job's status has record_statuschange on, without which the jobs recorder "
        "writes nothing (assumed).  The key is not said of a write that the build does not show to leave the status "
        "as it was and after which, by the build's record, the transaction may end before the history row is "
        "written, but for an end that only rolls back where the history row is copied from the row itself, or which "
        "may be committed with no history row, or whose ways the record does not read (HistoryOf.recorded: between, "
        "unrecorded, not_read; keys 0.45.38), nor of the row from such a write until a change of its status later "
        "than that write's own is recorded; nor where that record is not made; nor of a status another transaction "
        "commits between an unlocked read and the write."
    ),
}

#: The keys-schema versions whose fragments carry the HistoryOf records in this meaning.  Those of 0.45.26 - 0.45.36
#: read a recorder's own transaction ends alone, not a call that may end it, that of 0.45.37 holds no *recorded*, that
#: of 0.45.38 does not say whether a recorder is handed the write's own row, that of 0.45.39 leaves out of its writes,
#: and says nothing of, one on a table the stamped DDL does not create, and that of 0.45.41 reads no end that code with
#: no call written may make: refused.
HISTORY_KEYS = ("0.45.42", "0.45.43", "0.45.45", "0.45.46", "0.45.47", "0.45.48", "0.45.49", "0.45.50", "0.45.51", "0.45.52", "0.45.53", "0.45.54", "0.45.55", "0.45.56", "0.45.57")


@dataclass(frozen=True)
class Clock:
    """A clock column of a history table: its DDL *type* (None: not in the DDL read), whether the DDL lets it be NULL
    (None: not known), and the *clock* its INSERTs set it by (``db``)."""

    column: ColumnKey
    type: Optional[str]
    nullable: Optional[bool]
    clock: str


@dataclass(frozen=True)
class Derivation:
    """How INSERTs of the table came by the value (the module); *open_at*: the calls handing a dict not read back."""

    kind: str
    open_at: tuple[SiteKey, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in DERIVATIONS or (self.open_at and self.kind != HANDED_DICT):
            raise KeyFormError(f"a derivation is one of {DERIVATIONS}, open_at with {HANDED_DICT} alone: {self}")


@dataclass(frozen=True)
class HistoryOf:
    """The *table* whose *value* column keeps *attribute* 's past values, each at *time* -- its finest clock --, the row
    it is of named by *row_key*.  *partition_time*: the clock column the table is partitioned by, for bounding an
    ask.  *recorded*: the writes of *attribute* whose history row may be missing, or say what the row does not hold;
    None where it is not read: the pair is not *followed*, a call of its recorder may be missing, or the calls that may
    end a transaction are not read."""

    attribute: AttributeKey
    table: TableKey
    value: ColumnKey
    derivations: tuple[Derivation, ...]
    time: Clock
    partition_time: Optional[Clock]
    row_key: tuple[ColumnKey, ...]
    followed: Optional[str] = None
    recorded: Optional[Recorded] = None


class HistoriesMissing(LookupError):
    """The fragment's keys schema carries no HistoryOf records in this meaning (an older or unstamped dump)."""


class HistoryNotFound(ValueError):
    """A pair the status-log premise names is written by the corpus and not found by the rule: the premise's list and
    the corpus disagree."""


class Histories:
    """The records, read by attribute and by class.  *facts*: what the database itself does to rows (ddl_writers)."""

    def __init__(self, records: Iterable[HistoryOf], facts: Optional[Mapping[str, Any]] = None) -> None:
        self.records: tuple[HistoryOf, ...] = tuple(records)
        self._facts = facts or None

    @property
    def windows_read(self) -> bool:
        """Whether the windows were read; without them :meth:`window_of`'s None says nothing."""
        return self._facts is not None

    def window_of(self, history: HistoryOf) -> Optional[ddlwriters.Window]:
        """The window of *history*'s table: a job of the database drops its old rows, so no row older than that is no
        "it never changed".  None: the table has none, or the facts were not read (:attr:`windows_read`)."""
        return next(iter(ddlwriters.windows_of(self._facts, [history.table.name])), None)

    @classmethod
    def of_fragment(cls, fragment: Any) -> Histories:
        """The records *fragment* carries, a build's or a dump's; raises :class:`HistoriesMissing` on one whose keys
        schema does not carry them."""
        version = getattr(fragment, "keys_schema", None)
        if version not in HISTORY_KEYS:
            raise HistoriesMissing(f"keys schema {version!r} carries no HistoryOf records ({HISTORY_KEYS})")
        return cls((history_from_json(one) for one in fragment.histories), getattr(fragment, "ddl_writers", None))

    def of(self, attribute: AttributeKey) -> tuple[HistoryOf, ...]:
        """The histories of *attribute*; empty where the rule found no table (the module), never "no history"."""
        return tuple(one for one in self.records if one.attribute == attribute)

    def of_class(self, cls: str) -> tuple[HistoryOf, ...]:
        """The histories of the attributes of the spec class named *cls*."""
        return tuple(one for one in self.records if str(getattr(one.attribute.owner, "qualname", "")) == cls)


# --- the build ---

_Function = ast.FunctionDef | ast.AsyncFunctionDef


class Caller(NamedTuple):
    """A call of a recorder: its *site*, the function it is in as (path, qualname), the *call*, and that function."""

    site: SiteKey
    scope: tuple[str, str]
    call: ast.Call
    def_: Optional[DefKey] = None


@dataclass(frozen=True)
class Context:
    """What the build hands in: *function* gives a definition's node by (path, qualname, ordinal); *callers* the calls
    of it, None where not every one is known; *types* / *not_null* / *partitions* the DDL's, by table, lowered;
    *own_ends* whether a definition begins or ends a transaction itself, or makes a call that may end one; *below* the
    calls below which a definition's transaction may end (panda.hiddenends), None where they are not read; *one_row*
    whether a Write's statement changes one row at most (panda.moves.one_row_reader); *rows* for a class whether a
    recorder's call is handed the row a run writes (panda.rowids), None where it is not read; *pieces* where the code
    writes the parts of the text of a Write's statement (Statement.text_spans)."""

    function: Callable[[str, str, int], Optional[_Function]]
    callers: Callable[[str, str, int], Optional[list[Caller]]]
    types: Mapping[str, Mapping[str, str]]
    not_null: Mapping[str, frozenset[str]]
    partitions: Mapping[str, tuple[str, tuple[str, ...]]]
    own_ends: Callable[[str, str, int], bool]
    below: Optional[recorded_mod.Below] = None
    one_row: Callable[[Mapping[str, Any]], bool] = lambda _write: False
    rows: Callable[[str], Optional[recorded_mod.Rows]] = lambda _cls: None
    pieces: Callable[[Mapping[str, Any]], tuple[Span, ...]] = lambda _write: ()


def pieces_of(statements: Iterable[Mapping[str, Any]]) -> Callable[[Mapping[str, Any]], tuple[Span, ...]]:
    """:attr:`Context.pieces` over a fragment's *statements*."""
    held: dict[str, tuple[Span, ...]] = {}
    for one in statements:
        spans = (key_from_json(part["span"], "Span") for part in one.get("text_spans") or () if part["span"])
        held[_statement_name(one["key"])] = tuple(span for span in spans if isinstance(span, Span))
    return lambda write: held.get(_statement_name(write["statement"]), ())


def _statement_name(key: Mapping[str, Any]) -> str:
    return json.dumps(key, sort_keys=True)


def _name(value: Mapping[str, Any]) -> str:
    return str(value.get("name") or "").rsplit(".", 1)[-1].lower()


def _scope(write: Mapping[str, Any]) -> Optional[tuple[str, str, int]]:
    held = write.get("scope") or {}
    module = held.get("module")
    if not isinstance(module, Mapping) or "qualname" not in held:
        return None
    return str(module.get("path")), str(held["qualname"]), int(held.get("ordinal") or 0)


def build(writes: Iterable[Mapping[str, Any]], tables: Iterable[Any], columns: SpecColumns,
          statements: Mapping[str, frozenset[str]], ctx: Context) -> list[HistoryOf]:  # fmt: skip
    """The records.  *writes*: the Write records as JSON; *tables*: the TableRecords (each class's identities, and which
    tables the stamped DDL creates);
    *statements*: the tables each statement names, lowered, by the text digest of its key.  Raises
    :class:`HistoryNotFound` where a pair of :data:`FOLLOWED` is written and not found."""
    by_table: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    attribute_writers: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    writes, tables = list(writes), list(tables)
    for write in writes:
        if "statement" not in write:
            continue
        table = _name(write.get("table") or {})
        by_table[table].append(write)
        scope = _scope(write)
        if scope is not None and write.get("kind") != "delete":
            for column in [str(one["column"]).lower() for one in write.get("columns") or ()] or ["*"]:
                attribute_writers[table, column].add(scope[:2])
    identities: dict[str, set[frozenset[str]]] = defaultdict(set)
    for record in tables:
        if getattr(record, "rows_of", "") and record.identity:
            identities[record.rows_of].add(frozenset(one.lower() for one in record.identity))
    found: list[HistoryOf] = []
    for table, held in sorted(by_table.items()):
        if not table or {one.get("kind") for one in held} - {"insert", "copy"}:
            continue
        if any(not one.get("columns") for one in held):
            continue
        for cls in sorted(identities):
            if table in columns.tables_of([cls], "") or any(
                    one.role == KEY and one.column.table.name == table for one in columns.records):  # fmt: skip
                continue  # the class's own rows, or a side table's
            found += _of_class(table, cls, held, identities[cls], columns, statements, attribute_writers, ctx, writes,
                               ddlwriters.declared(tables))  # fmt: skip
    held_pairs = {(one.table.name, one.value.column) for one in found}
    for pair, named in FOLLOWED.items():
        if by_table.get(pair[0]) and pair not in held_pairs:
            raise HistoryNotFound(f"{pair[0]}.{pair[1]} is written and not read as the history of {named} "
                                  f"({STATUS_LOG_RECORDS_COMMITS})")  # fmt: skip
    return found


def _of_class(table: str, cls: str, held: list[Mapping[str, Any]], identities: set[frozenset[str]],
              columns: SpecColumns, statements: Mapping[str, frozenset[str]],
              writers: Mapping[tuple[str, str], set[tuple[str, str]]],
              ctx: Context, writes: list[Mapping[str, Any]], declared: frozenset[str]) -> list[HistoryOf]:  # fmt: skip
    sites: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)  # an INSERT's site -> its Writes by column
    for write in held:
        for one in write["columns"]:
            sites[str(write["site"])][str(one["column"]).lower()] = write
    keys = [one for one in identities if all(one <= set(by) for by in sites.values())]
    clocks = [name for name in sorted(next(iter(sites.values()))) if all(
        (by[name]["value"].get("clock") if name in by else None) == "db" for by in sites.values())]  # fmt: skip
    if len(keys) != 1 or not clocks:
        return []
    timed = _times(table, clocks, ctx)
    if timed is None:
        return []
    rows = columns.tables_of([cls], "")
    own = {one.column.column: one.attribute for one in columns.records
           if one.role == ROW and getattr(one.attribute.owner, "qualname", "") == cls}  # fmt: skip
    found = []
    for name in sorted(set.intersection(*(set(by) for by in sites.values())) - keys[0] - set(clocks)):
        attribute = own.get(name)
        if attribute is None:
            continue
        read: dict[str, set[SiteKey]] = {}
        for by in sites.values():
            one = _derived(by[name], name, cls, rows, statements, writers, ctx)
            if one is None:
                break
            for kind, open_at in one.items():
                read.setdefault(kind, set()).update(open_at)
        else:
            recorders = {scope for by in sites.values() if (scope := _scope(by[name])) is not None}
            followed = FOLLOWED.get((table, name)) == f"{cls}.{attribute.name}" and not any(
                ctx.own_ends(*one) for one in recorders)  # fmt: skip
            found.append(HistoryOf(
                attribute, TableKey(table), ColumnKey(TableKey(table), name),
                tuple(Derivation(kind, tuple(sorted(read[kind], key=lambda one: (one.span.module.path, one.span.line))))
                      for kind in DERIVATIONS if kind in read),
                timed[0], timed[1], tuple(ColumnKey(TableKey(table), one) for one in sorted(keys[0])),
                STATUS_LOG_RECORDS_COMMITS if followed else None,
                _recorded(writes, {(one.column.table.name, one.column.column) for one in columns.records
                                   if one.role == ROW and one.attribute == attribute}, declared, recorders, ctx,
                          ctx.rows(cls)) if followed else None,
            ))  # fmt: skip
    return found


def _recorded(writes: list[Mapping[str, Any]], columns: set[tuple[str, str]], declared: frozenset[str],
              recorders: Iterable[tuple[str, str, int]], ctx: Context,
              rows: Optional[recorded_mod.Rows]) -> Optional[Recorded]:  # fmt: skip
    """The reading of every statement that sets one of *columns*, (table, column) lowered, and of one that may: on
    such a table with its columns not read, or on a table not read or not of *declared*, the DDL's
    (:mod:`panda.recorded`)."""
    if ctx.below is None or rows is None:
        return None
    records: dict[DefKey, list[tuple[SiteKey, ast.Call]]] = defaultdict(list)
    for recorder in recorders:
        callers = ctx.callers(*recorder)
        if callers is None:
            return None
        for one in callers:
            if one.def_ is None:
                return None
            records[one.def_].append((one.site, one.call))
    tables, names, found = {table for table, _column in columns}, {column for _table, column in columns}, []
    for write in writes:
        if "statement" not in write or write.get("kind") == "delete":
            continue
        table = _name(write.get("table") or {})
        named = [(_name(one["table"]), str(one["column"]).lower()) for one in write.get("columns") or ()]
        if columns & set(named):
            why = ""
        elif table in tables and not named:
            why = recorded_mod.NO_COLUMNS
        elif table not in declared and (not named or names & {column for _table, column in named}):
            why = recorded_mod.UNDECLARED if table else recorded_mod.NO_TABLE
        else:
            continue
        site, scope = key_from_json(write["site"], "SiteKey"), _scope(write)
        runs = key_from_json(write["runs_at"], "SiteKey") if write.get("runs_at") else None
        assert isinstance(site, SiteKey)
        def_ = key_from_json(write["scope"], "DefKey") if scope is not None else None
        found.append(recorded_mod.Write(
            site, def_ if isinstance(def_, DefKey) else None, ctx.function(*scope) if scope is not None else None,
            runs.span if isinstance(runs, SiteKey) else None, why, ctx.one_row(write), ctx.pieces(write)))  # fmt: skip
    return recorded_mod.read(found, records, ctx.below, rows)


def _times(table: str, clocks: list[str], ctx: Context) -> Optional[tuple[Clock, Optional[Clock]]]:
    """The finest of *clocks* and the one the table is partitioned by; None where the DDL does not order them."""
    types, solid = ctx.types.get(table, {}), ctx.not_null.get(table, frozenset())
    made = {name: Clock(ColumnKey(TableKey(table), name), types.get(name), (name not in solid) if types else None, "db")
            for name in clocks}  # fmt: skip
    if len(made) > 1:
        ranks = {name: _fineness(types.get(name)) for name in made}
        best = max(ranks.values(), key=lambda one: -1 if one is None else one)
        finest = [name for name, rank in ranks.items() if rank == best]
        if None in ranks.values() or len(finest) != 1:
            return None
    else:
        finest = list(made)
    _kind, by = ctx.partitions.get(table, ("", ()))
    return made[finest[0]], next((made[name] for name in by if name in made), None)


def _fineness(type_: Optional[str]) -> Optional[int]:
    """The digits of a second a DDL date type keeps: DATE 0, TIMESTAMP(n) n, TIMESTAMP 6 (Oracle's default)."""
    text = (type_ or "").upper().replace(" ", "")
    if text == "DATE":
        return 0
    if text.startswith("TIMESTAMP"):
        inner = text[len("TIMESTAMP"):]
        return int(inner[1:inner.index(")")]) if inner.startswith("(") and ")" in inner else 6
    return None


def _derived(write: Mapping[str, Any], name: str, cls: str, rows: set[str], statements: Mapping[str, frozenset[str]],
             writers: Mapping[tuple[str, str], set[tuple[str, str]]],
             ctx: Context) -> Optional[dict[str, set[SiteKey]]]:  # fmt: skip
    """How *write*, one INSERT's set of the column *name*, came by the value of *cls* 's attribute of that name: each
    way with its open calls; None where some way is not that attribute's."""
    value = write["value"]
    if write.get("kind") == "copy":
        sources = statements.get(str(write["statement"]["text"]), frozenset()) - {_name(write.get("table") or {})}
        inner = value.get("value") or {}
        same = str(inner.get("text") or "").lower() == name and not value.get("bind")
        return {COPIED: set()} if same and len(sources) == 1 and sources <= rows else None
    scope = _scope(write)
    func = ctx.function(*scope) if scope is not None else None
    if not value.get("bind") or func is None or scope is None:
        return None
    held = _bind_values(func, str(value["bind"]))
    if not held:
        return None
    params = {one.arg: one.annotation for one in (*func.args.posonlyargs, *func.args.args, *func.args.kwonlyargs)}
    if any(isinstance(one, ast.Name) and isinstance(one.ctx, ast.Store) and one.id in params for one in ast.walk(func)):
        return None  # a parameter bound again may hold another value
    callers = ctx.callers(*scope)
    found: dict[str, set[SiteKey]] = {}
    for one in held:
        if isinstance(one, ast.Name) and one.id in params and one.id.lower() == name:
            writing = {one for table in rows for column in (name, "*") for one in writers.get((table, column), ())}
            if callers is None or not callers or any(caller.scope not in writing for caller in callers):
                return None
            found.setdefault(PARAMETER, set())
        elif isinstance(one, ast.Attribute) and isinstance(one.value, ast.Name) and one.attr.lower() == name \
                and _names_class(params.get(one.value.id), cls):  # fmt: skip
            found.setdefault(SPEC_OBJECT, set())
        elif isinstance(one, ast.Subscript) and isinstance(one.value, ast.Name) and one.value.id in params \
                and isinstance(one.slice, ast.Constant) and str(one.slice.value).lower() == name:  # fmt: skip
            if callers is None:
                return None
            found.setdefault(HANDED_DICT, set()).update(
                caller.site for caller in callers if _hands(caller.call, func, one.value.id))
        else:
            return None
    return found


def _bind_values(func: _Function, bind: str) -> Optional[list[ast.expr]]:
    """Every value the function stores under the key *bind*; None where a store under a key not constant may write
    another (one storing None alone aside: a "NULL" turned into NULL hands nothing over)."""
    found: list[ast.expr] = []
    for node in ast.walk(func):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if not isinstance(target, ast.Subscript):
                    continue
                if isinstance(target.slice, ast.Constant):
                    if target.slice.value == bind:
                        found.append(node.value)
                elif not (isinstance(node.value, ast.Constant) and node.value.value is None):
                    return None
        elif isinstance(node, ast.Dict):
            found += [value for key, value in zip(node.keys, node.values, strict=True)
                      if isinstance(key, ast.Constant) and key.value == bind]  # fmt: skip
    return found


def _names_class(annotation: Optional[ast.expr], cls: str) -> bool:
    """Whether *annotation* is the class *cls*, alone or with None (``JobSpec``, ``"JobSpec | None"``,
    ``Optional[JobSpec]``)."""
    if annotation is None:
        return False
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            annotation = ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return False
    names = {one.id if isinstance(one, ast.Name) else one.attr for one in ast.walk(annotation)
             if isinstance(one, (ast.Name, ast.Attribute))}  # fmt: skip
    return cls in names and names <= {cls, "Optional", "typing"}


def _hands(call: ast.Call, func: _Function, name: str) -> bool:
    """Whether *call* hands *func* 's parameter *name* a value (by keyword, by position, or by a spread)."""
    if any(one.arg in (name, None) for one in call.keywords) or any(isinstance(one, ast.Starred) for one in call.args):
        return True
    order = [one.arg for one in (*func.args.posonlyargs, *func.args.args)]
    if name not in order:
        return False
    skipped = 1 if order[:1] in (["self"], ["cls"]) and isinstance(call.func, ast.Attribute) else 0
    return order.index(name) - skipped < len(call.args)


# --- JSON ---


def _clock_json(one: Clock) -> dict[str, Any]:
    return {"column": sql_keys.to_json(one.column), "type": one.type, "nullable": one.nullable, "clock": one.clock}


def _clock_from(value: Mapping[str, Any]) -> Clock:
    if set(value) != {"column", "type", "nullable", "clock"}:
        raise KeyFormError(f"a history clock's fields: {sorted(value)}")
    column = sql_keys.from_json(value["column"], "ColumnKey")
    assert isinstance(column, ColumnKey)
    return Clock(column, value["type"], value["nullable"], value["clock"])


def history_json(one: HistoryOf, table: Optional[ModuleTable] = None) -> dict[str, Any]:
    return {
        "attribute": key_json(one.attribute, table),
        "table": sql_keys.to_json(one.table),
        "value": sql_keys.to_json(one.value),
        "derivations": [{"kind": way.kind, "open_at": [key_json(at, table) for at in way.open_at]}
                        for way in one.derivations],
        "time": _clock_json(one.time),
        "partition_time": _clock_json(one.partition_time) if one.partition_time is not None else None,
        "row_key": [sql_keys.to_json(key) for key in one.row_key],
        "followed": one.followed,
        "recorded": recorded_json(one.recorded, table) if one.recorded is not None else None,
    }


_FIELDS = {"attribute", "table", "value", "derivations", "time", "partition_time", "row_key", "followed", "recorded"}


def history_from_json(value: Mapping[str, Any], table: Optional[ModuleTable] = None) -> HistoryOf:
    if set(value) != _FIELDS:
        raise KeyFormError(f"a HistoryOf's fields: {sorted(set(value) ^ _FIELDS)}")
    attribute = key_from_json(value["attribute"], "AttributeKey", table)
    held, column = sql_keys.from_json(value["table"], "TableKey"), sql_keys.from_json(value["value"], "ColumnKey")
    assert isinstance(attribute, AttributeKey) and isinstance(held, TableKey) and isinstance(column, ColumnKey)
    derivations = []
    for one in value["derivations"]:
        sites = [key_from_json(at, "SiteKey", table) for at in one["open_at"]]
        derivations.append(Derivation(one["kind"], tuple(at for at in sites if isinstance(at, SiteKey))))
    keys = [sql_keys.from_json(one, "ColumnKey") for one in value["row_key"]]
    if value["followed"] not in (None, *PREMISE_TEXTS):
        raise KeyFormError(f"followed names a premise of {tuple(PREMISE_TEXTS)}, not {value['followed']!r}")
    return HistoryOf(
        attribute, held, column, tuple(derivations), _clock_from(value["time"]),
        _clock_from(value["partition_time"]) if value["partition_time"] is not None else None,
        tuple(one for one in keys if isinstance(one, ColumnKey)), value["followed"],
        recorded_from_json(value["recorded"], table) if value["recorded"] is not None else None,
    )  # fmt: skip
