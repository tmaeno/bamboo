"""Moves: a row of a class's table family deleted from one table and inserted into another (or the same) by one
function, read at build time (M2b step 10; design_life d2 with R1547 / R1548 folded; the auditor's R1550 - R1552,
R1559, R1564, R1572).

The family of a class is the tables whose TableRecord names it (``rows_of``) and their ``family``; a table no class
names is not read.  For each family INSERT (or copy) run *I* of a function, *R(I)* is the DELETE runs of that function
on *I*'s family with a path to *I*, or from *I* to them, passing no other INSERT run on it
(:func:`bamboo.codemap.panda.flow.runs_after`, no turn restriction).  A *candidate* is *I* with the DELETEs of *R(I)*
whose local identity origins equal *I*'s (non-empty); where none does and *R(I)* is not empty, *I* with all of *R(I)*,
open on ``identity``.  A DELETE in some *R(I)* but in no candidate is a *stray*: on a path to or from a family INSERT
whose identity M3 did not match -- a deletion of another row, or the same object moved where M3 did not see it -- so a
reader takes it as open, not as a deletion (R1559 1).  A DELETE matched by two INSERTs opens both candidates
(``paired-twice``, R1559 2).

A candidate closes where all of these hold, else it is open with each rule that failed and its line:

A call that may end the transaction below it -- ``get_resource_type_job`` comes to a commit -- is an end wherever these
speak of one, on the paths that take it: it is laid into the parse as ``if <may>: self._commit()`` (:func:`lay_through`;
panda.hiddenends, R1867).

- ``transaction`` (M1): where the function owns its transaction, a begin it runs before both runs with no end between,
  and in one turn of each loop holding both no transaction end (commit or rollback) on a path from one run to the
  other -- a path through a zero-row guard (below) deletes nothing, so an end there is not between them (R1559 3);
- ``all-or-nothing`` (M2): every path from the pair's first run to a commit, in one turn of each loop holding both,
  passes the second run first, or leaves through a zero-row guard of a DELETE, or passes a rollback.  The guard is a
  positive list: ``<name> = <cursor>.rowcount`` as the next statement after the DELETE's run (or after an if / else
  every arm of which ends with one of the candidate's DELETE runs), on the DELETE's own cursor, then a later ``if``
  on that name -- the name unrebound and the cursor running nothing between -- testing ``<name> == 0``, ``not <name>``
  or ``<name> < 1``, or ``<name> != 1`` where the DELETE keys on its table's identity and identity_unique is True
  (resting on schema-is-stamped-ddl, in the move's premises).  Its taken arm is read as a stop: a ``pass`` put at the
  head of the arm, on a parse of the module made for that candidate alone (a bare ``continue`` holds no stop of its
  own).  Each handler a raise from the later run reaches, inside out, opens the move unless every path through it
  rolls back or raises before a commit, a jump or its end (:func:`handler_ends`, R1572 1).  And an exit -- a
  ``return`` or the body's end, in one turn -- after the first run without the second, but through the guard or after
  a commit or a rollback, opens it: the transaction is left open with the move half done, the caller's to commit
  where the function owns none (``caller-owned``), the next commit on the connection's where it does;
- ``caller-owned`` (R1548 1): where the function begins no transaction, commits none, or commits only under an ``if``
  on a parameter.  Where one parameter decides and the function never binds it again, the exits and the handlers are
  read once for each of its two values, each ``if <p>`` / ``if not <p>`` / ``if <p> and ...`` / ``if <p> or ...``
  taking the arm that value takes: a handler's ``if useCommit: rollback`` and ``if not useCommit: raise`` are never
  both passed by (R1564 1).  A raise that may leave the function before a rollback (:func:`escapes`; an owner's too)
  is safe only where the calls into it are every one (callers_of) and, at each that hands the deciding parameter a
  value that may be false (every one where none decides), the raise goes up through the caller's enclosing tries to
  a handler that rolls back on every path, or on to the caller's callers, to MAX_DEPTH levels; a handler committing
  or leaving first, a list not whole, or a level beyond opens it (R1572 2).  A positional argument is read past
  ``self`` / ``cls`` only for a method (R1572 3);
- ``identity`` (M3): the DELETEs' and the INSERT's identity terms have equal local origins (KeyFrom sources of the
  function itself, a ``rows`` source followed through its read's own identity term, two hops); where a ``rows`` origin
  remains -- a row set -- the binds of every run take one name, a target of a ``for`` holding both runs, not bound
  again between them (a bind read off a dict display or ``<dict>[":<column>"] = <name>`` after the dict's last
  binding, or, for a run binding an object's values, off its rows source's read); and between the pair's first and
  last runs, in either order (R1572 4), no store that may set the identity on the INSERT's object: an attribute store
  of an identity attribute, a ``setattr`` / ``__setattr__`` / ``pack`` call, a binding of the object's name, or a call
  handed the object whose callees are not all placed or one of which stores on a parameter so.

A closed candidate rests on schema-is-stamped-ddl and identity-names-one-object (the INSERT's row is the DELETE's
object), as (key, "assumed") pairs; an open one, and a stray, carry none.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from bamboo.codemap.core import astwalk, pathcond
from bamboo.codemap.core import keys as core_keys
from bamboo.codemap.core.astwalk import walk
from bamboo.codemap.core.census import ASSUMED
from bamboo.codemap.core.keys import SiteKey
from bamboo.codemap.core.reaching import reaching, reaching_end
from bamboo.codemap.panda import flow, transactions
from bamboo.codemap.panda.movers import (
    IDENTITY_NAMES_ONE_OBJECT,
    SCHEMA_IS_STAMPED_DDL,
    identity_unique,
)
from bamboo.codemap.sql.statement import where_is_filled

TRANSACTION, ALL_OR_NOTHING, CALLER_OWNED, IDENTITY = "transaction", "all-or-nothing", "caller-owned", "identity"
PAIRED_TWICE = "paired-twice"
#: The rules a candidate is read by, in order; an open record names one per failure.
RULES = (TRANSACTION, ALL_OR_NOTHING, CALLER_OWNED, IDENTITY, PAIRED_TWICE)
#: A closed move's premises (design_life d2): the DDL's tables and keys, and the INSERT's row being the DELETE's object.
CLOSED_PREMISES = ((SCHEMA_IS_STAMPED_DDL, ASSUMED), (IDENTITY_NAMES_ONE_OBJECT, ASSUMED))
DELETE_KINDS = ("delete",)
INSERT_KINDS = ("insert", "copy")
_ZERO_TESTS = ("{}==0", "not{}", "{}<1")
_ONE_TEST = "{}!=1"
_TERM = re.compile(r"^\s*(?:\w+\.)?(\w+)\s*(?:=|in\b)", re.IGNORECASE)
_EXECUTES = ("execute", "executemany")
_STORING_CALLS = ("setattr", "__setattr__", "pack")
_Function = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True)
class Move:
    """One candidate: *owner* ``path::qualname``, the rows' *cls*, the DELETEs' *sources* and the INSERT's *targets*
    (tables, lowered; a run on a table named at run time lists each it may be: one of them per run, never all --
    R1564 2), the DELETE runs' sites and the INSERT
    run's (its WriterKey), the *begin* line the runs share (None where the caller owns the transaction) and the
    function's transaction *ends* (lines), *open* (rule, line) pairs -- empty where it closed -- and *premises*, (key,
    verdict) pairs."""

    owner: str
    cls: str
    sources: tuple[str, ...]
    targets: tuple[str, ...]
    deletes: tuple[SiteKey, ...]
    insert: SiteKey
    begin: Optional[int]
    ends: tuple[int, ...]
    open: tuple[tuple[str, int], ...]
    premises: tuple[tuple[str, str], ...]

    @property
    def closed(self) -> bool:
        return not self.open


@dataclass(frozen=True)
class Through:
    """One kind of end a call may make of its function's transaction below it, or a read of a def inside or of a method
    (panda.hiddenends; a call that may do either is here twice): its place in its module (line, col, end line, end col),
    whether it is a *commit*, else a rollback, and whether it comes where the ``with`` around the call is left
    (*leaves*)."""

    span: tuple[int, int, int, int]
    commit: bool
    leaves: bool


@dataclass(frozen=True)
class Stray:
    """A family DELETE run on a path to family INSERT runs (*inserts*) that no candidate holds: their identities did
    not match (R1559 1).  Open, with no premises."""

    owner: str
    cls: str
    sources: tuple[str, ...]
    delete: SiteKey
    inserts: tuple[SiteKey, ...]


def _site(value: Any, table: Optional[Any]) -> SiteKey:
    site = core_keys.from_json(value, "SiteKey", table)
    assert isinstance(site, SiteKey)
    return site


def move_json(move: Move) -> dict[str, Any]:
    """*move* as the dump writes it."""
    return {
        "owner": move.owner, "class": move.cls, "sources": list(move.sources), "targets": list(move.targets),
        "deletes": [core_keys.to_json(one) for one in move.deletes], "insert": core_keys.to_json(move.insert),
        "begin": move.begin, "ends": list(move.ends), "closed": move.closed,
        "open": [list(one) for one in move.open], "premises": [list(one) for one in move.premises],
    }  # fmt: skip


def move_from_json(value: Mapping[str, Any], table: Optional[Any] = None) -> Move:
    """A dump's move, read back (*table* the dump's module table, for a format-2 dump)."""
    return Move(
        owner=str(value["owner"]), cls=str(value["class"]), sources=tuple(value["sources"]),
        targets=tuple(value["targets"]), deletes=tuple(_site(one, table) for one in value["deletes"]),
        insert=_site(value["insert"], table), begin=value.get("begin"), ends=tuple(value.get("ends", ())),
        open=tuple((str(rule), int(line)) for rule, line in value.get("open", ())),
        premises=tuple((str(key), str(verdict)) for key, verdict in value.get("premises", ())),
    )  # fmt: skip


def stray_json(stray: Stray) -> dict[str, Any]:
    """*stray* as the dump writes it."""
    return {
        "owner": stray.owner, "class": stray.cls, "sources": list(stray.sources),
        "delete": core_keys.to_json(stray.delete),
        "inserts": [core_keys.to_json(one) for one in stray.inserts],
    }  # fmt: skip


def stray_from_json(value: Mapping[str, Any], table: Optional[Any] = None) -> Stray:
    """A dump's stray, read back."""
    return Stray(
        owner=str(value["owner"]), cls=str(value["class"]), sources=tuple(value["sources"]),
        delete=_site(value["delete"], table), inserts=tuple(_site(one, table) for one in value["inserts"]),
    )  # fmt: skip


# --- the runs ------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Run:
    """A DELETE or INSERT run on family tables: the function (module *path*, *qualname*, *ordinal*), the Write's
    *kind*, the class and the *tables* (lowered, sorted: each a table named at run time may be), the run's site and its
    position."""

    path: str
    qualname: str
    ordinal: int
    kind: str
    cls: str
    tables: tuple[str, ...]
    site: SiteKey
    line: int
    col: int

    @property
    def owner(self) -> str:
        return f"{self.path}::{self.qualname}"

    @property
    def bare(self) -> str:
        return self.qualname.rsplit(".", 1)[-1]


def families(records: Iterable[Any]) -> dict[str, str]:
    """Each table a class's family holds (lowered), by its class: a TableRecord naming its class (``rows_of``) names
    itself and its ``family``."""
    held: dict[str, str] = {}
    for record in sorted(records, key=lambda one: str(one.name)):
        cls = getattr(record, "rows_of", "")
        if not cls:
            continue
        for name in (record.name, *(getattr(record, "family", ()) or ())):
            held.setdefault(str(name).lower(), cls)
    return held


def _write_table(write: Mapping[str, Any]) -> str:
    table = (write.get("table") or {}).get("name") or ""
    if not table:
        table = next((str((one.get("table") or {}).get("name") or "") for one in write.get("columns") or ()), "")
    return str(table).lower()


def runs_of(writes: Iterable[Mapping[str, Any]], table_class: Mapping[str, str]) -> list[Run]:
    """The DELETE and INSERT runs on family tables, one per run site, kind and class (a run's column Writes collapse;
    a run on a table named at run time holds each table its Writes name)."""
    found: dict[tuple[str, str, int, int, str, str], tuple[int, set[str], SiteKey]] = {}
    for write in writes:
        kind = str(write.get("kind"))
        if kind not in DELETE_KINDS and kind not in INSERT_KINDS:
            continue
        table = _write_table(write)
        if table not in table_class:
            continue
        scope, span = write.get("scope") or {}, ((write.get("site") or {}).get("span") or {})
        if not scope or not span:
            continue
        module, qualname = str(scope["module"]["path"]), str(scope.get("qualname", ""))
        held = (module, qualname, int(span["line"]), int(span["col"]), kind, table_class[table])
        if held not in found:
            found[held] = (int(scope.get("ordinal", 0)), set(), _site(write["site"], None))
        found[held][1].add(table)
    runs = [Run(path, qualname, ordinal, kind, cls, tuple(sorted(tables)), site, line, col)
            for (path, qualname, line, col, kind, cls), (ordinal, tables, site) in found.items()]  # fmt: skip
    return sorted(runs, key=lambda one: (one.path, one.qualname, one.line, one.col, one.kind, one.cls))


def one_row_reader(records: Iterable[Any], ctx: Context) -> Callable[[Mapping[str, Any]], bool]:
    """For a build's SQL Write (JSON), whether its statement changes one row at most (:meth:`_Reader.one_row`)."""
    held = list(records)
    table_class = families(held)
    reader = _Reader(ctx, {str(one.name).lower(): one for one in held}, table_class)

    def one_row(write: Mapping[str, Any]) -> bool:
        table, scope = _write_table(write), write.get("scope") or {}
        if table not in table_class or "qualname" not in scope:
            return False
        site = _site(write["site"], None)
        return reader.one_row(Run(str(scope["module"]["path"]), str(scope["qualname"]), int(scope.get("ordinal", 0)),
                                  str(write.get("kind")), table_class[table], (table,), site, site.span.line,
                                  site.span.col))  # fmt: skip

    return one_row


# --- what the rules read beyond one function -------------------------------------------------------------------------


@dataclass(frozen=True)
class Context:
    """What the rules read beyond a function's own text: the KeyFrom records (models or their JSON), the calls into a
    definition (module path, qualname, ordinal) -- (path, line, col) each; None where not every one is known --, the
    definitions a call at (path, line, col) may run -- (path, qualname) each; None where not every one is placed --,
    each module's text by path, its calls that may end their function's transaction (:class:`Through`), and the WHERE of
    each text a run may run (Statement.where; None: it has none, or the code fills a part of it, which may be an ``OR``:
    ``AND`` binds tighter); empty where not every text is read."""

    key_froms: Sequence[Any]
    callers: Callable[[str, str, int], Optional[list[tuple[str, int, int]]]]
    callees: Callable[[str, int, int], Optional[list[tuple[str, str]]]]
    text_of: Callable[[str], Optional[str]]
    through: Callable[[str], Iterable[Through]]
    wheres: Callable[[SiteKey], Sequence[Optional[Mapping[str, Any]]]] = lambda _site: ()


def wheres_of(statements: Iterable[Mapping[str, Any]], runs: Iterable[Mapping[str, Any]]
              ) -> Callable[[SiteKey], Sequence[Optional[Mapping[str, Any]]]]:  # fmt: skip
    """:attr:`Context.wheres` off a build's Statements and its runs of them (JSON)."""
    held = {(_site(one["key"]["site"], None), one["key"]["text"]):
            None if where_is_filled(one["text"]) else one["where"] for one in statements}  # fmt: skip
    texts = {_site(one["site"], None): [held[_site(two["statement"]["site"], None), two["statement"]["text"]]
                                        for two in one["statements"]] for one in runs if one["complete"]}  # fmt: skip
    return lambda site: texts.get(site, ())


def names_one_row(where: Optional[Mapping[str, Any]], columns: Iterable[str], tables: Iterable[str]) -> bool:
    """Whether *where* (Statement.where) holds each of *columns*, of one of *tables*, to one value in every row: by
    ``=`` with a bind or a constant, under no OR.  updateEventRanges runs ``WHERE PandaID=:pandaID`` or the same with
    ``OR jobsetID=:pandaID``: the second does not."""
    return set(columns) <= {column for column, _value in _held_to_one(where, tables)}


def bound_to(where: Optional[Mapping[str, Any]], column: str, tables: Iterable[str]) -> Optional[str]:
    """The one bind *where* holds *column* to, as :func:`names_one_row` reads it; None for none or several."""
    found = {str(value["binds"][0]) if value["kind"] == "bind" else None
             for held, value in _held_to_one(where, tables) if held == column}  # fmt: skip
    return next(iter(found)) if len(found) == 1 else None


def _held_to_one(where: Optional[Mapping[str, Any]], tables: Iterable[str]) -> list[tuple[str, Mapping[str, Any]]]:
    """Each column of *tables* that *where* compares by ``=`` with a bind or a constant, under no OR, and that value."""
    held, met = [where] if where is not None else [], []
    named = frozenset(tables)
    while held:
        one = held.pop()
        if one["node"] == "all" or (one["node"] == "any" and len(one["items"]) == 1):
            held.extend(one["items"])
        elif one["op"] == "=" and one["column"] is not None and one["values"][0]["kind"] in ("bind", "constant") and (
                one["column"]["table"]["name"].lower() in named):  # fmt: skip
            met.append((one["column"]["column"].lower(), one["values"][0]))
    return met


def _get(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


class _Reader:
    """The shared reads of one build: KeyFroms by (owner, statement line), each class's identity (columns and
    attributes), the TableRecords by table, and each module parsed once, read only, for callers and callees."""

    def __init__(self, ctx: Context, records: Mapping[str, Any], table_class: Mapping[str, str]) -> None:
        self.ctx, self.records, self.table_class = ctx, records, table_class
        self.keys: dict[tuple[str, int], list[Any]] = {}
        for key in ctx.key_froms:
            self.keys.setdefault((str(_get(key, "owner", "")), int(_get(key, "statement", 0) or 0)), []).append(key)
        self.identity: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
        for name, cls in sorted(table_class.items()):
            record = records.get(name)
            columns = tuple(str(one).lower() for one in (getattr(record, "identity", ()) or ()))
            attrs = tuple(str(one).lower() for one in (getattr(record, "identity_attrs", ()) or ()))
            if columns and cls not in self.identity:
                self.identity[cls] = (columns, attrs)
        self._trees: dict[str, Optional[ast.Module]] = {}

    def tree_of(self, path: str) -> Optional[ast.Module]:
        if path not in self._trees:
            text = self.ctx.text_of(path)
            tree = ast.parse(text) if text is not None else None
            if tree is not None:
                pathcond.attach_parents(tree)
                lay_through(tree, self.ctx.through(path))
            self._trees[path] = tree
        return self._trees[path]

    def _terms(self, run: Run, line: int, column: str) -> list[Any]:
        out = []
        for key in self.keys.get((f"{run.path}::{run.bare}", line), ()):
            held = _TERM.match(str(_get(key, "term", "")))
            if held is not None and held.group(1).lower() == column:
                out.append(key)
        return out

    def one_row(self, run: Run) -> bool:
        """Whether *run* changes one row at most: every text it runs holds the whole identity of its class to one value
        (:func:`names_one_row`), and the DDL makes the identity unique in each table it may write."""
        columns = self.identity.get(run.cls, ((), ()))[0]
        texts = self.ctx.wheres(run.site)
        return bool(columns) and bool(texts) and all(names_one_row(one, columns, run.tables) for one in texts) and all(
            identity_unique(self.records.get(one)) is True for one in run.tables)  # fmt: skip

    def origins(self, run: Run, line: int, column: str, hops: int = 2) -> frozenset[tuple[str, Any]]:
        """The local origins of *column*'s term at *line* of *run*'s function (module docstring, M3)."""
        out: set[tuple[str, Any]] = set()
        for key in self._terms(run, line, column):
            for src in _get(key, "sources", ()) or ():
                if not str(_get(src, "site_owner", "")).endswith(f"::{run.bare}"):
                    continue
                kind = str(_get(src, "kind", ""))
                if kind == "rows":
                    at = _get(src, "site_line") or _get(src, "line")
                    up = self.origins(run, int(at), column, hops - 1) if at and hops > 0 else frozenset()
                    out |= up if up else {("rows", at)}
                else:
                    out.add((kind, str(_get(src, "name", ""))))
        return frozenset(out)

    def identity_of(self, run: Run) -> Optional[tuple[frozenset[tuple[str, Any]], ...]]:
        """*run*'s local identity origins, one set per identity column of its class; None where one is empty."""
        columns = self.identity.get(run.cls, ((), ()))[0]
        held = tuple(self.origins(run, run.line, column) for column in columns)
        return held if held and all(held) else None

    def rows_lines(self, run: Run, column: str) -> list[int]:
        """The lines of *run*'s function whose rows fill *column*'s term at its statement (its local rows sources)."""
        found: list[int] = []
        for key in self._terms(run, run.line, column):
            for src in _get(key, "sources", ()) or ():
                at = _get(src, "site_line") or _get(src, "line")
                local = str(_get(src, "site_owner", "")).endswith(f"::{run.bare}")
                if local and _get(src, "kind") == "rows" and at and int(at) not in found:
                    found.append(int(at))
        return found


# --- reading one function ------------------------------------------------------------------------------------------


def _function(tree: ast.AST, run: Run) -> Optional[_Function]:
    found = [
        one for one in walk(tree)
        if isinstance(one, (ast.FunctionDef, ast.AsyncFunctionDef)) and one.name == run.bare
        and one.lineno <= run.line <= (one.end_lineno or one.lineno)
    ]  # fmt: skip
    return min(found, key=lambda one: (one.end_lineno or one.lineno) - one.lineno) if found else None


def _statement_at(func: ast.AST, line: int, col: int) -> Optional[ast.stmt]:
    call = next((one for one in walk(func) if isinstance(one, ast.Call) and one.lineno == line
                 and one.col_offset == col), None)  # fmt: skip
    if call is None:
        return None
    return next((one for one in pathcond.ancestors(call) if isinstance(one, ast.stmt)), None)


def _sequence_of(stmt: ast.stmt) -> Optional[tuple[list[ast.stmt], int]]:
    parent = getattr(stmt, "parent", None)
    for field in ("body", "orelse", "finalbody"):
        seq = getattr(parent, field, None)
        if isinstance(seq, list):
            for index, one in enumerate(seq):
                if one is stmt:
                    return seq, index
    return None


def _execute_of(stmt: ast.AST) -> Optional[ast.Call]:
    return next((one for one in walk(stmt) if isinstance(one, ast.Call) and isinstance(one.func, ast.Attribute)
                 and one.func.attr in _EXECUTES), None)  # fmt: skip


def _cursor_of(node: ast.AST) -> Optional[str]:
    call = _execute_of(node)
    return ast.unparse(call.func.value) if call is not None and isinstance(call.func, ast.Attribute) else None


def _ends_in_delete(stmt: ast.stmt, deletes: Sequence[ast.stmt]) -> bool:
    """Whether *stmt* is an if / else every arm of which ends with one of *deletes* (an ``elif`` read as an arm)."""
    if not isinstance(stmt, ast.If) or not stmt.orelse:
        return False
    for arm in (stmt.body, stmt.orelse):
        last = arm[-1]
        if not any(last is one for one in deletes) and not _ends_in_delete(last, deletes):
            return False
    return True


def guard_arm(delete: ast.stmt, deletes: Sequence[ast.stmt], unique: bool) -> Optional[list[ast.stmt]]:
    """The taken arm of *delete*'s zero-row guard (module docstring, M2), None where it has none; *unique* where the
    ``!= 1`` form holds (:meth:`_Reader.one_row`)."""
    anchor: ast.stmt = delete
    while True:
        held = _sequence_of(anchor)
        if held is None:
            return None
        seq, index = held
        if index + 1 < len(seq):
            break
        parent = getattr(anchor, "parent", None)
        if not (isinstance(parent, ast.If) and _ends_in_delete(parent, deletes)):
            return None
        anchor = parent
    read, cursor = seq[index + 1], _cursor_of(delete)
    if not (cursor is not None and isinstance(read, ast.Assign) and len(read.targets) == 1
            and isinstance(read.targets[0], ast.Name) and isinstance(read.value, ast.Attribute)
            and read.value.attr == "rowcount" and ast.unparse(read.value.value) == cursor):  # fmt: skip
        return None
    name = read.targets[0].id
    for later in seq[index + 2 :]:
        if isinstance(later, ast.If):
            spelled = ast.unparse(later.test).replace(" ", "")
            if spelled in {form.format(name) for form in _ZERO_TESTS} or (unique and spelled == _ONE_TEST.format(name)):
                return later.body
        rebound = any(isinstance(one, ast.Name) and one.id == name and isinstance(one.ctx, ast.Store)
                      for one in walk(later))  # fmt: skip
        if rebound or any(_cursor_of(one) == cursor for one in walk(later) if isinstance(one, ast.Call)):
            return None
    return None


def _mark(arm: list[ast.stmt]) -> ast.stmt:
    """A ``pass`` put at the head of *arm*: the stop read for it."""
    head = arm[0]
    marker = ast.Pass()
    ast.copy_location(marker, head)
    marker.end_lineno, marker.end_col_offset = head.lineno, head.col_offset
    marker.parent = getattr(head, "parent", None)  # type: ignore[attr-defined]
    arm.insert(0, marker)
    return marker


#: The test of an end laid in for a call (lay_through): no name of a program's, so nothing decides it.
_MAY = "a call may end it here"


def lay_through(tree: ast.Module, through: Iterable[Through]) -> None:
    """Put each call of *through* into *tree*, a parse of its own, as what it may do: ``if <may>: self._commit()``, or a
    rollback, before its statement -- in the body of a ``while`` whose test makes the call and after it, too --; where
    the end comes as a ``with`` is left, at the end of its body and before each jump in it; and before every statement
    of the function where no ``with`` is around a call that runs on after it."""
    held = [one for one in walk(tree) if isinstance(one, ast.expr)]
    held.sort(key=lambda one: isinstance(one, (ast.Call, ast.Name, ast.Attribute)))  # of one place, these before others
    calls = {(one.lineno, one.col_offset, one.end_lineno, one.end_col_offset): one for one in held}
    for one in sorted(through, key=lambda one: one.span):
        call = calls[one.span]
        statement = transactions._statement_of(call)
        if statement is None:
            raise ValueError(f"line {call.lineno}: a call that may end a transaction, in no statement")
        if not one.leaves:
            _lay(statement, one, call.lineno)
            if isinstance(statement, ast.While):
                _lay(statement.body[0], one, call.lineno)
                _lay(statement, one, call.lineno, after=True)
        elif isinstance(getattr(call, "parent", None), ast.withitem):
            assert isinstance(statement, (ast.With, ast.AsyncWith))
            jumps = [x for x in walk(statement) if isinstance(x, (ast.Return, ast.Break, ast.Continue))]
            for jump in jumps:
                _lay(jump, one, call.lineno)
            last = _may_end(one, call.lineno, statement)
            statement.body.append(last)
        else:
            func = pathcond.enclosing_function(call)
            assert func is not None  # of a method's own calls (panda.hiddenends)
            for other in [x for x in walk(func) if isinstance(x, ast.stmt) and x is not func]:
                _lay(other, one, call.lineno)


def _lay(statement: ast.stmt, through: Through, line: int, after: bool = False) -> None:
    """Put the end *through* may make before *statement*, or *after* it."""
    held = _sequence_of(statement)
    if held is None:
        raise ValueError(f"line {statement.lineno}: a statement in no block")
    sequence, index = held
    sequence.insert(index + after, _may_end(through, line, getattr(statement, "parent", None)))


def _may_end(through: Through, line: int, parent: Optional[ast.AST]) -> ast.If:
    """``if <may>: self._commit()`` of *line*, before any column of it: found by no reader of a place."""
    act = ast.Attribute(ast.Name("self", ast.Load()), "_commit" if through.commit else "_rollback", ast.Load())
    made = ast.If(ast.Name(_MAY, ast.Load()), [ast.Expr(ast.Call(act, [], []))], [])
    for one in ast.walk(made):
        if isinstance(one, (ast.stmt, ast.expr)):
            one.lineno = one.end_lineno = line
            one.col_offset = one.end_col_offset = -1
    pathcond.attach_parents(made)
    made.parent = parent  # type: ignore[attr-defined]
    return made


def _own(ends: Iterable[ast.stmt]) -> list[ast.stmt]:
    """Those of *ends* the function makes itself, not one laid in for a call."""
    def laid(one: ast.stmt) -> bool:
        up = getattr(one, "parent", None)
        return isinstance(up, ast.If) and isinstance(up.test, ast.Name) and up.test.id == _MAY

    return [one for one in ends if not laid(one)]


#: How a path through a handler ends (handler_ends): a rollback first, a raise first, or neither before a commit, a
#: jump or the handler's end.
ROLLED_BACK, RAISED, UNSAFE = "rollback", "raise", "unsafe"
#: How many levels of callers a raise out of the move's function is followed up (R1572 2); beyond them, open.  4, not
#: R1572's 3: the measured chains need it -- killEventServiceConsumers <- archiveJob (useCommit false) <-
#: updateUnmergedJobs <- propagateResultToJEDI <- killJob / finalizePendingJobs, whose handlers roll back first.
MAX_DEPTH = 4
_CATCH_ALL = ("Exception", "BaseException")


def _acts(node: ast.AST) -> set[str]:
    """The transaction acts *node*'s calls make, by the called name: "rollback", "commit"."""
    found: set[str] = set()
    for one in walk(node):
        if isinstance(one, ast.Call) and isinstance(one.func, ast.Attribute):
            attr = one.func.attr.lower()
            if "rollback" in attr:
                found.add(ROLLED_BACK)
            elif "commit" in attr:
                found.add("commit")
    return found


def handler_ends(stmts: Sequence[ast.stmt], arms: Mapping[int, str]) -> set[str]:
    """How the paths through *stmts* (a handler's body) end (R1572 1): ROLLED_BACK where a rollback comes first, RAISED
    where a raise does, UNSAFE where a commit comes first or the path leaves -- a return, continue or break, or the
    end -- with neither.  *arms*: the part (``body`` / ``orelse``) an ``if`` takes, by its id, where a parameter's value
    decides it (:func:`_decided`); both parts elsewhere.  A rollback or a raise inside a loop, a ``with`` or a nested
    ``try`` may not run: read on past it; a commit anywhere in a statement is a commit first.  A call before the
    rollback that may commit (``except: self.cleanup(); self._rollback()``) is one too: the end :func:`lay_through` put
    before it (R1585's limit, closed by R1867)."""
    for index, stmt in enumerate(stmts):
        rest = list(stmts[index + 1 :])
        if isinstance(stmt, ast.Raise):
            return {RAISED}
        if isinstance(stmt, ast.If):
            acts = _acts(stmt.test)
            if "commit" in acts:
                return {UNSAFE}
            if ROLLED_BACK in acts:
                return {ROLLED_BACK}
            part = arms.get(id(stmt))
            parts = [stmt.body] if part == "body" else [stmt.orelse] if part == "orelse" else [stmt.body, stmt.orelse]
            out: set[str] = set()
            for one in parts:
                out |= handler_ends([*one, *rest], arms)
            return out
        acts = _acts(stmt)
        if "commit" in acts:
            return {UNSAFE}
        simple = not isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try, ast.Match))
        if ROLLED_BACK in acts and simple:
            return {ROLLED_BACK}
        if isinstance(stmt, (ast.Return, ast.Continue, ast.Break)):
            return {UNSAFE}
    return {UNSAFE}


def _arms(taken: Sequence[tuple[ast.AST, str, int]]) -> dict[int, str]:
    return {id(node): part for node, part, _index in taken}


def _enclosing_try(func: ast.AST, node: ast.AST) -> Optional[ast.Try]:
    """The innermost ``try`` of *func* whose body holds *node*."""
    for anc in pathcond.ancestors(node):
        if anc is func:
            return None
        if isinstance(anc, ast.Try) and any(node is one or any(node is x for x in walk(one)) for one in anc.body):
            return anc
    return None


def escapes(func: ast.AST, node: ast.AST, decided: Sequence[Sequence[tuple[ast.AST, str, int]]]) -> bool:
    """Whether a raise at *node* may leave *func* before a rollback (R1572 2): no enclosing ``try`` catches all, or a
    handler's path raises first, up through the enclosing tries, under each value's arms."""
    current = node
    while True:
        held = _enclosing_try(func, current)
        if held is None:
            return True
        catch_all = any(one.type is None or ast.unparse(one.type) in _CATCH_ALL for one in held.handlers)
        ends = {end for taken in decided for one in held.handlers for end in handler_ends(one.body, _arms(taken))}
        if catch_all and RAISED not in ends:
            return False
        current = held


def _is_method(func: _Function) -> bool:
    names = [one.arg for one in func.args.args]
    return bool(names) and (names[0] in ("self", "cls") or isinstance(getattr(func, "parent", None), ast.ClassDef))


def _qual_ordinal(tree: ast.AST, func: _Function) -> tuple[str, int]:
    """*func*'s qualname and its ordinal among the definitions of that name in its module, in source order."""
    name = pathcond.qualified_name(func)
    same = sorted((one for one in walk(tree) if isinstance(one, (ast.FunctionDef, ast.AsyncFunctionDef))
                   and pathcond.qualified_name(one) == name), key=lambda one: (one.lineno, one.col_offset))  # fmt: skip
    return name, next((index for index, one in enumerate(same) if one is func), 0)


def _params(func: _Function) -> set[str]:
    return {one.arg for one in (*func.args.posonlyargs, *func.args.args, *func.args.kwonlyargs)}


def _owner(func: _Function, begins: Sequence[ast.stmt], commits: Sequence[ast.stmt]) -> tuple[bool, Optional[str]]:
    """Whether *func* owns its transaction, and where not, the parameter its commits are all conditional on (None
    where no one parameter decides)."""
    params = _params(func)

    def condition(stmt: ast.stmt) -> Optional[str]:
        for anc in pathcond.ancestors(stmt):
            if anc is func:
                return None
            if isinstance(anc, ast.If):
                names = sorted({one.id for one in walk(anc.test) if isinstance(one, ast.Name)} & params)
                if names:
                    return names[0]
        return None

    conditions = {condition(one) for one in commits}
    if begins and commits and None in conditions:
        return True, None
    named = conditions - {None}
    return False, (named.pop() if len(named) == 1 else None)


def _decided(func: _Function, param: Optional[str]) -> list[list[tuple[ast.AST, str, int]]]:
    """The arms each value of *param* takes in *func*'s own ``if`` statements -- ``if <p>``, ``if not <p>``, ``if <p>
    and ...`` (false: the ``else``; true: both arms) and ``if <p> or ...`` (true: the body; false: both arms) -- one
    list per value; one empty list (every arm) where no parameter decides or *func* may bind it again (R1564 1)."""
    if param is None or _rebinds(func, param):
        return [[]]

    def names_param(node: ast.expr) -> bool:
        return isinstance(node, ast.Name) and node.id == param

    out = []
    for value in (True, False):
        taken: list[tuple[ast.AST, str, int]] = []
        for one in walk(func):
            if not isinstance(one, ast.If) or pathcond.enclosing_function(one) is not func:
                continue
            test = one.test
            if names_param(test):
                taken.append((one, "body" if value else "orelse", 0))
            elif isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) and names_param(test.operand):
                taken.append((one, "orelse" if value else "body", 0))
            elif isinstance(test, ast.BoolOp) and any(names_param(x) for x in test.values):
                if isinstance(test.op, ast.And) and not value:
                    taken.append((one, "orelse", 0))
                elif isinstance(test.op, ast.Or) and value:
                    taken.append((one, "body", 0))
        out.append(taken)
    return out


def _rebinds(func: _Function, name: str) -> bool:
    """Whether *func* may bind *name* again after its call: an assignment, an augmented one, a ``del``, a ``for`` or
    ``with`` target, a walrus, a ``global`` or ``nonlocal`` naming it, or a nested function storing it (every store of
    the name under *func*, read as one)."""
    for one in walk(func):
        if isinstance(one, ast.Name) and one.id == name and isinstance(one.ctx, (ast.Store, ast.Del)):
            return True
        if isinstance(one, (ast.Global, ast.Nonlocal)) and name in one.names:
            return True
    return False


def _called_name(call: ast.Call) -> str:
    return ast.unparse(call.func).rsplit(".", 1)[-1]


def _bind_value(func: ast.AST, stmt: ast.stmt, column: str) -> Optional[ast.expr]:
    """The expression *stmt*'s run binds ``:<column>`` to, read off its dict (module docstring, M3); None where not
    read so."""
    call = _execute_of(stmt)
    if call is None or len(call.args) < 2:
        return None
    wanted, arg = f":{column}", call.args[1]

    def in_display(display: ast.expr) -> Optional[ast.expr]:
        if not isinstance(display, ast.Dict):
            return None
        return next((value for key, value in zip(display.keys, display.values, strict=True)
                     if isinstance(key, ast.Constant) and str(key.value).lower() == wanted), None)  # fmt: skip

    if isinstance(arg, ast.Dict):
        return in_display(arg)
    if not isinstance(arg, ast.Name):
        return None
    name = arg.id
    bindings = sorted((one for one in walk(func) if isinstance(one, ast.Assign) and one.lineno < stmt.lineno
                       and any(isinstance(t, ast.Name) and t.id == name for t in one.targets)),
                      key=lambda one: one.lineno)  # fmt: skip
    if not bindings:
        return None
    fresh = bindings[-1]

    def stores(one: ast.AST) -> bool:
        if not (isinstance(one, ast.Assign) and fresh.lineno < one.lineno < stmt.lineno and len(one.targets) == 1):
            return False
        target = one.targets[0]
        return (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id == name
                and isinstance(target.slice, ast.Constant) and str(target.slice.value).lower() == wanted)  # fmt: skip

    later = sorted((one for one in walk(func) if stores(one)), key=lambda one: getattr(one, "lineno", 0))
    return later[-1].value if later and isinstance(later[-1], ast.Assign) else in_display(fresh.value)


def _stores_on_parameters(func: _Function, attrs: Iterable[str]) -> bool:
    params, wanted = _params(func), set(attrs)
    for one in walk(func):
        if isinstance(one, ast.Attribute) and isinstance(one.ctx, ast.Store) and isinstance(one.value, ast.Name) \
                and one.value.id in params and one.attr.lower() in wanted:  # fmt: skip
            return True
        if isinstance(one, ast.Call) and _called_name(one) in _STORING_CALLS:
            return True
    return False


class _Candidate:
    """One candidate, read on its own parse of its module (module docstring)."""

    def __init__(self, reader: _Reader, deletes: Sequence[Run], insert: Run) -> None:
        self.reader, self.deletes, self.insert = reader, list(deletes), insert
        self.cls = insert.cls
        self.opened: list[tuple[str, int]] = []
        self.begin: Optional[int] = None
        self.ends: tuple[int, ...] = ()

    def open(self, rule: str, line: int) -> None:
        if (rule, line) not in self.opened:
            self.opened.append((rule, line))

    def read(self, text: Optional[str]) -> Move:
        func: Optional[_Function] = None
        if text is not None:
            tree = ast.parse(text)
            pathcond.attach_parents(tree)
            lay_through(tree, self.reader.ctx.through(self.insert.path))
            func = _function(tree, self.insert)
        i_stmt = _statement_at(func, self.insert.line, self.insert.col) if func is not None else None
        ds = [_statement_at(func, one.line, one.col) for one in self.deletes] if func is not None else []
        if func is None or i_stmt is None or not ds or any(one is None for one in ds):
            self.open(TRANSACTION, self.insert.line)  # the text not read: nothing is shown
        else:
            self._rules(func, [one for one in ds if one is not None], i_stmt)
        return Move(
            owner=self.insert.owner, cls=self.cls,
            sources=tuple(dict.fromkeys(t for one in self.deletes for t in one.tables)),
            targets=self.insert.tables, deletes=tuple(one.site for one in self.deletes), insert=self.insert.site,
            begin=self.begin, ends=self.ends, open=tuple(self.opened), premises=() if self.opened else CLOSED_PREMISES,
        )  # fmt: skip

    def _rules(self, func: _Function, ds: list[ast.stmt], i_stmt: ast.stmt) -> None:
        reader, insert = self.reader, self.insert
        columns, attrs = reader.identity.get(self.cls, ((), ()))
        # the zero-row guards' stops first: no flow is read of this tree before they are in it
        markers: list[ast.stmt] = []
        for run, d in zip(self.deletes, ds, strict=True):
            arm = guard_arm(d, ds, reader.one_row(run))
            if arm is not None:
                markers.append(_mark(arm))
        begins, commits, rollbacks = transactions._ends_of(func)
        ends = [*commits, *rollbacks]
        self.ends = tuple(sorted({one.lineno for one in _own(ends)}))
        owned, param = _owner(func, begins, _own(commits))
        # M1
        if owned:
            shared = [b for b in begins if all(flow.runs_after(b, one, ends) for one in (*ds, i_stmt))]
            if shared:
                self.begin = shared[0].lineno
            else:
                self.open(TRANSACTION, insert.line)
        for d in ds:
            for one, other in ((d, i_stmt), (i_stmt, d)):
                loops = flow.turn_loops(one, other)
                for end in ends:
                    if flow.runs_after(one, end, [other, *markers], once=loops) and \
                            flow.runs_after(end, other, [one], once=loops):  # fmt: skip
                        self.open(TRANSACTION, end.lineno)
        # M2, and the exits: a return or the body's end after the first run without the second leaves the move half
        # done in a transaction still open -- the caller's to commit, or the next commit on the connection (R1572 1)
        decided = _decided(func, param)
        returns = [one for one in walk(func)
                   if isinstance(one, ast.Return) and pathcond.enclosing_function(one) is func]  # fmt: skip
        exit_rule = ALL_OR_NOTHING if owned else CALLER_OWNED
        for d in ds:
            first, second = (d, i_stmt) if d.lineno <= i_stmt.lineno else (i_stmt, d)
            loops = flow.turn_loops(first, second)
            stops = [second, *markers, *rollbacks]
            for commit in commits:
                if flow.runs_after(first, commit, stops, once=loops):
                    self.open(ALL_OR_NOTHING, commit.lineno)
            # an exit after a commit or a rollback leaves no transaction open (the commit is M2's, above)
            killers = [one for one in (*stops, *commits) if one is not first]
            for taken in decided:
                for ret in returns:
                    if reaching(ret, [first], killers, entered=[first], once=loops, taken=taken):
                        self.open(exit_rule, ret.lineno)
                if reaching_end(func, [first], killers, entered=[first], once=loops, taken=taken):
                    self.open(exit_rule, func.end_lineno or func.lineno)
        # the handlers a raise from the later run reaches: every path, per value, rolls back or raises first (R1572 1)
        later = max((*ds, i_stmt), key=lambda one: (one.lineno, one.col_offset))
        current: ast.AST = later
        while (held := _enclosing_try(func, current)) is not None:
            for handler in held.handlers:
                if any(UNSAFE in handler_ends(handler.body, _arms(taken)) for taken in decided):
                    self.open(ALL_OR_NOTHING, handler.lineno)
            current = held
        # a raise leaving the function before a rollback: the calls into it, up to MAX_DEPTH (R1548 1, R1572 2)
        if any(escapes(func, one, decided) for one in (*ds, i_stmt)):
            bad = self._callers_unsafe(func, self.insert.path, self.insert.qualname, self.insert.ordinal, param, 1,
                                       frozenset())
            if bad is not None:
                self.open(CALLER_OWNED, bad)
        # M3
        self._identity(func, ds, i_stmt, columns, attrs)

    def _callers_unsafe(self, func: _Function, path: str, qualname: str, ordinal: int, param: Optional[str],
                        depth: int,
                        chain: frozenset[tuple[str, str, int, Optional[str]]]) -> Optional[int]:  # fmt: skip
        """None where a raise out of *func* is safe at every call into it -- each that hands *param* a value that may
        be false, or every one where *param* is None -- else the first unsafe call's line, or *func*'s own where its
        calls are not every one or lie beyond MAX_DEPTH (R1548 1, R1572 2 / 3).  At each call the raise goes up
        through the caller's enclosing tries: a handler whose path, per value of the caller's deciding parameter,
        commits or leaves first is unsafe; one that rolls back on every path stops it; a raise on, a ``try`` that
        does not catch all or none at all hands it to the caller's callers -- only those handing the caller's own
        deciding parameter a value that may be false where only that value lets it out.  A function already on the
        *chain* under the same filter (its parameter, or None: every call) adds no call: it is read where it was first
        met; met again under another filter it is followed under that one (R1577 2)."""
        reader = self.reader
        key = (path, qualname, ordinal, param)
        if key in chain:
            return None
        if depth > MAX_DEPTH:
            return func.lineno
        sites = reader.ctx.callers(path, qualname, ordinal)
        if sites is None:
            return func.lineno
        names = [one.arg for one in func.args.args]
        positional = names[1:] if _is_method(func) else names
        defaults = dict(zip(names[-len(func.args.defaults) :], func.args.defaults, strict=True)) \
            if func.args.defaults else {}  # fmt: skip
        for caller_path, line, col in sites:
            tree = reader.tree_of(caller_path)
            call = next((one for one in walk(tree) if isinstance(one, ast.Call) and one.lineno == line
                         and one.col_offset == col), None) if tree is not None else None  # fmt: skip
            if call is None or tree is None:
                return line
            if param is not None:
                given: Optional[ast.expr] = next((one.value for one in call.keywords if one.arg == param), None)
                if given is None and param in positional and positional.index(param) < len(call.args):
                    given = call.args[positional.index(param)]
                if given is None:
                    given = defaults.get(param)
                if isinstance(given, ast.Constant) and given.value is True:
                    continue
            holder = pathcond.enclosing_function(call)
            if holder is None:
                return line
            begins, commits, _rollbacks = transactions._ends_of(holder)
            holder_param = _owner(holder, begins, _own(commits))[1]
            decided = _decided(holder, holder_param)
            values: tuple[Optional[bool], ...] = (True, False) if len(decided) == 2 else (None,)
            up: list[Optional[bool]] = []  # the values under which the raise leaves the caller
            for value, taken in zip(values, decided, strict=True):
                arms = _arms(taken)
                current: ast.AST = call
                leaves = True
                while (held := _enclosing_try(holder, current)) is not None:
                    ends = {end for one in held.handlers for end in handler_ends(one.body, arms)}
                    if UNSAFE in ends:
                        return line
                    catch_all = any(one.type is None or ast.unparse(one.type) in _CATCH_ALL
                                    for one in held.handlers)  # fmt: skip
                    if catch_all and RAISED not in ends:
                        leaves = False
                        break
                    current = held
                if leaves:
                    up.append(value)
            if up:
                name, number = _qual_ordinal(tree, holder)
                onward = holder_param if up == [False] else None
                bad = self._callers_unsafe(holder, caller_path, name, number, onward, depth + 1, chain | {key})
                if bad is not None:
                    return bad
        return None

    def _identity(self, func: _Function, ds: list[ast.stmt], i_stmt: ast.stmt, columns: Sequence[str],
                  attrs: Sequence[str]) -> None:  # fmt: skip
        reader, insert = self.reader, self.insert
        wanted = reader.identity_of(insert)
        if not columns or wanted is None or any(reader.identity_of(one) != wanted for one in self.deletes):
            self.open(IDENTITY, insert.line)
            return
        low = min(one.lineno for one in (*ds, i_stmt))
        high = max(one.lineno for one in (*ds, i_stmt))
        if any(kind == "rows" for held in wanted for kind, _ in held):
            loops = [one for one in flow.turn_loops(ds[0], i_stmt) if isinstance(one, (ast.For, ast.AsyncFor))]
            bound = {one.id for loop in loops for one in walk(loop.target) if isinstance(one, ast.Name)}
            for column in columns:
                names = {self._bind_name(func, run, stmt, column)
                         for run, stmt in zip([*self.deletes, insert], [*ds, i_stmt], strict=True)}  # fmt: skip
                name = next(iter(names)) if len(names) == 1 else None
                again = name is not None and any(
                    isinstance(one, ast.Name) and one.id == name and isinstance(one.ctx, ast.Store)
                    and low < one.lineno < high for one in walk(func)
                )  # fmt: skip
                if name is None or name not in bound or again:
                    self.open(IDENTITY, insert.line)
                    break
        obj = next((one.func.value.id for one in walk(i_stmt) if isinstance(one, ast.Call)
                    and isinstance(one.func, ast.Attribute) and one.func.attr == "valuesMap"
                    and isinstance(one.func.value, ast.Name)), None)  # fmt: skip
        hit = self._identity_store(func, obj, {*attrs, *columns}, low, high)
        if hit is not None:
            self.open(IDENTITY, hit)

    def _bind_name(self, func: ast.AST, run: Run, stmt: ast.stmt, column: str) -> Optional[str]:
        value = _bind_value(func, stmt, column)
        if value is None:
            lines = self.reader.rows_lines(run, column)
            if len(lines) != 1:
                return None
            read = next((one for one in walk(func) if isinstance(one, ast.stmt) and one.lineno == lines[0]
                         and _execute_of(one) is not None), None)  # fmt: skip
            value = _bind_value(func, read, column) if read is not None else None
        return value.id if isinstance(value, ast.Name) else None

    def _identity_store(self, func: ast.AST, obj: Optional[str], attrs: set[str], low: int, high: int) -> Optional[int]:
        """The first line in (low, high) holding a store that may set the identity on the INSERT's object."""
        reader = self.reader
        between = [one for one in walk(func) if low < getattr(one, "lineno", 0) < high]
        for one in sorted(between, key=lambda one: (getattr(one, "lineno", 0), getattr(one, "col_offset", 0))):
            if isinstance(one, ast.Attribute) and isinstance(one.ctx, ast.Store) and one.attr.lower() in attrs:
                return one.lineno
            if obj is not None and isinstance(one, ast.Name) and isinstance(one.ctx, ast.Store) and one.id == obj:
                return one.lineno
            if not isinstance(one, ast.Call):
                continue
            if _called_name(one) in _STORING_CALLS:
                return one.lineno
            handed = obj is not None and any(isinstance(arg, ast.Name) and arg.id == obj
                                             for arg in (*one.args, *(k.value for k in one.keywords)))  # fmt: skip
            if not handed:
                continue
            defs = reader.ctx.callees(self.insert.path, one.lineno, one.col_offset)
            if defs is None:
                return one.lineno
            for path, qualname in defs:
                tree = reader.tree_of(path)
                name = qualname.rsplit(".", 1)[-1]
                held = [x for x in walk(tree) if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and x.name == name] if tree is not None else []  # fmt: skip
                if len(held) != 1 or _stores_on_parameters(held[0], attrs):
                    return one.lineno
        return None


def _reached(reader: _Reader, text: Optional[str], deletes: Sequence[Run],
             inserts: Sequence[Run]) -> dict[Run, list[Run]]:  # fmt: skip
    """*R(I)* for each INSERT run (module docstring), left out where empty; every DELETE on its family where the text
    is not read."""
    out: dict[Run, list[Run]] = {}
    tree = ast.parse(text) if text is not None else None
    if tree is not None:
        pathcond.attach_parents(tree)
    for insert in inserts:
        cls = insert.cls
        family = [one for one in deletes if one.cls == cls]
        func = _function(tree, insert) if tree is not None else None
        i_stmt = _statement_at(func, insert.line, insert.col) if func is not None else None
        if func is None or i_stmt is None:
            if family:
                out[insert] = family
            continue
        others = [one for one in (_statement_at(func, x.line, x.col) for x in inserts
                                  if x != insert and x.cls == cls)
                  if one is not None and one is not i_stmt]  # fmt: skip
        found = []
        for one in family:
            d = _statement_at(func, one.line, one.col)
            if d is None or flow.runs_after(d, i_stmt, others) or flow.runs_after(i_stmt, d, others):
                found.append(one)
        if found:
            out[insert] = found
    return out


def build(writes: Iterable[Mapping[str, Any]], records: Iterable[Any], ctx: Context) -> tuple[list[Move], list[Stray]]:
    """Every candidate and stray of the build (module docstring): *writes* the SQL Writes (JSON), *records* the
    TableRecords.  Each module is parsed again here -- once for R(I), once per candidate --, never the build's own
    trees."""
    held_records = list(records)
    table_class = families(held_records)
    reader = _Reader(ctx, {str(one.name).lower(): one for one in held_records}, table_class)
    by_function: dict[tuple[str, str, int], list[Run]] = {}
    for run in runs_of(writes, table_class):
        by_function.setdefault((run.path, run.qualname, run.ordinal), []).append(run)
    moves: list[Move] = []
    strays: list[Stray] = []
    with astwalk.changing():  # the candidates' trees take a stop each: no walk of them is held
        for (path, _qualname, _ordinal), runs in sorted(by_function.items()):
            deletes = [one for one in runs if one.kind in DELETE_KINDS]
            inserts = [one for one in runs if one.kind in INSERT_KINDS]
            if not deletes or not inserts:
                continue
            text = ctx.text_of(path)
            reached = _reached(reader, text, deletes, inserts)
            paired: list[tuple[list[Run], Run, bool]] = []
            for insert, held in reached.items():
                wanted = reader.identity_of(insert)
                same = [one for one in held if wanted is not None and reader.identity_of(one) == wanted]
                paired.append((same, insert, True) if same else (held, insert, False))
            matched: dict[Run, int] = {}
            for chosen, _insert, same_ in paired:
                if same_:
                    for one in chosen:
                        matched[one] = matched.get(one, 0) + 1
            in_candidate: set[Run] = set()
            for chosen, insert, same_ in paired:
                candidate = _Candidate(reader, chosen, insert)
                if not same_:
                    candidate.open(IDENTITY, insert.line)
                for one in chosen:
                    if matched.get(one, 0) > 1:
                        candidate.open(PAIRED_TWICE, one.line)
                in_candidate.update(chosen)
                moves.append(candidate.read(text))
            for one in deletes:
                targets = [insert.site for insert, held in reached.items() if one in held]
                if one not in in_candidate and targets:
                    strays.append(Stray(one.owner, one.cls, one.tables, one.site, tuple(targets)))
    moves.sort(key=lambda one: (one.owner, one.insert.span.line, one.insert.span.col))
    strays.sort(key=lambda one: (one.owner, one.delete.span.line, one.delete.span.col))
    return moves, strays
